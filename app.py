import os, json, time

import requests
import streamlit as st
from openai import OpenAI
from google import genai
from google.genai import types

# reuse the exact prompt, test cases, prices and temperature from Part 2
from chat_compare import SYSTEM_PROMPT, TESTS, MODELS, TEMPERATURE

OLLAMA_URL = "http://localhost:11434/api/chat"
CASES = {name: (msg, ctx) for name, msg, ctx in TESTS}

st.set_page_config(page_title="Tadka Express Support", page_icon="🍛")
st.title("Tadka Express Support Bot")
st.caption("Hinglish support chatbot, Alastor Moody style")


# ---------------------------------------------------------------- STREAMERS
# Each one yields text pieces (so the UI can show them live) and fills the
# `m` dict with metrics once the stream ends.
def stream_openai_compat(client, model_id, system, history, m):
    start, first, usage = time.perf_counter(), None, None
    stream = client.chat.completions.create(
        model=model_id,
        messages=[{"role": "system", "content": system}] + history,
        temperature=TEMPERATURE,
        stream=True,
        stream_options={"include_usage": True},
    )
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            if first is None:
                first = time.perf_counter()
            yield chunk.choices[0].delta.content
        u = getattr(chunk, "usage", None)
        if u is None:
            u = getattr(getattr(chunk, "x_groq", None), "usage", None)
        if u is not None:
            usage = u
    end = time.perf_counter()
    m.update(ttfb=(first or end) - start, full=end - start,
             tin=getattr(usage, "prompt_tokens", 0) or 0,
             tout=getattr(usage, "completion_tokens", 0) or 0)


def stream_gemini(client, model_id, system, history, m):
    start, first, um = time.perf_counter(), None, None
    contents = [types.Content(role="user" if h["role"] == "user" else "model",
                              parts=[types.Part(text=h["content"])])
                for h in history]
    stream = client.models.generate_content_stream(
        model=model_id, contents=contents,
        config=types.GenerateContentConfig(system_instruction=system,
                                           temperature=TEMPERATURE))
    for chunk in stream:
        if chunk.text:
            if first is None:
                first = time.perf_counter()
            yield chunk.text
        if chunk.usage_metadata:
            um = chunk.usage_metadata
    end = time.perf_counter()
    out = (getattr(um, "candidates_token_count", 0) or 0) + \
          (getattr(um, "thoughts_token_count", 0) or 0)
    m.update(ttfb=(first or end) - start, full=end - start,
             tin=getattr(um, "prompt_token_count", 0) or 0, tout=out)


def stream_ollama(model_id, system, history, m):
    start, first, final = time.perf_counter(), None, {}
    payload = {"model": model_id,
               "messages": [{"role": "system", "content": system}] + history,
               "stream": True, "options": {"temperature": TEMPERATURE}}
    with requests.post(OLLAMA_URL, json=payload, stream=True, timeout=300) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            d = json.loads(line)
            piece = d.get("message", {}).get("content", "")
            if piece:
                if first is None:
                    first = time.perf_counter()
                yield piece
            if d.get("done"):
                final = d
    end = time.perf_counter()
    m.update(ttfb=(first or end) - start, full=end - start,
             tin=final.get("prompt_eval_count", 0),
             tout=final.get("eval_count", 0))


# ---------------------------------------------------------------- SIDEBAR
api_models = {m["name"]: m for m in MODELS
              if m["provider"] in ("gemini", "groq")
              and os.getenv({"gemini": "GEMINI_API_KEY",
                             "groq": "GROQ_API_KEY"}[m["provider"]])}
LOCAL = "local (Ollama)"
choice = st.sidebar.selectbox("Model", list(api_models) + [LOCAL])
local_name = "qwen2.5:3b"
if choice == LOCAL:
    local_name = st.sidebar.text_input("Ollama model", local_name)

case = st.sidebar.selectbox("Order context", list(CASES) + ["custom"])
if case == "custom":
    order_ctx = st.sidebar.text_area(
        "ORDER_CONTEXT", "order_id: TE-50000\nstatus: preparing_food\n"
        "placed_at: 9:00 PM\neta_from_system: unknown")
else:
    order_ctx = CASES[case][1]
    st.sidebar.code(order_ctx)
    st.sidebar.caption(f"Test message: {CASES[case][0]}")

if st.sidebar.button("Clear chat"):
    st.session_state.messages = []
    st.rerun()

# ---------------------------------------------------------------- CHAT
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg.get("stats"):
            st.caption(msg["stats"])

if prompt := st.chat_input("Type in Hinglish..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    system = SYSTEM_PROMPT.format(order_context=order_ctx)
    history = [{"role": h["role"], "content": h["content"]}
               for h in st.session_state.messages]
    m = {}

    with st.chat_message("assistant"):
        try:
            if choice == LOCAL:
                gen = stream_ollama(local_name, system, history, m)
                price_in = price_out = 0.0
            else:
                cfg = api_models[choice]
                price_in, price_out = cfg["price_in"], cfg["price_out"]
                if cfg["provider"] == "gemini":
                    gen = stream_gemini(genai.Client(api_key=os.environ["GEMINI_API_KEY"]),
                                        cfg["model_id"], system, history, m)
                else:
                    gen = stream_openai_compat(
                        OpenAI(api_key=os.environ["GROQ_API_KEY"],
                               base_url="https://api.groq.com/openai/v1"),
                        cfg["model_id"], system, history, m)
            reply = st.write_stream(gen)         # shows text live as it streams
            cost = (m["tin"] * price_in + m["tout"] * price_out) / 1_000_000
            stats = (f"TTFB {m['ttfb']:.2f}s | total {m['full']:.2f}s | "
                     f"tokens in/out {m['tin']}/{m['tout']} | cost ${cost:.6f}")
            st.caption(stats)
            st.session_state.messages.append(
                {"role": "assistant", "content": reply, "stats": stats})
        except Exception as e:
            st.error(f"Request failed: {e}")