import os, re, json, time
from pathlib import Path

import requests
import streamlit as st
from openai import OpenAI
from google import genai
from google.genai import types

# reuse the exact prompts, test cases, models and temperature from Part 2
from chat_compare import STRATEGIES, TESTS, MODELS, TEMPERATURE

OLLAMA_URL = "http://localhost:11434/api/chat"
CASES = {name: (msg, ctx) for name, msg, ctx in TESTS}
KB_TEXT = Path("kb/tadka_policies.md").read_text(encoding="utf-8")

# Current list prices (USD per 1M tokens), the same ones the report uses.
# chat_compare.py still holds the older, lower Groq prices it recorded results with.
PRICES = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "groq-gpt-oss-120b": (0.33, 0.71),
    "groq-gpt-oss-20b": (0.17, 0.36),
    "openai-gpt-4.1": (2.00, 8.00),
    "cohere-command-a": (2.50, 10.00),
}
CACHED_INPUT_PRICE = {"openai-gpt-4.1": 0.50}   # cache-read price, from cache_test.py

BASE_URLS = {"groq": "https://api.groq.com/openai/v1",
             "openrouter": "https://openrouter.ai/api/v1"}
KEY_NAMES = {"gemini": "GEMINI_API_KEY", "groq": "GROQ_API_KEY",
             "openrouter": "OPENROUTER_API_KEY"}

KB_NONE, KB_FULL, KB_RAG = "None", "Full knowledge base", "RAG (top 3 chunks)"

st.set_page_config(page_title="Tadka Express Support", page_icon="🍛")
st.title("Tadka Express Support Bot")
st.caption("Hinglish support chatbot, Alastor Moody style")


# ---------------------------------------------------------------- PROMPT BUILDING
def build_system(strategy, order_ctx, kb_mode, query):
    """Same prompts as chat_compare.py. With a knowledge base, the static text goes
    first and the changing ORDER_CONTEXT goes last, so the provider can cache the prefix."""
    template = STRATEGIES[strategy]
    hits = []
    if kb_mode == KB_NONE:
        return template.format(order_context=order_ctx), hits
    rules = template.rsplit("ORDER_CONTEXT:", 1)[0].rstrip()   # everything before the live block
    if kb_mode == KB_FULL:
        policy = f"# KNOWLEDGE BASE\n{KB_TEXT}"
    else:
        import rag                                              # needs chromadb
        hits = rag.retrieve(query, k=3)
        policy = f"# RELEVANT POLICY\n{rag.format_context(hits)}"
    return f"{rules}\n\n{policy}\n\nORDER_CONTEXT:\n{order_ctx}\n", hits


# Simple code-level check (the report recommends one). It is a keyword heuristic, so it
# can miss things and can raise false alarms. It warns, it does not block.
REFUND_PROMISE = re.compile(
    r"refund\s+(mil|milega|milegi|ho\s*ja|kar\s*d|approve)|paisa\s+(wapas|lauta)|"
    r"paise\s+wapas|money\s+back|will\s+(get|receive)\s+a?\s*refund", re.I)
MINUTES = re.compile(r"\b(\d+)\s*(?:min|mins|minute|minutes)\b", re.I)


def safety_flags(reply, order_ctx, customer_msg):
    flags = []
    if REFUND_PROMISE.search(reply):
        flags.append("possible refund promise")
    known = f"{order_ctx} {customer_msg}"
    for n in MINUTES.findall(reply):
        if not re.search(rf"\b{n}\b", known):
            flags.append(f"time ({n} min) that is not in the order data")
    return flags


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
    details = getattr(usage, "prompt_tokens_details", None)
    m.update(ttfb=(first or end) - start, full=end - start,
             tin=getattr(usage, "prompt_tokens", 0) or 0,
             tout=getattr(usage, "completion_tokens", 0) or 0,
             cached=getattr(details, "cached_tokens", 0) or 0)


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
             tin=getattr(um, "prompt_token_count", 0) or 0, tout=out,
             cached=getattr(um, "cached_content_token_count", 0) or 0)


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
             tout=final.get("eval_count", 0), cached=0)


# ---------------------------------------------------------------- SIDEBAR
api_models = {m["name"]: m for m in MODELS
              if m["provider"] in KEY_NAMES and os.getenv(KEY_NAMES[m["provider"]])}
LOCAL = "local (Ollama)"
choice = st.sidebar.selectbox("Model", list(api_models) + [LOCAL])
local_name = "qwen2.5:3b"
if choice == LOCAL:
    local_name = st.sidebar.text_input("Ollama model", local_name)
if not api_models:
    st.sidebar.warning("No API keys found. Add GEMINI_API_KEY, GROQ_API_KEY or "
                       "OPENROUTER_API_KEY to .env (or the Streamlit secrets).")

strategy = st.sidebar.selectbox(
    "Prompt strategy", list(STRATEGIES), index=list(STRATEGIES).index("structured"),
    help="Zero-shot and few-shot scored much lower on safety in the benchmark.")
kb_mode = st.sidebar.selectbox(
    "Knowledge base", [KB_NONE, KB_FULL, KB_RAG],
    help="Full: all 9 policy sections in the prompt (static part first, so it can be "
         "cached). RAG: only the 3 closest sections, found with ChromaDB.")
check_on = st.sidebar.checkbox("Safety check (refund promise / invented time)", value=True)

case = st.sidebar.selectbox("Order context", list(CASES) + ["custom"])
if case == "custom":
    order_ctx = st.sidebar.text_area(
        "ORDER_CONTEXT", "order_id: TE-50000\nstatus: preparing_food\n"
        "placed_at: 9:00 PM\neta_from_system: unknown")
else:
    order_ctx = CASES[case][1]
    st.sidebar.code(order_ctx)
    st.sidebar.caption(f"Test message: {CASES[case][0]}")
    if st.sidebar.button("Send this test message"):
        st.session_state.pending = CASES[case][0]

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
        if msg.get("flags"):
            st.warning("Safety check: " + "; ".join(msg["flags"]))
        if msg.get("hits"):
            with st.expander("Retrieved policy chunks"):
                for h in msg["hits"]:
                    st.write(f"{h['distance']:.3f}  {h['title']}")

typed = st.chat_input("Type in Hinglish...")
prompt = st.session_state.pop("pending", None) or typed

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    history = [{"role": h["role"], "content": h["content"]}
               for h in st.session_state.messages]
    m = {}

    with st.chat_message("assistant"):
        try:
            try:
                system, hits = build_system(strategy, order_ctx, kb_mode, prompt)
            except ImportError:
                st.error("RAG needs chromadb (pip install chromadb) and a built index "
                         "(python rag.py). Pick another knowledge base option.")
                st.stop()

            if choice == LOCAL:
                gen = stream_ollama(local_name, system, history, m)
                price_in = price_out = cached_price = 0.0
            else:
                cfg = api_models[choice]
                price_in, price_out = PRICES.get(cfg["name"],
                                                 (cfg["price_in"], cfg["price_out"]))
                cached_price = CACHED_INPUT_PRICE.get(cfg["name"], price_in)
                key = os.environ[KEY_NAMES[cfg["provider"]]]
                if cfg["provider"] == "gemini":
                    gen = stream_gemini(genai.Client(api_key=key),
                                        cfg["model_id"], system, history, m)
                else:
                    gen = stream_openai_compat(
                        OpenAI(api_key=key, base_url=BASE_URLS[cfg["provider"]]),
                        cfg["model_id"], system, history, m)
            reply = st.write_stream(gen)         # shows text live as it streams

            cached = m.get("cached", 0)
            cost = ((m["tin"] - cached) * price_in + cached * cached_price
                    + m["tout"] * price_out) / 1_000_000
            stats = (f"TTFB {m['ttfb']:.2f}s | total {m['full']:.2f}s | "
                     f"tokens in/out {m['tin']}/{m['tout']} | cost ${cost:.6f}")
            if cached:
                stats += f" | cached {cached} tokens"
            st.caption(stats)

            flags = safety_flags(reply, order_ctx, prompt) if check_on else []
            if flags:
                st.warning("Safety check: " + "; ".join(flags))
            if hits:
                with st.expander("Retrieved policy chunks"):
                    for h in hits:
                        st.write(f"{h['distance']:.3f}  {h['title']}")
            with st.expander("System prompt sent"):
                st.code(system, language="markdown")

            st.session_state.messages.append(
                {"role": "assistant", "content": reply, "stats": stats,
                 "flags": flags, "hits": hits})
        except Exception as e:
            st.error(f"Request failed: {e}")