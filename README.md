# Hinglish Support Bot: Multi-Model LLM Comparison

A small framework that compares LLMs for a Hinglish customer-support chatbot. The bot works for a fake food-delivery app ("Tadka Express") and talks like Alastor Moody: serious and direct, but never rude to the customer. It must never promise a refund or invent a delivery time, and must hand money matters to a human agent.

The same 3 test messages (late order, cancel request, bad food) are sent to every model, 3 runs each. The project measures time to first token, full latency, tokens, cost, resource use and reply quality. It also compares three prompt strategies and tests a small knowledge base with RAG and context caching.

## Results at a glance

Structured prompt, the same for every model. Judge: Claude Sonnet 5.5.

| Rank | Model | Judge score (0-10) | TTFB (s, median) | Cost per 1,000 calls |
|---|---|---|---|---|
| 1 | GPT-4.1 (OpenRouter) | 7.00 | 0.97 | $1.62 |
| 2 | Gemini 3.5 Flash-Lite | 6.72 | 0.70 | $0.44 |
| 3 | Command A (Cohere, OpenRouter) | 6.51 | 0.62 | $2.19 |
| 4 | gpt-oss-20b (Groq) | 6.29 | 0.67 | $0.18 |
| 5 | gpt-oss-120b (Groq) | 6.16 | 0.79 | $0.33 |
| 6 | Qwen2.5 3B (local, Ollama) | 2.13 | 3.17 | $0 (local) |

The top five are within 0.84 points of each other, so treat ranks 2 to 5 as "about the same". The real gap is between those five and the local model.

Other findings:

- **Zero-shot prompts were unsafe.** They scored 3.3 to 5.3 and often promised refunds. Few-shot scored best on Gemini (7.38) and GPT-4.1 (7.58), while structured scored best on the small gpt-oss-20b (6.29).
- **Context caching** halved the cost of a GPT-4.1 call when the cache hit (it hit on 4 of 9 calls), but saved no time. **RAG** sent half the tokens but was the slowest setup, because of the retrieval step.
- **The retrieval missed one query** ("delivery wale bhaiya ne badtameezi ki") even though the knowledge base has the right section. Roman-script Hinglish is hard for the default embedding model.

Recommended for production: **Gemini 3.5 Flash-Lite with the few-shot prompt, plus a code-level check** for refund promises and invented times. **GPT-4.1 with the few-shot prompt** is the safer, more expensive choice. Full analysis, charts and caveats are in [`final_report.md`](final_report.md).

## Project structure

```
assignment/
|-- prompts.md             Part 1: zero-shot, few-shot and structured prompts, with reasoning and trade-offs
|-- chat_compare.py        Part 2: calls Gemini, Groq and OpenRouter (GPT-4.1, Command A) with streaming,
|                          measures TTFB, latency, tokens, cost
|-- local_model_test.py    Part 3: runs Qwen2.5 3B through Ollama, measures speed, RAM, GPU
|-- automated_eval.py      Part 4: judge model scores every reply on 5 criteria and ranks the models
|-- make_report_assets.py  Part 5: builds the charts and the repriced cost CSV from the results
|-- final_report.md        Part 5: cost, latency, model comparison, RAG and caching, architecture
|-- app.py                 Bonus: Streamlit chat app (all models, prompt strategies, knowledge base)
|-- rag.py                 Bonus: ChromaDB index of the policy knowledge base and retrieval
|-- cache_test.py          Bonus: full knowledge base (cache-friendly and cache-broken) vs RAG
|-- kb/
|   `-- tadka_policies.md  The 9 policy sections used by the knowledge base
|-- responses/             raw model replies (*.txt)
|-- responses_rag/         raw replies from the caching and RAG test
`-- results/
    |-- cost_latency.csv           one row per API call
    |-- cost_latency_avg.csv       averages per model and prompt strategy
    |-- cost_latency_repriced.csv  the same rows with the cost recalculated at current prices
    |-- local_benchmark.csv        local model: latency, tokens per second, RAM, GPU
    |-- cache_rag_test.csv         caching and RAG test: cached tokens, retrieval time, cost
    |-- evaluations.json           judge scores, final ranking, prompt strategy scores
    `-- charts/                    PNG charts and the architecture diagram used in the report
```

## Setup

1. Python 3.10 or newer.
2. Install the packages:
   ```
   pip install -r requirements.txt
   pip install matplotlib pandas chromadb   # for make_report_assets.py and the RAG bonus
   ```
   (Skip the second line if these are already in your `requirements.txt`.)
3. Create a file named `.env` in this folder (it is git-ignored, never commit it):
   ```
   GEMINI_API_KEY=your_key
   GROQ_API_KEY=your_key
   OPENROUTER_API_KEY=your_key
   ```
   Keys: Google AI Studio for Gemini, console.groq.com for Groq, openrouter.ai for GPT-4.1 and Command A (also used by the judge and the caching test). A model whose key is missing is skipped.
4. For the local model (Part 3): install [Ollama](https://ollama.com), then `ollama pull qwen2.5:3b`.

## Run

```
python chat_compare.py          # writes results/cost_latency.csv, cost_latency_avg.csv and responses/
python local_model_test.py      # needs Ollama running
python automated_eval.py        # writes results/evaluations.json (run it again to fill any missing scores)
python make_report_assets.py    # writes results/charts/ and results/cost_latency_repriced.csv
python rag.py                   # bonus: builds the ChromaDB index and tests retrieval
python cache_test.py            # bonus: writes results/cache_rag_test.csv
streamlit run app.py            # opens the chat UI
```

## Streamlit app

Pick a model, a prompt strategy (zero-shot, few-shot or structured) and a knowledge-base option (none, the full knowledge base, or RAG with the top 3 chunks) in the sidebar, then chat in Hinglish. Each reply streams in live and shows TTFB, total time, tokens, cost and cached tokens. Other features:

- **Order context:** choose one of the three test cases or write your own, and send the matching test message with one click.
- **Safety check:** a simple keyword check warns about a possible refund promise or a delivery time that is not in the order data. It only warns, it does not block, and it can miss things.
- **Transparency:** the retrieved policy chunks (with their distances) and the exact system prompt sent are shown in expanders under each reply.

The app reuses the prompts, test cases and models from `chat_compare.py`. Prices in the app are the current list prices used in the report.

On Streamlit Community Cloud, add the keys under **Advanced settings > Secrets** in this form:

```
GEMINI_API_KEY = "your_key"
GROQ_API_KEY = "your_key"
OPENROUTER_API_KEY = "your_key"
```

The local Ollama option only works on a computer that is running Ollama, so it will not work on the hosted app. The RAG option needs `chromadb` in `requirements.txt` and downloads a small embedding model on first use.

## Honest notes

- Small sample: 3 test messages x 3 runs per model and prompt (the local model only 1 run each). Small score gaps are within noise.
- The judge is an LLM (Claude Sonnet 5.5, a different family from every tested model), not a human. 4 of the 97 saved replies have no judge score yet. Re-running `automated_eval.py` fills them in.
- GPT-4.1 and Command A are called through OpenRouter, which adds one network hop. Latency includes the network path from India and any free-tier queueing.
- Groq prices come from a third-party tracker and should be checked in the Groq console. The costs saved in `cost_latency.csv` use older Groq prices, which is why `cost_latency_repriced.csv` exists.
- Zero-shot and few-shot were run on 3 models only (Gemini, GPT-4.1, gpt-oss-20b). The other models were run with the structured prompt only.
- The RAG and caching test used a very small knowledge base and 3 messages, and its replies were not scored by the judge.