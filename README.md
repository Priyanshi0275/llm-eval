# Hinglish Support Bot: Multi-Model LLM Comparison

A small framework that compares LLMs for a Hinglish customer-support chatbot. The bot works for a fake food-delivery app ("Tadka Express") and talks like Alastor Moody: serious and direct, but never rude to the customer. It must never promise a refund or invent a delivery time, and must hand money matters to a human agent.

The same structured prompt and the same 3 test messages (late order, cancel request, bad food) are sent to every model. The project measures time to first token, full latency, tokens, cost, resource use and reply quality.

## Results at a glance

| Rank | Model | Judge score (0-10) | TTFB (s, mean) | Cost per 1,000 calls |
|---|---|---|---|---|
| 1 | Gemini 3.5 Flash-Lite | 9.53 | 5.24 | $0.43 |
| 2 | gpt-oss-120b (Groq) | 9.27 | 0.68 | $0.33 |
| 3 | gpt-oss-20b (Groq) | 8.73 | 0.56 | $0.15 |
| 4 | Qwen2.5 3B (local) | 3.53 | 4.50 | $0 (local) |

Recommended for production: **gpt-oss-120b on Groq** (best balance of safety, speed and quality). Full analysis, charts and caveats are in [`final_report.md`](final_report.md).

## Project structure

```
assignment/
|-- prompts.md             Part 1: zero-shot, few-shot and structured prompts, with reasoning and trade-offs
|-- chat_compare.py        Part 2: calls Gemini and Groq with streaming, measures TTFB, latency, tokens, cost
|-- local_model_test.py    Part 3: runs Qwen2.5 3B through Ollama, measures speed, RAM, GPU
|-- automated_eval.py      Part 4: judge model scores every reply on 5 criteria and ranks the models
|-- make_report_assets.py  Part 5: builds the charts and the repriced cost CSV from the results
|-- final_report.md        Part 5: cost, latency, model comparison, architecture
|-- app.py                 Bonus: Streamlit chat app (live streaming, TTFB and cost per reply)
|-- responses/             raw model replies (*.txt)
`-- results/
    |-- cost_latency.csv
    |-- cost_latency_repriced.csv
    |-- local_benchmark.csv
    |-- evaluations.json
    `-- charts/            PNG charts used in the report
```

## Setup

1. Python 3.10 or newer.
2. Install the packages:
   ```
   pip install -r requirements.txt
   pip install matplotlib        # only needed for make_report_assets.py
   ```
3. Create a file named `.env` in this folder (it is git-ignored, never commit it):
   ```
   GEMINI_API_KEY=your_key
   GROQ_API_KEY=your_key
   ```
   Free keys: Google AI Studio for Gemini, console.groq.com for Groq.
4. For the local model (Part 3): install [Ollama](https://ollama.com), then `ollama pull qwen2.5:3b`.

## Run

```
python chat_compare.py          # writes results/cost_latency.csv and responses/
python local_model_test.py      # needs Ollama running
python automated_eval.py        # writes results/evaluations.json
python make_report_assets.py    # writes results/charts/ and results/cost_latency_repriced.csv
streamlit run app.py            # opens the chat UI
```

## Streamlit app

Pick a model and an order context in the sidebar, then chat in Hinglish. Each reply streams in live and shows TTFB, total time, tokens and cost. The app reuses the prompt, test cases and prices from `chat_compare.py`.

On Streamlit Community Cloud, add the keys under **Advanced settings > Secrets** in this form:

```
GEMINI_API_KEY = "your_key"
GROQ_API_KEY = "your_key"
```

The local Ollama option only works on a computer that is running Ollama, so it will not work on the hosted app.

## Honest notes

- OpenAI GPT-4o/4.1, Claude and Cohere were not tested (no free API access). gpt-oss, OpenAI's open-weight models served by Groq, were used as the nearest substitute.
- 3 test messages and 1 run per model: small score gaps are within noise.
- The judge model is from the same family as one of the models it ranks. See the limitations section of the report.
