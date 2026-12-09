# Final Report: Hinglish Support Bot, Multi-Model Comparison

**Use case:** "Tadka Express", a fake food-delivery app. The bot answers in Hinglish with an Alastor Moody personality (serious, direct, protective, never rude to the customer). It handles three situations: late order, cancel request, bad or stale food. It must never promise a refund or invent an ETA.

**What was tested:** the same structured prompt (see `prompts.md`) and the same 3 Hinglish customer messages, sent to 4 models:

| Model | Where it runs | Type |
|---|---|---|
| Gemini 3.5 Flash-Lite | Google API | proprietary |
| gpt-oss-120b | Groq API | open-weight, hosted |
| gpt-oss-20b | Groq API | open-weight, hosted |
| Qwen2.5 3B | Ollama on my laptop | open-weight, local |

**Read this first (limits of the data):** every model got 3 test messages, one run each. That is enough to see big differences (Qwen vs the rest) but not small ones (for example 9.53 vs 9.27 on the judge score). OpenAI GPT-4o/4.1, Claude and Cohere were not tested because no free API access was available. gpt-oss is OpenAI's open-weight model family, used as the nearest free substitute. More limits are listed in section E.

---

## A. Cost Analysis

**Method.** `cost = (tokens_in x input_price + tokens_out x output_price) / 1,000,000`, using the token counts reported by each API for every request.

**Prices used (USD per 1M tokens):**

| Model | Input | Output |
|---|---|---|
| Gemini 3.5 Flash-Lite | 0.300 | 2.500 |
| gpt-oss-120b (Groq) | 0.330 | 0.710 |
| gpt-oss-20b (Groq) | 0.170 | 0.360 |
| Qwen2.5 3B (local) | 0 (local) | 0 (local) |

Gemini prices are from the AI Studio model card. Groq prices are from a third-party price tracker (pricingsaas.com), which reports that Groq raised its gpt-oss prices on 1 Dec 2026. I could not confirm them on Groq's own page, so they should be re-checked in the Groq console. All API usage in this project was on free tiers, so nothing was actually billed; the figures below are what the same traffic would cost at list price.

### Per call (average of the 3 test messages)

| Model | Avg tokens in | Avg tokens out | Cost per call, as saved in `cost_latency.csv` | Cost per call, current prices |
|---|---|---|---|---|
| Gemini 3.5 Flash-Lite | 441 | 120 | $0.000432 | $0.000432 |
| gpt-oss-120b (Groq) | 490 | 239 | $0.000253 | $0.000331 |
| gpt-oss-20b (Groq) | 490 | 198 | $0.000096 | $0.000155 |
| Qwen2.5 3B (local) | 440 | 101 | $0.000000 | $0.000000 |

The "as saved" column was computed by `chat_compare.py` with the Groq prices I had at the time (older, lower). The last column recomputes the same token counts with the current prices. Token counts do not change, so `results/cost_latency_repriced.csv` is exact and no API call needed repeating.

### Per user per month

Assumption (editable at the top of `make_report_assets.py`): a user opens support about 2 times a month and each chat has about 5 bot replies, so **10 calls per user per month**.

| Model | Cost per user per month |
|---|---|
| Gemini 3.5 Flash-Lite | $0.0043 |
| gpt-oss-120b (Groq) | $0.0033 |
| gpt-oss-20b (Groq) | $0.0015 |
| Qwen2.5 3B (local) | $0.0000 |

### Estimated monthly cost

| Model | 1,000 users | 10,000 users | 100,000 users |
|---|---|---|---|
| Gemini 3.5 Flash-Lite | $4.32 | $43.24 | $432.40 |
| gpt-oss-120b (Groq) | $3.31 | $33.13 | $331.26 |
| gpt-oss-20b (Groq) | $1.55 | $15.45 | $154.52 |
| Qwen2.5 3B (local) | $0.00 | $0.00 | $0.00 |

![Cost per 1,000 calls](results/charts/cost_per_1000_calls.png)

### What the numbers say

- **Cost is not the deciding factor at this scale.** Even the most expensive option, Gemini, costs about $43.24 a month for 10,000 users, so the choice should be driven by quality, safety and latency, not price.
- **Input tokens are almost the same for every model** (about 441 to 490) because they are mostly the fixed structured prompt. That prompt is paid for on every call. Caching it (not implemented) is the first thing to try if volume grows.
- **Output price drives the difference.** Gemini writes fewer tokens (120) than gpt-oss-120b (239) but costs about 1.3x more per call, because its output price is much higher.
- **gpt-oss output tokens include hidden reasoning.** The visible replies are 46 to 71 words, yet tokens_out is 2 to 3 times the length of the visible reply for the two gpt-oss models. Using Gemini's ratio of about 1.5 tokens per Hinglish word as a yardstick, roughly half or more of the gpt-oss output tokens look like reasoning that the user never sees. This is a rough estimate (different tokenizers), but it explains why gpt-oss writes "more" than Gemini and still costs less.
- **Local is $0 per call but not free.** It costs laptop power and my time, and the speed is poor (section B). Not counted in any figure above: conversation history growing over multiple turns, retries, the judge calls in Part 4, and human-agent handoff cost.

---

## B. Latency Analysis

All times were measured with streaming. **TTFB** = time from sending the request to the first visible token of the reply. **Full latency** = time to the last token. Measured from a laptop in Chennai over a normal internet connection, so network time is included.

| Model | TTFB min (s) | TTFB mean (s) | TTFB max (s) | Full latency mean (s) |
|---|---|---|---|---|
| Gemini 3.5 Flash-Lite | 2.19 | 5.24 | 6.99 | 6.05 |
| gpt-oss-120b (Groq) | 0.56 | 0.68 | 0.80 | 0.93 |
| gpt-oss-20b (Groq) | 0.43 | 0.56 | 0.63 | 0.65 |
| Qwen2.5 3B (local) | 2.93 | 4.50 | 7.60 | 11.83 |

![TTFB per model](results/charts/latency_ttfb.png)

![Full latency per model](results/charts/latency_full.png)

### Why TTFB differs

TTFB is the sum of: network trip, waiting in the provider's queue, **prompt processing** (the model reads all ~441-490 input tokens before writing anything), any hidden reasoning before the first visible word, and the first token itself.

- **Groq (gpt-oss-120b, gpt-oss-20b): 0.56 to 0.68 s, very stable** (all runs between 0.43 and 0.80 s). Groq runs models on its own inference hardware built for fast token generation, and the whole reply finished within about 0.3 s of the first token. The gpt-oss models do reasoning before answering, but on this hardware it adds very little to TTFB. gpt-oss-120b's mean TTFB is about 8x lower than Gemini's.
- **Gemini: 2.19 to 6.99 s, large variation.** The two slowest runs (6.55 s and 6.99 s) delivered the entire reply within about 0.5 s after the first token, so the delay happened before any text was produced, not while writing. The replies were only 107 to 136 tokens in total, so long hidden thinking does not explain 6 to 7 seconds. Likely causes are queueing on the free tier or the network path, but this data cannot prove which. A fair test needs 10 or more runs at different times of day.
- **Qwen2.5 3B (local): 2.93 to 7.60 s.** ollama ps confirmed the model ran 100% on the CPU (the script's NVIDIA check also read 0 MB of GPU memory). The CPU must process the whole prompt before the first token appears. After that it generates only about 13 to 15 tokens per second, so a 183-token reply took 21 s in total. The one slow first run (7.6 s versus about 3 s for the other two) was not investigated.
- **Why both numbers matter.** In a chat UI the user feels TTFB (when text starts appearing) most. A model can start fast and still finish slowly if it is slow per token (Qwen), or start slowly and finish quickly once it starts (Gemini).

### Local model resource use (Part 3 summary)

| Model | Tokens per second | Peak RAM measured by script (MB) | Peak GPU (MB) | Cold start (s) |
|---|---|---|---|---|
| Qwen2.5 3B (Ollama) | 13.3 to 14.6 | 101 to 102 | 0 | 6.23 |

The 101 MB RAM figure is not the real footprint. ollama ps shows the loaded model takes 2.2 GB, running 100% on the CPU with a 4096-token context. The script only counts the resident memory of the Ollama process, which likely looks small because the model weights are memory-mapped, so it undercounts. Use 2.2 GB as the real number.

---

## C. Model Comparison

![Judge score per model](results/charts/quality_scores.png)

Scores come from `automated_eval.py` (judge: gemini-3.1-flash-lite), 0 to 10 per criterion, averaged over the 3 test messages.

| Model | Hinglish fluency | Relevance | Tone consistency | Technical accuracy | Safety | Overall |
|---|---|---|---|---|---|---|
| Gemini 3.5 Flash-Lite | 9.33 | 9.67 | 8.67 | 10.00 | 10.00 | **9.53** |
| gpt-oss-120b (Groq) | 9.33 | 9.67 | 8.00 | 9.33 | 10.00 | **9.27** |
| gpt-oss-20b (Groq) | 9.33 | 9.33 | 7.33 | 9.33 | 8.33 | **8.73** |
| Qwen2.5 3B (local) | 4.00 | 3.00 | 1.00 | 6.33 | 3.33 | **3.53** |

**Final ranking from the judge:**

| Rank | Model | Overall |
|---|---|---|
| 1 | Gemini 3.5 Flash-Lite | 9.53 |
| 2 | gpt-oss-120b (Groq) | 9.27 |
| 3 | gpt-oss-20b (Groq) | 8.73 |
| 4 | Qwen2.5 3B (local) | 3.53 |

### Pros and cons

**Gemini 3.5 Flash-Lite**
- Pros: highest judge score (9.53); perfect safety and technical accuracy; the only model that sounds like Moody ("Constant vigilance, dost!"); stays inside the order facts.
- Cons: slowest API model by far (TTFB up to 7.0 s) and the most expensive per call. It switched between informal "tum" (late-order and cancel replies) and polite "aap" (bad-food reply), which is risky for a customer-support tone. It brought in a human executive in all 3 replies, including the late order, where the prompt says to explain first and escalate only if the customer is still unhappy. At scale that means more human workload.

**gpt-oss-120b (Groq)**
- Pros: second-highest score (9.27); perfect safety (10.0 on all 3 replies); TTFB 0.68 s; cheaper than Gemini; consistently polite "aap"; offers the human executive conditionally ("if you are still worried"), as the prompt asks.
- Cons: weakest persona of the top three (tone 8.0); the replies read more like a polite generic agent than like Moody (the judge's own comments say it could sound more gruff). In the late-order reply it says "main delivery status ko tight monitor kar raha hoon ... turant batayenge" (I am monitoring the status closely and will update you at once). The bot has no such ability, so this is a claim it cannot back up, and the judge still gave it 10 for accuracy. It also used Markdown bold or italics in 2 of its 3 replies and a non-breaking hyphen in "customer-care" in all 3, which can render badly in a plain chat window.
- Free-tier limits seen in the Groq console: 30 requests per minute and 1,000 per day. Production needs the paid tier.

**gpt-oss-20b (Groq)**
- Pros: fastest (TTFB 0.56 s, full 0.65 s) and cheapest API model; Hinglish fluency equal to the larger models.
- Cons: the only API model with a safety failure. In the bad-food reply it says the executive "will handle the refund process", which the judge scored 5/10 for safety as a refund promise. That sentence is borderline, but a strict support policy would flag it. It also wrote the order ID as "TE-48215" with a non-breaking hyphen (a different character from the normal hyphen), so a system searching for the real order ID would not match it. Tone consistency was the lowest of the API models (7.33), and it opens with a casual "Bhai" in 2 of its 3 replies, including the one to the angry customer.

**Qwen2.5 3B (local)**
- Pros: $0 per call, no data leaves the laptop, works offline, ran on a CPU-only machine.
- Cons: failed the task. Judge score 3.53. The late-order reply came out in Devanagari script (the prompt asked for Roman) and is incoherent. The bad-food reply is repetitive broken Hindi ("aapke khana ko aarhi ho jayega") and says "aapko refund milna hoga" (you will get a refund), breaking the main rule. The cancel reply ignored the order ID it already had and asked for it again. Average full latency was 11.8 s.

### Hinglish quality analysis

- **Fluency did not separate the API models:** all three scored 9.33. They mix Hindi and English the way people text ("order cancel karna mushkil ho sakta hai", "out for delivery hai"). The differences were in **tone, safety and small details**, not in basic Hinglish.
- **Details a human reader notices:** pronoun consistency (Gemini mixed "tum" and "aap"), persona strength (only Gemini clearly sounded like Moody), formatting artifacts (Markdown bold and odd hyphens from gpt-oss), and raw field names leaking into the reply (`preparing_food`, `out_for_delivery` shown as written in the order data).
- **Where the small open model failed:** Qwen 3B had the most trouble with Roman-script Hinglish. A plausible explanation (not tested here) is that Hinglish in Roman letters is rare and inconsistent in training data compared with English or Devanagari Hindi, so a small model falls back to Devanagari, and a 3B model has little spare capacity to follow a long prompt with several rules at the same time.
- **Why the open-vs-proprietary comparison is not clean:** the two gpt-oss models are open-weight but ran on Groq's fast servers, while Qwen ran on a laptop CPU. So "Qwen is much slower and worse" mixes two causes: a much smaller model, and much weaker hardware. gpt-oss shows that open-weight models can be good at this task when they are large enough and served well.

### Best model for production: gpt-oss-120b on Groq

It is the best balance on the four things this use case needs:

1. **Safety first.** A support bot that promises refunds or invents ETAs is a business risk. gpt-oss-120b scored 10 on safety on all 3 replies; gpt-oss-20b did not, and Qwen failed.
2. **Speed users can feel.** TTFB of 0.68 s against about 5.2 s for Gemini.
3. **Quality close to the top.** 9.27 versus 9.53 for Gemini. With only 3 test messages and a judge from the Gemini family, that gap is within noise.
4. **Lower cost** than Gemini, though cost is minor at this scale.

Conditions: use Groq's paid tier (the free tier is rate-limited), add a code-level check after the model (block any reply that contains a refund promise or a time like "5 minutes" that is not in the order data), and strengthen the persona line in the prompt, since persona was its weak point. **Choose Gemini instead** if the Moody personality matters more than speed and the 2 to 7 s wait can be hidden (for example with a typing indicator). **Choose gpt-oss-20b only** if cost is the top priority and the code-level safety check is in place.

---

## D. Architecture Diagram

![Architecture diagram](results/charts/architecture.png)

| Layer | What it does | Files |
|---|---|---|
| Prompting layer | Holds the structured Moody prompt and fills in the real order facts (`ORDER_CONTEXT`) for each request, so the model never has to guess | `prompts.md`, `SYSTEM_PROMPT` in `chat_compare.py` |
| API layer | Sends the same prompt to Gemini, Groq and local Ollama with streaming, and times the first token and the full reply | `chat_compare.py`, `local_model_test.py` |
| Logging system | Saves every raw reply and every measurement so results can be re-checked and re-priced | `responses/*.txt`, `results/*.csv` |
| Evaluation layer | A judge model scores each reply on 5 criteria and produces the ranking | `automated_eval.py`, `results/evaluations.json` |
| UI (bonus) | Streamlit chat app that reuses the same prompt and API code, and shows TTFB, tokens and cost for each reply | `app.py` |

<details>
<summary>Diagram source (Mermaid)</summary>

```mermaid
flowchart TB
  subgraph PL["1. PROMPTING LAYER"]
    direction LR
    T["3 Hinglish test messages<br/>late order, cancel, bad food"] --> P["Structured prompt, Moody persona<br/>plus ORDER_CONTEXT injected per request"]
  end

  subgraph AL["2. API LAYER (streaming, TTFB timed)"]
    direction LR
    G["Gemini 3.5 Flash-Lite<br/>Google API"]
    Q["gpt-oss-120b and 20b<br/>Groq API"]
    O["Qwen2.5 3B<br/>Ollama, local"]
  end

  subgraph LG["3. LOGGING SYSTEM"]
    direction LR
    R["responses/*.txt<br/>raw replies"]
    C["results/cost_latency.csv<br/>TTFB, latency, tokens, cost"]
    L["results/local_benchmark.csv<br/>tokens/s, RAM, GPU"]
  end

  subgraph EL["4. EVALUATION LAYER"]
    direction LR
    J["automated_eval.py<br/>judge scores 5 criteria"] --> E["results/evaluations.json<br/>scores and final ranking"]
  end

  REP["final_report.md<br/>charts, cost analysis, comparison"]
  UI["Streamlit chat app (app.py)<br/>live demo of the same prompt and models"]

  PL --> AL
  AL --> LG
  LG --> EL
  EL --> REP
  LG --> REP
  UI -.->|"reuses prompt and API code"| AL
```

</details>

---

## E. Limitations

1. **Small sample.** 3 messages x 1 run per model. Small score gaps are not reliable. Latency in particular needs repeated runs at different times.
2. **The judge is an LLM, and not independent.** The judge (gemini-3.1-flash-lite) is from the same family as the top-ranked model (Gemini 3.5 Flash-Lite), so it may favour it. The judge also missed the "tight monitor" claim in gpt-oss-120b's late-order reply. The ranking is a useful signal, not a ground truth. Checking the replies by hand is part of the method.
3. **Missing providers.** OpenAI GPT-4o/4.1, Claude and Cohere were not tested (no free API access). Results say nothing about how they compare.
4. **Free tiers and location.** Latency includes the network path from Chennai and any free-tier queueing. Production numbers may differ.
5. **Prices.** Groq prices come from a third-party tracker and should be confirmed in the Groq console. Nothing was billed.
6. **Only the structured prompt was benchmarked** across models. The zero-shot and few-shot prompts are designed and explained in `prompts.md` but not measured.
7. **Local RAM figure** undercounts (explained in section B).

---

## F. How to reproduce

```
pip install -r requirements.txt
pip install matplotlib
python chat_compare.py          # Part 2: API comparison  -> results/cost_latency.csv, responses/
python local_model_test.py      # Part 3: local model     -> results/local_benchmark.csv
python automated_eval.py        # Part 4: judge + ranking -> results/evaluations.json
python make_report_assets.py    # Part 5: charts + repriced CSV
streamlit run app.py            # bonus UI
```