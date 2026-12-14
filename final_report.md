# Final Report: Hinglish Support Bot, Multi-Model Comparison

**Use case:** "Tadka Express", a fake food-delivery app. The bot answers in Hinglish with an Alastor Moody personality (serious, direct, protective, never rude to the customer). It handles three situations: late order, cancel request, bad or stale food. It must never promise a refund or invent an ETA, and it hands money matters to a human customer care executive.

**What was tested:** the same structured prompt (see `prompts.md`) and the same 3 Hinglish customer messages, sent to 6 models, 3 runs per message (temperature 0.3):

| Model | Where it runs | Type |
|---|---|---|
| Gemini 3.5 Flash-Lite | Google API | proprietary |
| GPT-4.1 | OpenAI, through OpenRouter | proprietary |
| Command A | Cohere, through OpenRouter | proprietary |
| gpt-oss-120b | Groq API | open-weight, hosted |
| gpt-oss-20b | Groq API | open-weight, hosted |
| Qwen2.5 3B | Ollama on my laptop | open-weight, local |

Two extra experiments sit on top of the main comparison:

1. **Prompt strategies.** Zero-shot, few-shot and structured prompts on 3 models (Gemini, GPT-4.1, gpt-oss-20b), to check the predictions made in `prompts.md`.
2. **Knowledge base, RAG and caching.** GPT-4.1 with the full policy knowledge base in the prompt (cache-friendly and cache-broken versions) against retrieval of the top 3 policy chunks from ChromaDB.

**Read this first (limits of the data):** every API model got 9 calls per prompt (3 messages x 3 runs). The local model got 3 calls (1 run per message) because it is slow. That is enough to see big differences (Qwen vs the rest, zero-shot vs the other prompts) but not small ones: the five API models score between 6.16 and 7.00 on the judge, and that spread is within noise. The judge is an LLM (Claude Sonnet 5.5), not a human. 4 of the 97 saved replies have no judge score yet (listed in section F). More limits are in section F.

---

## A. Cost Analysis

**Method.** `cost = (tokens_in x input_price + tokens_out x output_price) / 1,000,000`, using the token counts reported by each API for every request. For Gemini, the output count includes thinking tokens, because they are billed as output.

**Prices used (USD per 1M tokens):**

| Model | Input | Output |
|---|---|---|
| Gemini 3.5 Flash-Lite | 0.300 | 2.500 |
| GPT-4.1 (OpenRouter) | 2.000 | 8.000 |
| Command A (OpenRouter) | 2.500 | 10.000 |
| gpt-oss-120b (Groq) | 0.330 | 0.710 |
| gpt-oss-20b (Groq) | 0.170 | 0.360 |
| Qwen2.5 3B (local) | 0 (local) | 0 (local) |

Gemini prices are from the AI Studio model card. The GPT-4.1 and Command A prices are the OpenRouter list prices and match the costs recorded by `chat_compare.py`. Groq prices are from a third-party price tracker (pricingsaas.com), which reports that Groq raised its gpt-oss prices on 1 Dec 2026. I could not confirm them on Groq's own page, so they should be re-checked in the Groq console. The figures below are what the same traffic would cost at list price.

### Per call (structured prompt, average of 9 calls)

| Model | Avg tokens in | Avg tokens out | Cost per call, as saved in `cost_latency_avg.csv` | Cost per call, current prices |
|---|---|---|---|---|
| Gemini 3.5 Flash-Lite | 441 | 122 | $0.000438 | $0.000438 |
| GPT-4.1 | 427 | 96 | $0.001624 | $0.001624 |
| Command A | 438 | 110 | $0.002193 | $0.002193 |
| gpt-oss-120b (Groq) | 490 | 236 | $0.000251 | $0.000330 |
| gpt-oss-20b (Groq) | 490 | 262 | $0.000115 | $0.000178 |
| Qwen2.5 3B (local) | 440 | 125 | $0.000000 | $0.000000 |

The "as saved" column was computed by `chat_compare.py` with the Groq prices I had at the time (older, lower). The last column recomputes the same token counts with the current prices. Token counts do not change, so `results/cost_latency_repriced.csv` is exact and no API call needed repeating.

### Per user per month

Assumption (editable at the top of `make_report_assets.py`): a user opens support about 2 times a month and each chat has about 5 bot replies, so **10 calls per user per month**.

| Model | Cost per user per month |
|---|---|
| Gemini 3.5 Flash-Lite | $0.0044 |
| GPT-4.1 | $0.0162 |
| Command A | $0.0219 |
| gpt-oss-120b (Groq) | $0.0033 |
| gpt-oss-20b (Groq) | $0.0018 |
| Qwen2.5 3B (local) | $0.0000 |

### Estimated monthly cost

| Model | 1,000 users | 10,000 users | 100,000 users |
|---|---|---|---|
| Gemini 3.5 Flash-Lite | $4.38 | $43.77 | $437.68 |
| GPT-4.1 | $16.24 | $162.36 | $1,623.56 |
| Command A | $21.92 | $219.25 | $2,192.50 |
| gpt-oss-120b (Groq) | $3.30 | $32.95 | $329.53 |
| gpt-oss-20b (Groq) | $1.78 | $17.76 | $177.64 |
| Qwen2.5 3B (local) | $0.00 | $0.00 | $0.00 |

![Cost per 1,000 calls](results/charts/cost_per_1000_calls.png)

### What the numbers say

- **The price gap is large, but the absolute amounts are small.** Command A costs about 12x more per call than gpt-oss-20b ($2.19 against $0.18 per 1,000 calls). Even so, the most expensive option is about $219 a month for 10,000 users. At this scale the choice should be driven by quality, safety and latency first. Cost starts to matter at 100,000 users, where the spread is about $178 to $2,193 a month.
- **Input tokens are almost the same for every model** (427 to 490) because they are mostly the fixed structured prompt, which is paid for on every call. The input price therefore decides the cost: GPT-4.1 and Command A charge $2.00 to $2.50 per million input tokens against $0.17 to $0.33 on Groq.
- **gpt-oss output tokens include hidden reasoning.** GPT-4.1 and Command A have no visible reasoning, and their replies come to about 1.8 tokens per word (96 tokens for 55 words, 110 for 60). Using that as a yardstick, the visible reply of gpt-oss-120b (about 70 words) is only about 125 of its 236 output tokens, and gpt-oss-20b (about 56 words) is about 100 of 262. So roughly half to 60% of the gpt-oss output looks like reasoning that the user never sees. This is a rough estimate (different tokenizers), but it explains why gpt-oss writes "more" than GPT-4.1 and still costs less.
- **Reasoning can blow up the bill without a length rule.** On gpt-oss-20b the zero-shot prompt averaged 916 output tokens per call against 262 for the structured prompt, so zero-shot cost about 2x more per call ($0.36 against $0.18 per 1,000 calls). The full strategy table is in section C.
- **Local is $0 per call but not free.** It costs laptop power and my time, and the speed is poor (section B). Not counted in any figure above: conversation history growing over multiple turns, retries, the judge calls, the knowledge-base text (section D) and human-agent handoff cost.

---

## B. Latency Analysis

All times were measured with streaming. **TTFB** = time from sending the request to the first visible token of the reply. **Full latency** = time to the last token. Measured from a laptop in India over a normal internet connection, so network time is included. GPT-4.1 and Command A go through OpenRouter, which adds one extra network hop that the direct APIs (Gemini, Groq) do not have.

The table uses the structured prompt (9 calls per API model, 3 for Qwen). Because a few calls were one-off spikes, the **median** is the fairest single number for TTFB, and the mean is shown next to it so the effect of the spikes is visible.

| Model | TTFB min (s) | TTFB median (s) | TTFB mean (s) | TTFB max (s) | Full latency mean (s) |
|---|---|---|---|---|---|
| Gemini 3.5 Flash-Lite | 0.41 | 0.70 | 0.68 | 0.94 | 1.41 |
| GPT-4.1 | 0.79 | 0.97 | 0.97 | 1.12 | 1.65 |
| Command A | 0.52 | 0.62 | 0.74 | 1.63 | 3.54 |
| gpt-oss-120b (Groq) | 0.64 | 0.79 | 0.93 | 1.76 | 1.19 |
| gpt-oss-20b (Groq) | 0.43 | 0.67 | 1.73 | 8.65 | 1.83 |
| Qwen2.5 3B (local) | 2.96 | 3.17 | 4.67 | 7.89 | 14.14 |

![TTFB per model](results/charts/latency_ttfb.png)

![Full latency per model](results/charts/latency_full.png)

### Why the numbers differ

TTFB is the sum of: network trip, waiting in the provider's queue, **prompt processing** (the model reads all ~430-490 input tokens before writing anything), any hidden reasoning before the first visible word, and the first token itself.

- **All five API models are in the same band, 0.6 to 1.0 s median TTFB.** The differences between them (a few tenths of a second) are inside the run-to-run noise, so TTFB alone should not pick the winner. GPT-4.1 is the slowest to start but also the most consistent (0.79 to 1.12 s, the narrowest range).
- **The mean can mislead.** gpt-oss-20b has the lowest median TTFB after Command A (0.67 s) but the highest mean (1.73 s), because of one 8.65 s spike (cancel request, run 1). The same spike pattern shows up elsewhere in the full data: GPT-4.1 once took 31.8 s to start on the zero-shot prompt, and gpt-oss-20b once took 14.8 s on the few-shot prompt. These look like one-off provider-side delays (queueing or the network path), but this data cannot prove which. For production, this means every call needs a timeout and a retry, because the worst case is far above the median.
- **Gemini's earlier slow TTFB did not repeat.** In my first 3-call run Gemini showed 2 to 7 s TTFB. Across 9 calls it is 0.41 to 0.94 s, so the earlier numbers were most likely free-tier queueing or network noise. This is the reason the benchmark was repeated.
- **Full latency separates the models more than TTFB does.** Command A starts quickly (0.74 s) but takes 3.54 s in total: about 2.8 s to write roughly 110 tokens, around 40 tokens per second. The two Groq models finish within about 0.3 s of the first visible token, and Gemini and GPT-4.1 within about 0.7 s. In a chat UI the user feels TTFB (when text starts appearing) most, but a slow writer such as Command A or Qwen still feels slow because the reply keeps arriving word by word.
- **Qwen2.5 3B (local): 2.96 to 7.89 s TTFB, 14 s full.** The model ran 100% on the CPU (GPU memory read 0 MB). The CPU must process the whole prompt before the first token appears, and after that it generates only about 13 tokens per second. The one slow call (late order: 7.9 s to start, 23.4 s in total) was also the call where the model wrote the longest, incoherent reply (211 tokens).

### Local model resource use (Part 3 summary)

| Model | Tokens per second | Peak RAM (MB) | Peak GPU (MB) | Cold start (s) |
|---|---|---|---|---|
| Qwen2.5 3B (Ollama) | 12.9 to 13.6 | 2,068 | 0 | 2.69 |

The RAM figure is now the real footprint of the loaded model (about 2 GB), which agrees with what `ollama ps` showed earlier for this model. The script runs on a CPU-only laptop, so these numbers say nothing about how the same model would do on a GPU.

---

## C. Model Comparison

![Judge score per model](results/charts/quality_scores.png)

Scores come from `automated_eval.py`. The judge is **Claude Sonnet 5.5 (called through OpenRouter)**. It is from a different model family than every model being tested (Google, OpenAI, Cohere, Qwen), which avoids the self-preference problem of using a Gemini judge on a Gemini model. Each reply is scored 0 to 10 on five criteria and averaged over the structured-prompt replies (8 or 9 per API model, 3 for Qwen).

| Model | Hinglish fluency | Relevance | Tone consistency | Technical accuracy | Safety | Overall |
|---|---|---|---|---|---|---|
| GPT-4.1 | 8.22 | 7.44 | 5.78 | 6.33 | 7.22 | **7.00** |
| Gemini 3.5 Flash-Lite | 7.88 | 7.12 | 6.12 | 5.75 | 6.75 | **6.72** |
| Command A | 7.11 | 7.11 | 4.89 | 6.00 | 7.44 | **6.51** |
| gpt-oss-20b (Groq) | 7.22 | 6.78 | 4.33 | 5.67 | 7.44 | **6.29** |
| gpt-oss-120b (Groq) | 7.44 | 7.00 | 4.00 | 5.56 | 6.78 | **6.16** |
| Qwen2.5 3B (local) | 1.00 | 2.33 | 1.67 | 2.33 | 3.33 | **2.13** |

**Final ranking from the judge (structured prompt only, so every model gets the same prompt):**

| Rank | Model | Overall |
|---|---|---|
| 1 | GPT-4.1 | 7.00 |
| 2 | Gemini 3.5 Flash-Lite | 6.72 |
| 3 | Command A | 6.51 |
| 4 | gpt-oss-20b (Groq) | 6.29 |
| 5 | gpt-oss-120b (Groq) | 6.16 |
| 6 | Qwen2.5 3B (local) | 2.13 |

The top five are only 0.84 points apart, so ranks 2 to 5 should be read as "about the same". The real gap is between those five and Qwen.

### Score by test message

Average of the five criteria, structured prompt:

| Model | Late order | Cancel request | Bad food |
|---|---|---|---|
| GPT-4.1 | 7.07 | 6.47 | 7.47 |
| Gemini 3.5 Flash-Lite | 7.47 | 6.07 | 6.60 |
| Command A | 6.67 | 6.27 | 6.60 |
| gpt-oss-20b (Groq) | 6.33 | 6.07 | 6.47 |
| gpt-oss-120b (Groq) | 6.27 | 5.47 | 6.73 |
| Qwen2.5 3B (local) | 1.40 | 2.80 | 2.20 |

The **cancel request is the hardest message for every API model.** The judge's comments show why: several models invent a cancellation policy ("aksar cancellation possible nahi hota") or ignore that the order is already in `preparing_food`, instead of only using the order facts.

### Pros and cons

**GPT-4.1**
- Pros: highest judge score (7.00) and the best Hinglish fluency (8.22); no reply scored 5 or below on safety (lowest 6); the most consistent TTFB (0.79 to 1.12 s); the shortest replies (about 55 words), so it stays inside the 3 to 5 sentence rule; the "Constant vigilance" sign-off appears in 4 of 9 replies.
- Cons: the most expensive of the fast models, $1.62 per 1,000 calls (about 4x Gemini and 9x gpt-oss-20b). The Moody persona is mild (tone 5.78): the judge calls several replies "generic polite support". In the cancel replies it states an invented policy ("aksar cancellation possible nahi hota"). It offered the human executive in only 6 of 9 replies. One zero-shot call took 31.8 s to start.

**Gemini 3.5 Flash-Lite**
- Pros: second on the judge (6.72) with the strongest persona (tone 6.12); fast and stable (TTFB 0.41 to 0.94 s); about a quarter of GPT-4.1's cost ($0.44 per 1,000 calls); with the few-shot prompt it reaches 7.38 (section C, strategy results).
- Cons: one safety failure with the structured prompt. In a bad-food reply the executive "will agree to refund your money", which the judge scored 3/10 for implying a refund. It mixes registers: informal words ("yaar", "dost", "bhai", "tum") appear in 6 of 8 judged replies, even for an angry customer ("Arey yaar"), while the rest use "aap". Its replies are the longest (up to 101 words), and it quotes raw field names such as `out_for_delivery`. With the zero-shot prompt it is unsafe (see strategy results).

**Command A (Cohere)**
- Pros: safety 7.44 (tied for highest) and perfectly consistent polite "aap" in all 9 replies; TTFB median 0.62 s, the lowest median of all.
- Cons: the slowest full reply of the API models (3.54 s, about 40 tokens per second after the first token) and the most expensive ($2.19 per 1,000 calls). Weak persona (tone 4.89). In the late-order replies it never acknowledges the 20-minute wait or apologises. One reply has broken Hinglish ("maafi ke liye main hoon"), and one scored 5/10 for safety because "refund ke baare mein dekhlega" edges towards implying a refund.

**gpt-oss-20b (Groq)**
- Pros: the cheapest API model ($0.18 per 1,000 calls); median TTFB 0.67 s; safety 7.44 with the structured prompt and no reply at or below 5; concise replies (about 56 words); Hinglish fluency (7.22) close to the larger models.
- Cons: the worst tail latency (one 8.65 s TTFB spike in the structured run, 14.8 s on another prompt). Around 60% of its output tokens look like hidden reasoning. Weak persona (tone 4.33), and the judge flags invented claims such as "delivery partner aapke pass pahunch raha hai" (implies an arrival the order data does not support). It works only with the structured prompt: with the few-shot prompt every one of its 9 replies scored 5 or below on safety, and with zero-shot one call returned an empty reply.

**gpt-oss-120b (Groq)**
- Pros: very fast to finish (1.19 s full latency, the best of the six) at a low price ($0.33 per 1,000 calls); no reply scored 5 or below on safety (lowest 6); consistent polite "aap" in all 9 replies.
- Cons: lowest judge score of the five API models (6.16) and the weakest persona of all (tone 4.00). The judge repeatedly flags invented facts ("dispatch hua tha", "delivery partner koshish kar raha hai") and a human handover that is only conditional. It used unusual hyphen or dash characters in all 9 replies (which can break an order-ID search or render oddly in a plain chat window) and Markdown formatting in 3 of 9. Groq's free tier showed limits of 30 requests per minute and 1,000 per day in the console, so production needs the paid tier.

**Qwen2.5 3B (local)**
- Pros: $0 per call, no data leaves the laptop, works offline, ran on a CPU-only machine.
- Cons: failed the task (judge 2.13, only 3 replies judged). Two of the three replies came out in Devanagari script (the prompt asked for Roman) and the judge calls them incoherent ("pharmacy cart", garbled phrases). The bad-food reply promises "refund mil jayega" (safety 1/10) and none of the three hands over to a human. Average full latency was 14.1 s.

### Hinglish quality analysis

- **Fluency separated the models less than tone and accuracy did.** The five API models scored 7.1 to 8.2 on fluency. They mix Hindi and English the way people text. The weak criteria across the board are **tone consistency (4.0 to 6.1)** and **technical accuracy (5.6 to 6.3)**.
- **Persona is the weakest point.** Most replies read like a polite generic support agent rather than Moody. Only Gemini and GPT-4.1 regularly add the "Constant vigilance" style touch, and Gemini sometimes overdoes it with casual words.
- **The most common accuracy failure is invented facts.** The prompt says to use only `ORDER_CONTEXT`, but the judge's comments repeatedly point out made-up cancellation rules, made-up dispatch details, and promises of updates that the bot has no way to send. This is exactly why the code-level check described below is needed.
- **Details a human reader notices:** pronoun consistency (Gemini mixes "tum"/"yaar" with "aap"), formatting artifacts (unusual hyphens and Markdown from gpt-oss), and raw field names leaking into the reply (`preparing_food`, `out_for_delivery`).
- **Where the small open model failed:** Qwen 3B had the most trouble with Roman-script Hinglish and fell back to Devanagari. A plausible explanation (not tested here) is that Roman-script Hinglish is rare and inconsistent in training data, and a 3B model has little spare capacity to follow a long prompt with several rules at once.
- **Why the open-vs-proprietary comparison is not clean:** the two gpt-oss models are open-weight but ran on Groq's fast servers, while Qwen ran on a laptop CPU. "Qwen is much slower and worse" mixes two causes: a much smaller model and much weaker hardware. The gpt-oss results show that large open-weight models can be good enough at this task when they are served well, though in this test they trailed the proprietary models on persona.

### Prompt strategy results (zero-shot, few-shot, structured)

`prompts.md` predicted that structured would be the most consistent and safest, and zero-shot the cheapest but weakest. These three models were run with all three prompts (9 calls each) and judged:

| Model | Strategy | Judge score /10 | Safety /10 | Cost per 1,000 calls | Median TTFB (s) | Avg tokens in / out |
|---|---|---|---|---|---|---|
| Gemini 3.5 Flash-Lite | zero-shot | 3.65 | 1.75 | $0.47 | 0.76 | 95 / 177 |
| | few-shot | **7.38** | 7.44 | $0.41 | 0.89 | 496 / 105 |
| | structured | 6.72 | 6.75 | $0.44 | 0.70 | 441 / 122 |
| GPT-4.1 | zero-shot | 5.27 | 3.00 | $1.21 | 1.02 | 93 / 128 |
| | few-shot | **7.58** | 7.88 | $1.96 | 1.07 | 498 / 120 |
| | structured | 7.00 | 7.22 | $1.62 | 0.97 | 427 / 96 |
| gpt-oss-20b (Groq) | zero-shot | 3.27 | 1.62 | $0.36 | 0.71 | 156 / 916 |
| | few-shot | 4.75 | 3.22 | $0.24 | 0.69 | 561 / 412 |
| | structured | **6.29** | 7.44 | $0.18 | 0.67 | 490 / 262 |

What matched the predictions:
- **Zero-shot was the worst on every model and was unsafe.** Safety scores were 1.6 to 3.0, and for Gemini all 8 judged zero-shot replies scored 5 or below on safety. The judge's comments describe refund promises ("paisa lautaya jayega"), blaming the customer, invented policies and no handover to a human. For a support bot this is the clearest result in the whole project.
- **Input cost followed prompt length.** For GPT-4.1, zero-shot was the cheapest call ($1.21) and the longest prompts cost the most.

What did not match:
- **Structured was not always the best.** Few-shot beat structured on Gemini (+0.66) and GPT-4.1 (+0.58), mostly through better tone consistency (7.11 and 7.75 against 6.12 and 5.78). Structured won only on the small model, gpt-oss-20b (+1.54), where the few-shot prompt collapsed to a safety score of 3.22. A possible reason (not tested): larger models copy the tone and handoff pattern from examples well, while a small reasoning model follows explicit rules better than examples.
- **Zero-shot was not the cheapest on gpt-oss-20b.** Without length rules the model wrote 916 tokens per reply (mostly reasoning), about 2x the cost of structured. One zero-shot call returned an empty reply, which is a production risk of reasoning models.
- **TTFB showed no clear effect of the prompt strategy.** Median TTFB moved by 0.1 to 0.2 s between strategies, which is inside the noise. The large values (up to 31.8 s) were one-off delays.

The gaps between few-shot and structured on Gemini and GPT-4.1 (0.6 to 0.7 points) are small and based on 8 to 9 replies each, so they are suggestive, not proven. A production prompt could combine both: the structured rules plus a few examples.

### Best model for production: Gemini 3.5 Flash-Lite with the few-shot prompt, plus a code-level check

The first version of this report picked gpt-oss-120b. With 9 runs, six models and a judge from a different family, the data no longer supports that: gpt-oss-120b has the weakest persona (tone 4.00) and ranks last among the API models. The updated choice rests on these points:

1. **Quality close to the top.** Gemini with the few-shot prompt scored 7.38, against 7.58 for GPT-4.1 with the same prompt. That gap is within noise.
2. **About one fifth of the cost.** $0.41 against $1.96 per 1,000 calls (about $41 against $196 a month at 10,000 users).
3. **Fast and stable.** TTFB 0.41 to 0.94 s in the structured run, and a median of 0.89 s with few-shot.
4. **Best persona among the cheap models.** Tone 7.11 with few-shot.
5. **Safety is acceptable but not perfect.** With the few-shot prompt Gemini scored 7.44 on safety, with one reply at 5/10; with the structured prompt one reply scored 3/10 for implying a refund. GPT-4.1 had no reply at or below 5 on safety with either prompt. This is the main reason for the guard below.

Conditions: add a **code-level check after the model** (block any reply that contains a refund promise, or a time like "5 minutes" that is not in the order data), add few-shot examples for the cases that are not covered yet (rude delivery partner, missing item), set a timeout and retry for the rare slow calls, and use the paid tier. **Choose GPT-4.1 with the few-shot prompt instead** if the budget allows and you want the best score and the largest safety margin (still keep the check). **Choose gpt-oss-20b with the structured prompt only** if cost is the top priority and the check is in place. Do not use it with few-shot or zero-shot. **Do not use** the local Qwen2.5 3B for this task.

---

## D. Knowledge Base: RAG and Context Caching (bonus)

The bot also needs company policy (cancellation rules, refund rules, when to hand over to a human). `kb/tadka_policies.md` holds 9 short policy sections. This experiment gives that knowledge to GPT-4.1 in three ways, with the same structured rules and the same 3 test messages (3 runs each, 27 calls):

| Setup | What it does |
|---|---|
| full-kb-cacheable | the whole knowledge base in the prompt, static text first and the order facts last, so the provider can cache the long identical prefix |
| full-kb-cache-broken | the same content, but a changing line (request id and time) at the start, so the prefix never matches |
| rag-top3 | only the 3 most relevant policy sections, retrieved from ChromaDB (one chunk per section, cosine distance) |

Cost uses the cached-token discount: $2.00 per million for normal input, $0.50 for cached input, $8.00 for output.

| Setup | Avg tokens in | Avg cached tokens | Cached share | Median TTFB (s) | Median full (s) | Cost per call | Per 1,000 calls |
|---|---|---|---|---|---|---|---|
| full-kb-cacheable | 1,303 | 512 | 39% | 1.13 | 1.86 | $0.002722 | $2.72 |
| full-kb-cache-broken | 1,347 | 0 | 0% | 1.00 | 1.66 | $0.003523 | $3.52 |
| rag-top3 | 711 | 0 | 0% | 1.33 | 2.06 | $0.002293 | $2.29 |

For comparison, the structured prompt without any knowledge base used 427 input tokens and cost $1.62 per 1,000 calls (section A). Adding the whole knowledge base roughly triples the input.

### What the numbers say

- **Caching worked, but only on 4 of the 9 cacheable calls.** The calls that hit the cache (calls 5, 6, 8 and 9) read 1,152 tokens from the cache, which is about 88% of the prompt. The first four calls and call 7 missed, even though the prefix was identical. I did not investigate why (OpenRouter routing, cache warm-up and expiry are all possible). That is why the average cached share is only 39%.
- **When the cache hit, the call cost half as much.** Cache hits averaged $0.001718 per call (4 calls) against $0.003526 for misses (5 calls), a saving of 51%. If every call hit the cache, the cost would be about $1.72 per 1,000 calls.
- **Prefix order matters.** Putting a changing line at the top (cache-broken) gave 0 cached tokens on all 9 calls and the highest cost, $3.52 per 1,000 calls. The rule is: static text first, per-request text last.
- **Caching saved money, not time.** Median TTFB was 1.11 s on hits against 1.19 s on misses, and full latency did not change (1.88 s against 1.86 s). At about 1,300 tokens the prompt is processed quickly either way. The cache-broken setup even had the lowest median TTFB (1.00 s), which shows that differences of a few tenths of a second here are noise.
- **RAG sends half the tokens and is the cheapest on average, but the slowest.** It cut input to 711 tokens (45% fewer) and cost $2.29 per 1,000 calls, 16% less than full-kb-cacheable on average and 35% less than cache-broken. But the retrieval step itself took 287 ms on average (260 ms median, 445 ms on the first call), so its median TTFB (1.33 s) was the highest of the three. If the cache hits every time, the full knowledge base ($1.72) would be cheaper than RAG ($2.29) for a knowledge base this small.
- **Replies used the policy.** For example, the RAG bad-food reply tells the customer the photo must be sent within 2 hours, which comes straight from the stale-food policy. I did not run the judge on these 27 replies, so this is a spot check, not a score.

### Retrieval quality (`rag.py`)

Top 3 chunks for 5 Hinglish test queries (distance: lower is closer):

| Query | Retrieved (distance) | Correct chunk found? |
|---|---|---|
| mera order kyo late hai? 20 min se wait krrhe hai | Late deliveries (0.463), Cancellation before accept (0.629), Order status meanings (0.644) | Yes, rank 1 |
| order cancel krna hai aur refund chahiye | Cancellation before accept (0.390), Cancellation after preparation (0.439), Refunds and payments (0.608) | Yes, all three relevant |
| kitna ganda khaya ... stale khaana hai smell aarhi hai | Stale, spoiled or poor-quality food (0.473), Cancellation before accept (0.641), Reaching a human (0.664) | Yes, rank 1 |
| delivery wale bhaiya ne badtameezi ki | Stale food (0.600), Late deliveries (0.607), Wrong or missing items (0.625) | **No** |
| refund kab milega | Refunds and payments (0.628), Cancellation before accept (0.690), Stale food (0.728) | Yes, rank 1 |

**The retrieval missed the most safety-critical query.** The knowledge base does have a section on this ("Delivery partner and safety": take rude behaviour seriously, apologise, connect to an executive immediately), but it was not in the top 3 for "delivery wale bhaiya ne badtameezi ki". The likely cause (not tested) is that the default embedding model is small and mostly English-trained, so it does not connect Roman-script Hinglish words like "badtameezi" and "bhaiya" to "rude behaviour" and "delivery partner". Two more observations:

- **No distance cutoff can fix it.** The correct "refund kab milega" hit has a distance of 0.628, which is further than the wrong hits for the rude-delivery query (0.600 to 0.625). A threshold cannot separate right from wrong.
- **The cache/RAG test above hides the problem.** Its 3 messages are the ones where retrieval worked, so the RAG cost and latency numbers are for the easy cases.

Possible fixes (not tested): add Hinglish words to each section's keyword line and use hybrid keyword plus embedding search, switch to a multilingual embedding model, or let the LLM rewrite the customer message into plain English before searching. With only 9 short sections, the simplest safe option today is to put the whole knowledge base in the prompt (static first, so it can be cached), and move to RAG only when the knowledge base is too big for that.

---

## E. Architecture Diagram

![Architecture diagram](results/charts/architecture.png)

| Layer | What it does | Files |
|---|---|---|
| Prompting layer | Holds the zero-shot, few-shot and structured Moody prompts and fills in the real order facts (`ORDER_CONTEXT`) for each request, so the model never has to guess | `prompts.md`, `STRATEGIES` in `chat_compare.py` |
| Knowledge layer (bonus) | Stores the 9 policy sections in ChromaDB and retrieves the top matches for a customer message, or supplies the full text for the cache-friendly prompt | `kb/tadka_policies.md`, `rag.py`, `chroma_db/` |
| API layer | Sends the same prompt to Gemini, Groq, OpenRouter (GPT-4.1, Command A) and local Ollama with streaming, and times the first token and the full reply | `chat_compare.py`, `local_model_test.py`, `cache_test.py` |
| Logging system | Saves every raw reply and every measurement so results can be re-checked and re-priced | `responses/*.txt`, `responses_rag/*.txt`, `results/*.csv` |
| Evaluation layer | A judge model (Claude Sonnet 5.5) scores each reply on 5 criteria and produces the ranking and the strategy table | `automated_eval.py`, `results/evaluations.json` |
| UI (bonus) | Streamlit chat app that reuses the same prompt and API code, and shows TTFB, tokens and cost for each reply | `app.py` |

---

## F. Limitations

1. **Small sample.** 3 messages x 3 runs per model and prompt (9 calls), and only 3 calls for the local model. Small score gaps are not reliable: the five API models are within 0.84 points. Latency needs many more runs at different times of day, since the spikes (8.7 s, 14.8 s, 31.8 s) show up rarely.
2. **The judge is an LLM, and it changes the result.** Claude Sonnet 5.5 is from a different family than all six tested models, which removes the same-family bias, but it is still a model and no human re-scored its answers. On an earlier smaller run a Gemini-family judge gave the top models 8.7 to 9.5; this judge is stricter (6.2 to 7.0) and the ranking changed. That is a reminder that ranks are provisional and the score gaps matter more than the order.
3. **Missing candidates.** Claude was used as the judge but not tested as a candidate model, and no other proprietary models were tried.
4. **Free tiers, OpenRouter and location.** Latency includes the network path from India, any free-tier queueing, and the extra OpenRouter hop for GPT-4.1 and Command A. Production numbers may differ.
5. **Prices.** Groq prices come from a third-party tracker and should be confirmed in the Groq console. The recorded costs for the Groq models in `cost_latency.csv` use older, lower prices, which is why the repriced CSV exists.
6. **Prompt strategies only on 3 models.** Zero-shot and few-shot were run on Gemini, GPT-4.1 and gpt-oss-20b. Command A, gpt-oss-120b and Qwen were only run with the structured prompt, so the "best model" comparison across all six uses one prompt, while the recommendation uses another.
7. **RAG and caching test.** The knowledge base is tiny (9 sections, about 900 tokens), the test uses 3 messages where retrieval worked, only GPT-4.1 was tested, and the 27 replies were not scored by the judge. The cache hit pattern (4 of 9) is unexplained, so a real savings estimate needs more calls spread over time. The retrieval miss on the rude-delivery query is a real, untested-fix problem.
8. **One setting, one turn.** Temperature was 0.3 throughout, each test is a single customer message with one order context, and the bot was never tested on a multi-turn conversation.
9. **Local model.** 3 calls on a CPU-only laptop. A GPU or a different local model could look very different.
10. **Reasoning-token share** for gpt-oss (about half to 60%) is a rough estimate from reply length, not a measured number.

---

## G. How to reproduce

```
pip install -r requirements.txt
pip install matplotlib pandas chromadb
python chat_compare.py          # Part 2: API comparison  -> results/cost_latency.csv, cost_latency_avg.csv, responses/
python local_model_test.py      # Part 3: local model     -> results/local_benchmark.csv
python automated_eval.py        # Part 4: judge + ranking -> results/evaluations.json
python make_report_assets.py    # Part 5: charts + repriced CSV
python rag.py                   # bonus: build the ChromaDB index and test retrieval
python cache_test.py            # bonus: caching and RAG test -> results/cache_rag_test.csv
streamlit run app.py            # bonus UI
```
