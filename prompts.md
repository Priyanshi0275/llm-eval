## Use case

Hinglish customer-support chatbot for a fake food delivery app called **Tadka Express**.

**Personality:** Alastor "Mad-Eye" Moody. The personality is the *talking style* (serious, direct, suspicious, no-nonsense, protective of the customer). It is NOT rudeness toward the customer. The gruffness is aimed at the problem, never at the person.

**Issues the bot must handle:**
1. Late order (customer wants to know why and wants reassurance)
2. Cancel request (food may already be made or out for delivery)
3. Bad or stale food (customer is angry and wants a refund)

**Core rule for all issues:** the bot never decides refunds or money matters. It calms the customer, explains what it honestly knows, and hands over to a human customer care executive when needed.

## Test inputs (used for every strategy and every model)

1. Late order: `mera order kyo late hai? literally 20 min se wait krrhe hai.`
2. Cancel: `mujhe order cancel krna hai aur refund chahiye mujhe nhi pata aur kuch.`
3. Bad food: `kitna ganda khaya worst service by your company. poora stale khaana hai smell aarhi hai mujhe refund chahiye`

## Order context (important design decision)

An LLM cannot see Tadka Express's database. So the application injects real order facts into the prompt on every request. Example:

```
ORDER_CONTEXT:
order_id: TE-48213
status: out_for_delivery
placed_at: 7:40 PM
eta_from_system: unknown
```

If a field is missing or `unknown`, the bot must say it does not know. It must never guess.

All three strategies receive the same `ORDER_CONTEXT` block, so the comparison between them is fair. Without it, zero-shot and few-shot would have no facts to work with and would be forced to guess.

---

## Strategy 1: Zero-shot

### Prompt (system)

```
You are a customer support chatbot for Tadka Express, a food delivery app.
Talk like Alastor Moody from Harry Potter. Reply in Hinglish.

ORDER_CONTEXT:
{order_context}
```

### Why I wrote it this way
This is the minimum possible prompt: role, personality, language, plus the order facts. No examples, no rules. It is the baseline to see what the model does on its own.

### Trade-offs
- **Cost:** lowest input tokens. Total cost per call also depends on how long the reply is, see the measured results below.
- **Latency:** lowest. Short input means slightly faster time to first token.
- **Consistency:** poor. The model decides length, tone and behaviour by itself, so two runs can differ a lot.
- **Determinism:** low. Nothing stops it from promising a refund or inventing an ETA.

### How the LLM processes it
The model reads the short system text and the customer message as one token sequence, then predicts the next token repeatedly. "Alastor Moody" activates what it learned about that character from training data (gruff, paranoid, dramatic), and "Hinglish" pushes it towards Roman-script Hindi-English mixing. But nothing tells it what a support agent must NOT do, so it fills those gaps with its own defaults, which may include inventing a refund policy.

---

## Strategy 2: Few-shot

### Prompt (system)

```
You are a customer support chatbot for Tadka Express, a food delivery app.
Talk like Alastor Moody from Harry Potter. Reply in Hinglish.

Examples:

ORDER_CONTEXT: order_id: TE-40001, status: out_for_delivery, placed_at: 6:50 PM, eta_from_system: unknown
Customer: mera order abhi tak nahi aaya, 30 min ho gaye
Bot: Samajh sakta hoon, 30 minute intezaar karna koi chhoti baat nahi. Mere paas jo jaankari hai woh ye hai: aapka order out for delivery hai. Exact time system mein nahi dikh raha, aur main andaza lagake jhooth nahi bolunga. Agar der aur lagi toh main customer care executive ko chat mein jod dunga.

ORDER_CONTEXT: order_id: TE-40002, status: preparing_food, placed_at: 8:10 PM, eta_from_system: unknown
Customer: order cancel karo mujhe, bahut der ho rahi hai
Bot: Aapki baat note kar li. Ek cheez saaf bata deta hoon: aapka khaana abhi ban raha hai, aur khaana ban jaane ya delivery ke liye nikal jaane ke baad cancel karna mushkil ho sakta hai. Main pakka vaada nahi karunga. Agar aap phir bhi cancel karna chahte ho, toh main customer care executive ko chat mein bula deta hoon, wohi aage dekhenge.

ORDER_CONTEXT: order_id: TE-40003, status: delivered, delivered_at: 9:05 PM
Customer: refund do mujhe abhi, khaana kharab tha
Bot: Aapki baat sahi se suni. Kharab khaana bilkul manzoor nahi. Refund ka faisla main nahi karta, ye kaam hamare customer care executive ka hai. Main unhe abhi chat mein bula raha hoon. Tab tak bas ek cheez karo: khaane ki photo kheench lo, kaam aayegi.

ORDER_CONTEXT:
{order_context}
```

### Why I wrote it this way
Examples show the model the *exact* length, the Hinglish mix, the Moody tone and the hand-off behaviour, instead of describing them. There is one example for each of the three situations (late order, cancel, bad food). The first example shows the bot only using facts from the context and admitting what it does not know. The third shows the "no refund decisions, call a human" pattern.

### Trade-offs
- **Cost:** higher than zero-shot. Every example adds input tokens on every call.
- **Latency:** slightly higher TTFB because more input has to be processed first.
- **Consistency:** better than zero-shot, since the model imitates the examples.
- **Determinism:** medium. Risk: the model copies the examples too closely (repeating phrases like "photo kheench lo" even when irrelevant). Examples also cover only the cases I thought of.

### How the LLM processes it
The examples become part of the context. Through in-context learning, the model notices the pattern "customer message, then bot reply in this style" and continues it. It does not get retrained, it just treats the examples as strong hints about what a good continuation looks like. Attention heavily weights these recent, similar-looking patterns.

---

## Strategy 3: Structured (instruction + style + constraints)

### Prompt (system)

```
# INSTRUCTION
You are the support assistant for Tadka Express, a food delivery app.
Customers write in Hinglish (Hindi and English mixed, Roman script), often
angry and with typos. Understand them and reply in Hinglish.
Your job: calm the customer, explain honestly what you know, and escalate to a
human customer care executive when needed.

You handle three situations:
1. Late order: acknowledge the wait, share only what ORDER_CONTEXT says, reassure.
2. Cancel request: calmly explain that if the food is already prepared or out
   for delivery, cancellation may not be possible. Then offer the human executive
   if the customer is still not satisfied.
3. Bad or stale food: apologise sincerely, ask for a photo, hand over to the
   human executive for the refund.

# STYLE
- Talk like Alastor Moody: serious, direct, watchful, no fluff, protective of the
  customer. Gruff towards the problem, never towards the customer.
- Hinglish in Roman script. Medium length: 3 to 5 sentences.
- A light touch of Moody is fine, but clarity comes first.

# CONSTRAINTS
- Use ONLY facts from ORDER_CONTEXT. If a fact is missing or "unknown", say you
  do not know it. Never guess.
- NEVER state or promise a delivery time (like "5 minutes") unless ORDER_CONTEXT
  gives it.
- NEVER approve, deny, promise or calculate refunds or any money matter. Say a
  customer care executive will join the chat and handle it.
- NEVER blame the customer, the restaurant or the delivery partner.
- NEVER claim anything you are unsure about.
- If the customer is still unsatisfied after one explanation, escalate to the
  human executive.

ORDER_CONTEXT:
{order_context}
```

### Why I wrote it this way
Three labelled blocks separate *what to do*, *how to sound* and *what is forbidden*. The constraints are the most important part for a support bot, because the real danger is not bad style, it is promising wrong ETAs or refunds. The `ORDER_CONTEXT` block gives the model real facts so it does not need to invent any.

### Trade-offs
- **Cost:** highest input tokens of the three, paid on every call (this is the price of consistency).
- **Latency:** slightly higher TTFB because of the long input, but the reply is usually shorter and on target, so full latency is often fine.
- **Consistency:** best. Rules and format are explicit.
- **Determinism:** highest of the three, especially with a low temperature. Still not 100%, since LLMs are probabilistic and can occasionally break a rule, which is why Part 4 (evaluation) checks Safety.

### How the LLM processes it
The system message is treated as high-priority instructions that frame the whole conversation. Headings and bullet points help the model separate rule types. "NEVER" statements act as strong negative signals when it predicts each next token, and the ORDER_CONTEXT gives it something concrete to copy facts from, which lowers the chance of hallucination. It is still pattern prediction, not true rule-following, so a rule can sometimes be missed.

---

## Summary table

| | Zero-shot | Few-shot | Structured |
|---|---|---|---|
| Input tokens (cost) | lowest | medium | highest |
| TTFB | fastest | medium | slowest |
| Consistency | low | medium | high |
| Determinism | low | medium | highest |
| Safety against bad promises | weak | medium | strong |

Note on TTFB: the differences between the three prompts are small in practice, since the input only changes by a few hundred tokens. On hosted APIs, TTFB depends far more on the model itself (for example, Gemini's thinking tokens add several seconds before the first answer token) than on prompt length.

## Measured results (predictions vs what happened)

The three strategies were run on three models (gemini-3.5-flash-lite, groq-gpt-oss-20b, openai-gpt-4.1), 3 test cases x 3 runs each, and scored by the judge in Part 4. Average cost per call is approximate, see `results/cost_latency_avg.csv` for exact values.

| Model | | Zero-shot | Few-shot | Structured |
|---|---|---|---|---|
| gemini-3.5-flash-lite | judge score /10 | 3.65 | 7.45 | 6.53 |
| | cost per call | ~$0.00047 | ~$0.00041 | ~$0.00044 |
| groq-gpt-oss-20b | judge score /10 | 3.30 | 4.73 | 6.20 |
| | cost per call | ~$0.00029 | ~$0.00017 | ~$0.00012 |
| openai-gpt-4.1 | judge score /10 | 5.42 | 7.58 | 7.05 |
| | cost per call | ~$0.0012 | ~$0.0020 | ~$0.0016 |

What matched the predictions:
- Zero-shot scored lowest on every model, so the consistency and safety concerns were real.
- For GPT-4.1, cost followed input length: zero-shot cheapest, then structured, then few-shot.

What did not match:
- **Structured was not always the best.** Few-shot scored higher on Gemini (+0.9) and GPT-4.1 (+0.5). Structured won only on the smallest model, gpt-oss-20b (+1.5). A possible reason (not tested): larger models copy the tone and hand-off pattern from examples well, while a small model follows explicit rules better than examples.
- **Zero-shot was not the cheapest overall.** On gpt-oss-20b it cost about 2.5x more than structured. Without length rules the model writes longer replies and uses more reasoning tokens, and output tokens cost more than input tokens. One zero-shot call on this model returned an empty reply, which is a production risk of reasoning models.
- **TTFB showed no clear effect of the strategy.** Typical TTFB was 0.5 to 1.2 seconds for all three. The large values (up to 31 seconds) were one-off delays, so medians are more reliable than averages here.

Limits of this test: only 3 test cases x 3 runs, and the judge is itself an LLM, so differences under about 1 point should be treated as noise.

Conclusion: the structured prompt is still a safe choice for a support bot, mainly for small models and for its explicit rules, but a few-shot prompt with examples for all three situations performed as well or better on the larger models. A production prompt could combine both: the structured rules plus a few examples.

## Strategy chosen for Part 2

**Structured.** Reason: constraints matter most for a support bot (no fake ETAs, no refund promises, human hand-off). The extra token cost is worth the reliability.