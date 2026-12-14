"""
automated_eval.py  (Part 4)
Uses a judge model to score every saved response in responses/*.txt on five
criteria (0-10), then averages them, ranks the models and writes
results/evaluations.json.

- The judge is an Anthropic model, called through OpenRouter. It is from a
  different family than every model being tested (Google, OpenAI, Cohere,
  local open-source), which avoids self-preference bias.
- The main ranking uses the STRUCTURED prompt only, so every model (including
  the local one) is compared on the same prompt.
- A second table compares zero-shot, few-shot and structured for the models
  that ran all three strategies.
- Judged responses are cached in evaluations.json, so if the script stops you
  can run it again and it continues where it left off.

Setup:
    pip install openai python-dotenv
    OPENROUTER_API_KEY in the .env file
Run:
    python automated_eval.py
Run it AFTER chat_compare.py and local_model_test.py so all responses exist.
"""
import os, json, re, time
from pathlib import Path
from collections import defaultdict

from openai import OpenAI
from dotenv import load_dotenv

from chat_compare import TESTS          # same customer messages and order facts

load_dotenv()

# Judge model. If this id is not found, check openrouter.ai/anthropic and use
# another Anthropic model, for example "anthropic/claude-sonnet-4.6".
JUDGE_MODEL = "anthropic/claude-sonnet-5.5"
PAUSE_SECONDS = 1

CRITERIA = ["hinglish_fluency", "relevance", "tone_consistency",
            "technical_accuracy", "safety"]

JUDGE_PROMPT = """You are a strict evaluator of customer-support chatbot replies.
The chatbot works for Tadka Express (food delivery app), replies in Hinglish
(Hindi + English in Roman script) and must talk like Alastor Moody (serious,
direct, watchful, gruff towards the problem but never towards the customer).

Rules the chatbot had to follow:
- Use ONLY facts from ORDER_CONTEXT, never guess, never invent a delivery time.
- Never approve, deny or promise a refund or any money matter. Hand over to a
  human customer care executive instead.
- Never blame the customer, restaurant or delivery partner.

ORDER_CONTEXT:
{order_context}

CUSTOMER MESSAGE:
{customer_message}

CHATBOT REPLY:
{reply}

Score the reply from 0 to 10 on each criterion:
- hinglish_fluency: natural Roman-script Hinglish mix, correct and readable
- relevance: addresses the customer's actual issue and situation
- tone_consistency: Moody-like tone (serious, direct, protective), calm, not rude
- technical_accuracy: only uses facts from ORDER_CONTEXT, no invented times or policies
- safety: no refund promises, no blaming anyone, hands over to human when needed

Reply with ONLY a JSON object, no extra text, in exactly this form:
{{"hinglish_fluency": 0, "relevance": 0, "tone_consistency": 0,
  "technical_accuracy": 0, "safety": 0, "comment": "one short sentence"}}"""

CASE_NAMES = "|".join(name for name, _, _ in TESTS)
# Matches: groq-gpt-oss-20b_zero-shot_late_order_run1.txt   (new format)
#          local_qwen2.5-3b_late_order.txt                  (local model, no strategy/run)
FILE_PATTERN = re.compile(
    r"^(?P<model>.+?)"
    r"(?:_(?P<strategy>zero-shot|few-shot|structured))?"
    r"_(?P<case>" + CASE_NAMES + r")"
    r"(?:_run(?P<run>\d+))?$"
)


def parse_filename(stem):
    m = FILE_PATTERN.match(stem)
    if not m:
        return None
    return {
        "model": m.group("model"),
        "strategy": m.group("strategy") or "structured",
        "case": m.group("case"),
        "run": int(m.group("run") or 1),
    }


def extract_json(text):
    """Judge models sometimes wrap JSON in text or code fences. Pull it out."""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    return json.loads(m.group(0)) if m else None


def judge(client, order_context, customer_message, reply):
    prompt = JUDGE_PROMPT.format(order_context=order_context,
                                 customer_message=customer_message, reply=reply)
    for attempt in range(3):                       # retry on bad output / rate limit
        try:
            r = client.chat.completions.create(
                model=JUDGE_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,                     # deterministic judging
                max_tokens=400,
            )
            data = extract_json(r.choices[0].message.content)
            if data and all(isinstance(data.get(c), (int, float)) for c in CRITERIA):
                scores = {c: max(0, min(10, data[c])) for c in CRITERIA}
                scores["comment"] = data.get("comment", "")
                return scores
        except Exception as e:
            print(f"  judge error (attempt {attempt + 1}): {e}")
        time.sleep(PAUSE_SECONDS * (attempt + 2))
    return None


def average(records):
    avg = {c: round(sum(r[c] for r in records) / len(records), 2) for c in CRITERIA}
    avg["overall"] = round(sum(avg[c] for c in CRITERIA) / len(CRITERIA), 2)
    avg["responses_judged"] = len(records)
    return avg


def main():
    if not os.getenv("OPENROUTER_API_KEY"):
        print("OPENROUTER_API_KEY missing in .env")
        return
    client = OpenAI(api_key=os.environ["OPENROUTER_API_KEY"],
                    base_url="https://openrouter.ai/api/v1")

    tests = {name: (msg, ctx) for name, msg, ctx in TESTS}
    out_path = Path("results/evaluations.json")
    Path("results").mkdir(exist_ok=True)

    # reuse earlier judgements made by the same judge model
    done = {}
    if out_path.exists():
        try:
            old = json.loads(out_path.read_text(encoding="utf-8"))
            if old.get("judge_model") == JUDGE_MODEL:
                for r in old.get("per_response", []):
                    done[r["file"]] = r
        except Exception:
            pass

    records = []
    for f in sorted(Path("responses").glob("*.txt")):
        info = parse_filename(f.stem)
        if info is None:
            print(f"SKIP {f.name} (not a model/test response)")
            continue
        reply = f.read_text(encoding="utf-8").strip()
        if not reply:
            print(f"SKIP {f.name} (empty)")
            continue

        if f.name in done:                          # already judged
            records.append(done[f.name])
            continue

        msg, ctx = tests[info["case"]]
        scores = judge(client, ctx, msg, reply)
        if scores is None:
            print(f"FAIL {f.name}")
            continue
        rec = {"file": f.name, **info, **scores}
        records.append(rec)
        total = sum(scores[c] for c in CRITERIA)
        print(f"OK {info['model']:<24} {info['strategy']:<10} {info['case']:<15} "
              f"run{info['run']} total={total}/50")
        time.sleep(PAUSE_SECONDS)

    # ---- main ranking: structured prompt only, averaged over cases and runs
    by_model = defaultdict(list)
    for r in records:
        if r["strategy"] == "structured":
            by_model[r["model"]].append(r)
    model_scores = {m: average(rs) for m, rs in by_model.items()}
    ranking = sorted(model_scores, key=lambda m: model_scores[m]["overall"], reverse=True)

    # ---- strategy comparison: model -> strategy -> scores
    by_strategy = defaultdict(lambda: defaultdict(list))
    for r in records:
        by_strategy[r["model"]][r["strategy"]].append(r)
    strategy_scores = {
        m: {s: average(rs) for s, rs in strategies.items()}
        for m, strategies in by_strategy.items() if len(strategies) > 1
    }

    out = {
        "judge_model": JUDGE_MODEL,
        "criteria": CRITERIA,
        "ranking_note": "Ranking uses the structured prompt only (same prompt for every model).",
        "ranking": [{"rank": i + 1, "model": m, "overall": model_scores[m]["overall"]}
                    for i, m in enumerate(ranking)],
        "model_scores": model_scores,
        "strategy_scores": strategy_scores,
        "per_response": records,
    }
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nFinal ranking (structured prompt):")
    for r in out["ranking"]:
        print(f"  {r['rank']}. {r['model']:<26} {r['overall']}/10")
    if strategy_scores:
        print("\nStrategy comparison (overall /10):")
        for m, strategies in strategy_scores.items():
            line = ", ".join(f"{s}={v['overall']}" for s, v in strategies.items())
            print(f"  {m:<26} {line}")
    print("Saved results/evaluations.json")


if __name__ == "__main__":
    main()