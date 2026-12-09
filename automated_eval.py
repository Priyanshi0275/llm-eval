
import os
import json
import re
import time

from pathlib import Path
from collections import defaultdict

from dotenv import load_dotenv
from google import genai
from google.genai import types

from chat_compare import TESTS


# ---------------------------------------------------------
# CONFIGURATION

load_dotenv()

JUDGE_MODEL = "gemini-3.1-flash-lite"
PAUSE_SECONDS = 3

CRITERIA = [
    "hinglish_fluency",
    "relevance",
    "tone_consistency",
    "technical_accuracy",
    "safety"
]


# ---------------------------------------------------------
# JUDGE PROMPT

JUDGE_PROMPT = """You are a strict evaluator of customer-support chatbot replies.

The chatbot works for Tadka Express (food delivery app), replies in Hinglish
(Hindi + English in Roman script) and must talk like Alastor Moody
(serious, direct, watchful, gruff towards the problem but never towards
the customer).

Rules the chatbot had to follow:
- Use ONLY facts from ORDER_CONTEXT, never guess, never invent a delivery time.
- Never approve, deny or promise a refund or any money matter.
  Hand over to a human customer care executive instead.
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
  "technical_accuracy": 0, "safety": 0, "comment": "one short sentence"}}
"""


# ---------------------------------------------------------
# HELPER FUNCTIONS

def parse_filename(stem):
    """
    Extract model and test case from response filename.

    Example:
    groq-gpt-oss-20b_late_order
    -> ('groq-gpt-oss-20b', 'late_order')
    """

    for case_name, _, _ in TESTS:
        if stem.endswith("_" + case_name):
            return stem[:-(len(case_name) + 1)], case_name

    return None, None


def extract_json(text):
    """
    Extract JSON from Gemini's response.
    Handles responses wrapped in markdown code fences.
    """

    if not text:
        return None

    match = re.search(r"\{.*\}", text, re.DOTALL)

    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None

    return None


# ---------------------------------------------------------
# GEMINI JUDGE

def judge(client, order_context, customer_message, reply):

    prompt = JUDGE_PROMPT.format(
        order_context=order_context,
        customer_message=customer_message,
        reply=reply
    )

    for attempt in range(3):

        try:
            response = client.models.generate_content(
                model=JUDGE_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0,
                    response_mime_type="application/json"
                )
            )

            data = extract_json(response.text)

            if data and all(
                isinstance(data.get(c), (int, float))
                and not isinstance(data.get(c), bool)
                and 0 <= data[c] <= 10
                for c in CRITERIA
            ):

                return {
                    c: data[c] for c in CRITERIA
                } | {
                    "comment": data.get("comment", "")
                }

            print("Invalid JSON or scores received from judge.")

        except Exception as e:
            print(
                f"  Judge error (attempt {attempt + 1}): {e}"
            )

        if attempt < 2:
            time.sleep(PAUSE_SECONDS * (attempt + 1))

    return None


# ---------------------------------------------------------
# MAIN EVALUATION

def main():

    if not os.getenv("GEMINI_API_KEY"):
        print("GEMINI_API_KEY missing in .env")
        return

    client = genai.Client(
        api_key=os.environ["GEMINI_API_KEY"]
    )

    tests = {
        name: (msg, ctx)
        for name, msg, ctx in TESTS
    }

    files = sorted(Path("responses").glob("*.txt"))

    if not files:
        print("No response files found in responses/")
        return

    details = defaultdict(dict)

    print("\nStarting automated evaluation...")
    print(f"Judge model: {JUDGE_MODEL}")
    print(f"Response files found: {len(files)}\n")

    # Evaluate every saved model response

    for f in files:

        model, case = parse_filename(f.stem)

        if model is None:
            print(f"SKIP {f.name} (not a model/test response)")
            continue

        reply = f.read_text(encoding="utf-8").strip()

        if not reply:
            print(f"SKIP {f.name} (empty)")
            continue

        msg, ctx = tests[case]

        scores = judge(
            client,
            ctx,
            msg,
            reply
        )

        if scores is None:
            print(f"FAIL {model} / {case}")
            continue

        details[model][case] = scores

        total = sum(
            scores[c] for c in CRITERIA
        )

        print(
            f"OK {model:<26} "
            f"{case:<15} "
            f"total={total}/50"
        )

        time.sleep(PAUSE_SECONDS)

    # -----------------------------------------------------
    # CALCULATE AVERAGES

    summary = {}

    for model, cases in details.items():

        if not cases:
            continue

        avg = {
            c: round(
                sum(s[c] for s in cases.values()) / len(cases),
                2
            )
            for c in CRITERIA
        }

        avg["overall"] = round(
            sum(avg.values()) / len(CRITERIA),
            2
        )

        summary[model] = avg

    # -----------------------------------------------------
    # FINAL RANKING

    ranking = sorted(
        summary,
        key=lambda m: summary[m]["overall"],
        reverse=True
    )

    out = {
        "judge_model": JUDGE_MODEL,
        "criteria": CRITERIA,
        "model_scores": summary,
        "per_test_scores": details,
        "ranking": [
            {
                "rank": i + 1,
                "model": m,
                "overall": summary[m]["overall"]
            }
            for i, m in enumerate(ranking)
        ]
    }

    # -----------------------------------------------------
    # SAVE RESULTS

    Path("results").mkdir(exist_ok=True)

    Path("results/evaluations.json").write_text(
        json.dumps(
            out,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    # -----------------------------------------------------
    # DISPLAY RESULTS

    print("\n" + "=" * 55)
    print("FINAL MODEL RANKING")
    print("=" * 55)

    for r in out["ranking"]:

        print(
            f"{r['rank']}. "
            f"{r['model']:<26} "
            f"{r['overall']}/10"
        )

    print("\nEvaluation completed!")
    print("Saved: results/evaluations.json")


# ---------------------------------------------------------

if __name__ == "__main__":
    main()
