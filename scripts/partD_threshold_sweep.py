"""Part D, task 4: grounded answers and the similarity-threshold guardrail.

Sweeps the threshold over 0.25 ... 0.50 on the 16 golden questions and the 8 out-of-scope questions, picks the best
combined correct-behaviour rate (ties: the lower threshold), saves it, and demonstrates answer().

    PYTHONPATH=. python scripts/partD_threshold_sweep.py
(PowerShell: $env:PYTHONPATH="."; python scripts/partD_threshold_sweep.py)
"""
import json

import numpy as np
import pandas as pd

from app import retrieval as R
from app.assistant import REFUSAL, THRESHOLD_PATH, SupportAssistant
from src.report_util import upsert_section

REPORT = "reports/partD_support_assistant.md"
THRESHOLDS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]

golden = R.load_golden()
oos = json.load(open("data/oos_questions.json", encoding="utf-8"))
assert len(oos) == 8 and sum(q["type"] == "near-domain" for q in oos) >= 3 and sum(q["type"] == "far-domain" for q in oos) >= 3
assert REFUSAL == "I don't have information about that. Please contact support."

bot = SupportAssistant(threshold=0.0)                       # retrieval only here; the guard is applied in the sweep below
g_sim = np.array([bot.top_similarity(g["question"]) for g in golden])
o_sim = np.array([bot.top_similarity(q["question"]) for q in oos])

rows = []
for t in THRESHOLDS:
    answered = float((g_sim >= t).mean())                  # share of in-scope questions that get an answer
    refused = float((o_sim < t).mean())                    # share of out-of-scope questions that are refused
    combined = ((g_sim >= t).sum() + (o_sim < t).sum()) / 24
    rows.append((t, answered, refused, float(combined)))
sweep = pd.DataFrame(rows, columns=["threshold", "golden answered", "out-of-scope refused", "combined correct rate"])
best = sweep.loc[sweep["combined correct rate"].idxmax()]          # idxmax returns the first (lowest threshold) on ties
chosen = float(best["threshold"])
print(sweep.round(4).to_string(index=False)); print("chosen threshold:", chosen)
THRESHOLD_PATH.parent.mkdir(exist_ok=True)
json.dump({"similarity_threshold": chosen, "rule": "highest combined correct-behaviour rate over 16 golden + 8 out-of-scope questions; ties -> lower threshold",
           "swept": THRESHOLDS}, open(THRESHOLD_PATH, "w"), indent=2)

# ---- demonstration of answer() with the chosen threshold
bot.threshold = chosen
demo_qs = [golden[0]["question"], golden[14]["question"], oos[0]["question"], oos[5]["question"]]
demo = []
for q in demo_qs:
    r = bot.answer(q)
    demo.append((q, r["top_similarity"], "refused" if r["refused"] else "answered", ", ".join(r["sources"]) or "-", r["answer"]))
    print(f"[{demo[-1][2]}] sim={r['top_similarity']:.3f}  {q}\n    -> {r['answer']}")

def md(df, fmt="{:.4f}"):
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "| " + " | ".join("---" for _ in df.columns) + " |"]
    for _, r in df.astype(object).iterrows():
        lines.append("| " + " | ".join((fmt.format(v) if isinstance(v, (float, np.floating)) else str(v)).replace("|", "\\|") for v in r) + " |")
    return "\n".join(lines)

oos_df = pd.DataFrame({"out-of-scope question": [q["question"] for q in oos], "type": [q["type"] for q in oos], "top similarity": o_sim})
low_g = pd.DataFrame({"golden question": [g["question"] for g in golden], "top similarity": g_sim}).sort_values("top similarity").head(5)
demo_df = pd.DataFrame(demo, columns=["question", "top similarity", "outcome", "sources", "answer"])
upsert_section(REPORT, "task4", f"""## 4. Grounded answers and the similarity-threshold guardrail

**Answer function.** `prompts/rag_answer.txt` has a role (policy assistant), the instruction "Answer only using the context below. If the answer is not in the context,
say you do not know", the retrieved context and the question. `SupportAssistant.answer(question)` in `app/assistant.py` retrieves with the best retriever from task 3
(**{bot.retriever_name}**: hybrid retrieval re-ordered by a cross-encoder), puts the top {3} documents in the prompt and generates with `{bot.llm.name}`.

**Guardrail.** If the top dense cosine similarity (1 - distance from the cosine Chroma collection) is below the threshold, the function returns exactly
`{REFUSAL}` and does not generate.

**Out-of-scope questions** (`data/oos_questions.json`: 5 near-domain, which use food-delivery words but ask for something the corpus does not contain, and 3 far-domain),
with the top similarity each one reaches:

{md(oos_df)}

The five golden questions with the lowest top similarity (the ones a threshold set too high would wrongly refuse):

{md(low_g)}

**Threshold sweep** (combined correct-behaviour rate = (golden answered + out-of-scope refused) / 24):

{md(sweep)}

**Chosen threshold: {chosen:.2f}** (highest combined rate, {best['combined correct rate']:.4f}; ties go to the lower threshold). It is saved in `models/guardrail_threshold.json`.

**Why a threshold that is too low or too high is harmful** (draft; rewrite in your own words): too low, and out-of-scope questions get through, so the model is asked to
answer from irrelevant context and may invent a plausible-sounding policy, which is the hallucination the guard exists to prevent. Too high, and genuine customers asking a legitimate
question in unusual words are refused and sent to support, which wastes the assistant and costs trust. The sweep shows where the two kinds of error balance on these 24 questions;
with only 24 questions the optimum is not precise.

**Demonstration of `answer()`** at the chosen threshold:

{md(demo_df)}
""")
print("Wrote task 4 section to", REPORT)