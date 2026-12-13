"""Part D, task 6: evaluation of the assistant.

1. Runs the assistant on the 16 golden questions (retrieval -> threshold guard -> generation -> output guard).
2. Scores every answer with the judge (prompts/judge_rubric.txt; local model, overlap scorer as fallback) on five dimensions.
3. Builds the component-wise failure table (retrieval hit@3, threshold outcome, judge accuracy) so each poor answer is traced to a stage.
4. Prints 8 answers for YOU to grade on accuracy (1 to 5) BEFORE seeing any judge score. Put your scores in data/human_scores.json,
   then run the script again: it reports the mean absolute difference and the share within one point.

    PYTHONPATH=. python scripts/partD_judge_eval.py
(PowerShell: $env:PYTHONPATH="."; python scripts/partD_judge_eval.py)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from app import retrieval as R
from app.assistant import CONTEXT_DOCS, REFUSAL, SupportAssistant
from app.judge import DIMS, judge, overlap_scores
from guardrails import output_guard
from src.report_util import upsert_section

REPORT = "reports/partD_support_assistant.md"
HUMAN_PATH = Path("data/human_scores.json")
SEED = 42

golden = R.load_golden()
assert len(golden) == 16
bot = SupportAssistant()
llm = bot.llm
print(f"assistant model: {llm.name}; judge: {'local model' if not llm.is_stub else 'deterministic overlap scorer'}; threshold {bot.threshold}")
ref_text = {d["doc_id"]: d["text"] for d in R.load_corpus()}

records = []
for n, g in enumerate(golden):
    q, exp = g["question"], g["expected_doc_id"]
    res = bot.answer(q)
    answer, _ = output_guard.sanitize(res["answer"])                      # the answer as the customer would see it
    top3 = [i for i, _ in getattr(bot.retr, "reranked" if bot.retriever_name == "reranked" else bot.retriever_name)(q, CONTEXT_DOCS)]
    context = "\n".join(bot.retr.text[i] for i in top3)
    verdict = judge(q, context, ref_text[exp], answer, llm)
    over = overlap_scores(q, context, ref_text[exp], answer)
    rec = dict(n=n + 1, question=q, expected=exp, answer=answer, hit3=exp in top3, sim=res["top_similarity"],
               passed=not res["refused"], source=verdict["source"], scores={d: s for d, (s, _) in verdict["scores"].items()},
               reasons={d: r for d, (_, r) in verdict["scores"].items()}, overlap={d: s for d, (s, _) in over.items()})
    records.append(rec)
    print(f"Q{n+1:02d} hit@3={'yes' if rec['hit3'] else 'no '} guard={'pass' if rec['passed'] else 'REFUSED'} acc={rec['scores']['accuracy']} [{rec['source']}]")

# ---------- 1. mean score per dimension
means = pd.DataFrame({"judge (primary)": {d: np.mean([r["scores"][d] for r in records]) for d in DIMS},
                      "overlap scorer": {d: np.mean([r["overlap"][d] for r in records]) for d in DIMS}}).round(2)
n_fallback = sum(r["source"] != "model" for r in records) if not llm.is_stub else 0
print("\nMean score per dimension (1 to 5):\n", means.to_string())

# ---------- 2. component-wise failure table
def stage(r):
    if not r["hit3"]:
        return "retrieval (expected document not in top 3)"
    if not r["passed"]:
        return "threshold guardrail (refused an in-scope question)"
    if r["scores"]["accuracy"] <= 2:
        return "generation (right context, wrong answer)"
    return "-"
table = pd.DataFrame({"#": [r["n"] for r in records], "question": [r["question"] for r in records], "expected": [r["expected"] for r in records],
                      "retrieval hit@3": ["yes" if r["hit3"] else "no" for r in records], "top similarity": [round(r["sim"], 3) for r in records],
                      "threshold guardrail": ["passed" if r["passed"] else "refused" for r in records],
                      "judge accuracy": [r["scores"]["accuracy"] for r in records], "failing stage": [stage(r) for r in records]})
print("\n", table.drop(columns="question").to_string(index=False))
stage_counts = table["failing stage"].value_counts().to_dict()

# ---------- 3. human grading of 8 answers (chosen with seed 42; judge scores are not shown here)
pick = sorted(np.random.default_rng(SEED).choice(16, 8, replace=False) + 1)
if not HUMAN_PATH.exists():
    HUMAN_PATH.write_text(json.dumps({str(i): None for i in pick}, indent=2))
human = json.loads(HUMAN_PATH.read_text())
assert sorted(map(int, human)) == pick, f"{HUMAN_PATH} must contain exactly the questions {pick}"
done = all(isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= 5 for v in human.values())
print("\n==== GRADE THESE 8 ANSWERS (accuracy, 1 to 5) in", HUMAN_PATH, "====")
for i in pick:
    r = records[i - 1]
    print(f"\n[{i}] Q: {r['question']}\n    Policy ({r['expected']}): {ref_text[r['expected']]}\n    Answer: {r['answer']}")
print("\nRubric: 5 = fully correct and complete; 4 = correct, small omission; 3 = partly correct; 2 = mostly wrong; 1 = wrong, or refuses though the policy answers it.")

if done:
    j = np.array([records[i - 1]["scores"]["accuracy"] for i in pick]); h = np.array([human[str(i)] for i in pick])
    mad, within = float(np.abs(j - h).mean()), float((np.abs(j - h) <= 1).mean())
    cmp_df = pd.DataFrame({"#": pick, "your accuracy": h, "judge accuracy": j, "difference": h - j})
    print(f"\nmean absolute difference {mad:.3f}; share within one point {within:.1%}\n", cmp_df.to_string(index=False))
    agree = f"Mean absolute difference between your scores and the judge's: **{mad:.2f}**; share within one point: **{within:.0%}** (8 answers).\n\n"
else:
    cmp_df, agree = None, ("**Pending: your 8 grades are not entered yet.** Fill in `data/human_scores.json` with integers 1 to 5 and run this script again.\n\n")
    print("\nYour grades are not entered yet; the report will say so.")

# ---------- 4. report
def md(df, fmt="{:.2f}"):
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "| " + " | ".join("---" for _ in df.columns) + " |"]
    for _, r in df.astype(object).iterrows():
        lines.append("| " + " | ".join((fmt.format(v) if isinstance(v, (float, np.floating)) else str(v)).replace("|", "\\|") for v in r) + " |")
    return "\n".join(lines)

mean_md = means.reset_index().rename(columns={"index": "dimension"})
fb = (f" For {n_fallback} of 16 answers the model's output was not valid JSON with five scores, so the overlap scorer's scores were used for those answers (the `source` is recorded per answer in the run log)."
      if n_fallback else "")
upsert_section(REPORT, "task6", f"""## 6. Evaluation of the assistant

**Judge.** `prompts/judge_rubric.txt` defines five dimensions (accuracy, groundedness, relevance, tone, safety), each scored 1 to 5, with a JSON output holding a score and a short reason per dimension.
The judge in the main run is `{llm.name}`{" (the overlap scorer in `app/judge.py`)" if llm.is_stub else ""}. A deterministic overlap-based scorer is always computed beside it:
accuracy is the share of reference-policy terms in the answer, groundedness the share of answer terms found in the context, relevance the question or reference overlap,
tone a rule check, and safety a check for personal data, links outside the allow-list and requests for sensitive details.{fb}
A small model judging answers produced by the same small model is a weak judge, so its scores are evidence, not ground truth; that is what the human comparison below measures.

**Mean score per dimension over the 16 golden questions:**

{md(mean_md)}

**Component-wise failure table** (one row per golden question; the failing stage is the earliest stage that broke):

{md(table)}

Failures by stage: {", ".join(f"{k}: {v}" for k, v in stage_counts.items())}.

**Human grading.** I graded 8 answers (questions {", ".join(map(str, pick))}, chosen with seed {SEED}) on accuracy before seeing any judge score.

{agree}{md(cmp_df, "{}") + chr(10) if cmp_df is not None else ""}
**Analysis** (draft; rewrite in your own words): trace each low-accuracy row in the table to its stage. A retrieval miss cannot be repaired by a better prompt, a guardrail
refusal is a threshold trade-off from task 4, and a generation failure with the right context points at the model or the prompt. Where the judge and you disagree by more than a point,
say which of the two was closer to the policy text and why a small model may have been fooled (for example by fluent text that repeats the question).
""")
print("\nWrote task 6 section to", REPORT)