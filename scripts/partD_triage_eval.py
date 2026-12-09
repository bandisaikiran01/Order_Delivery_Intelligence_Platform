"""Part D, task 1: evaluate the zero-shot and few-shot triage prompts on the same 100 tickets.

    PYTHONPATH=. python scripts/partD_triage_eval.py
(PowerShell: $env:PYTHONPATH="."; python scripts/partD_triage_eval.py)

Set ASSISTANT_LLM=stub to force the deterministic stub; otherwise Qwen 2.5 0.5B is used when it can be loaded.
"""
import re
import time

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from app import triage
from app.llm import LABELS, get_llm
from src.report_util import upsert_section

REPORT = "reports/partD_support_assistant.md"
tickets = pd.read_csv("data/tickets.csv")
sample = tickets.sample(100, random_state=42)                     # exactly these 100 tickets, for both prompts
assert len(sample) == 100
eval_texts = set(sample["text"])
print(f"evaluation tickets: {len(sample)}; distinct texts among them: {len(eval_texts)}")

zero = triage.load_prompt("triage_zero_shot.txt")
few = triage.load_prompt("triage_few_shot.txt")

# ---- prompt structure checks: role, task, labels, constraints, output format; six examples in the few-shot prompt
for name, p in (("zero-shot", zero), ("few-shot", few)):
    for part in ("ROLE:", "TASK:", "ALLOWED LABELS:", "CONSTRAINTS:", "OUTPUT FORMAT:", "{ticket}"):
        assert part in p, f"{name} prompt lacks {part}"
    assert all(lab in p for lab in LABELS)
examples = re.findall(r'Ticket: (.+)\nAnswer: \{"category": "(\w+)"\}', few)
assert len(examples) == 6 and sorted(l for _, l in examples) == sorted(LABELS), "need one worked example per category"
assert not re.findall(r'Ticket: (.+)\nAnswer: \{"category"', zero), "zero-shot prompt must contain no examples"

# ---- the few-shot example TEXTS must not occur in the evaluation sample (compare strings, not ticket_ids)
overlap = [t for t, _ in examples if t in eval_texts]
assert not overlap, f"few-shot examples occur in the evaluation sample: {overlap}"
by_text = tickets.drop_duplicates("text").set_index("text")["category"]
assert all(by_text[t] == lab for t, lab in examples), "an example's label disagrees with the ticket data"
unused = tickets[~tickets["text"].isin(eval_texts)].groupby("category")["text"].nunique()
assert (unused >= 11).all(), unused
print("text-disjointness asserted; unused distinct texts per category:", unused.to_dict())

llm = get_llm()
print("backend:", llm.name)


def evaluate(prompt_name, prompt):
    t0 = time.time()
    outs = []
    for k, text in enumerate(sample["text"], start=1):
        outs.append(triage.classify_ticket(text, prompt, llm))
        if k % 20 == 0:
            print(f"  {prompt_name}: {k}/100 done ({time.time() - t0:.0f}s)")
    pred = [o["category"] if o["valid"] else "invalid" for o in outs]
    y = sample["category"].tolist()
    acc = float(np.mean([a == b for a, b in zip(y, pred)]))
    inv = float(np.mean([not o["valid"] for o in outs]))
    p, r, _, support = precision_recall_fscore_support(y, pred, labels=LABELS, zero_division=0)
    cm = confusion_matrix(y, pred, labels=LABELS)               # 6 x 6; invalid outputs fall outside it
    return dict(acc=acc, invalid=inv, n_invalid=int(sum(not o["valid"] for o in outs)), p=p, r=r, support=support, cm=cm,
                seconds=time.time() - t0, examples_bad=[(t, a, o["raw"]) for t, a, o in zip(sample["text"], y, outs) if not o["valid"]][:3])

res = {"zero-shot": evaluate("zero-shot", zero), "few-shot": evaluate("few-shot", few)}
for k, v in res.items():
    print(f"{k}: accuracy={v['acc']:.2f}  invalid-output rate={v['invalid']:.2f} ({v['n_invalid']} of 100)  [{v['seconds']:.0f}s]")


def md(df):
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "| " + " | ".join("---" for _ in df.columns) + " |"]
    for _, r in df.astype(object).iterrows():
        lines.append("| " + " | ".join(f"{v:.2f}" if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(lines)


def per_class(v):
    return pd.DataFrame({"category": LABELS, "tickets": v["support"], "precision": v["p"], "recall": v["r"]})

def conf(v):
    df = pd.DataFrame(v["cm"], index=[f"true {l}" for l in LABELS], columns=[f"pred {l}" for l in LABELS])
    return md(df.reset_index().rename(columns={"index": ""}))

# ---- one paragraph on what the few-shot examples changed (draft from the numbers)
z, f = res["zero-shot"], res["few-shot"]
dr = pd.Series(f["r"] - z["r"], index=LABELS)
gain = dr.idxmax(); loss = dr.idxmin()
draft = (f"Accuracy moved from {z['acc']:.2f} (zero-shot) to {f['acc']:.2f} (few-shot) and the invalid-output rate from {z['invalid']:.2f} to {f['invalid']:.2f}. "
         f"The largest recall gain was for {gain} ({dr[gain]:+.2f}) and the largest change in the other direction for {loss} ({dr[loss]:+.2f}). "
         f"Caveat: the six example texts are different strings from the evaluation tickets (asserted), but they are shorter variants of complaints that also appear "
         f"in the sample, because the 600 tickets are built from only 30 base complaints, so part of any gain may be optimistic.")

upsert_section(REPORT, "task1", f"""## 1. Prompt-engineered ticket triage

**Backend:** `{llm.name}`{" (the deterministic stub, because the model could not be loaded or ASSISTANT_LLM=stub was set; the numbers below are the stub's)" if llm.is_stub else ", greedy decoding (`do_sample=False`), CPU"}.

**Prompts.** `prompts/triage_zero_shot.txt` and `prompts/triage_few_shot.txt` each contain a role, the task, the six allowed labels
({", ".join(LABELS)}), constraints (exactly one label) and the output format (JSON with one key, `category`); the few-shot prompt adds six worked examples,
one per category. The example texts are **absent from the evaluation sample by text** (asserted in `scripts/partD_triage_eval.py`, which compares the strings, not the ticket ids).
`classify_ticket(text, prompt)` in `app/triage.py` runs the model with greedy decoding, parses the JSON, validates the label against the six, and counts
any unparsable or invalid output as an error.

**Evaluation set:** exactly the 100 tickets from `tickets.sample(100, random_state=42)` ({len(eval_texts)} distinct texts), the same for both prompts.

| Prompt | Accuracy | Invalid-output rate | Invalid outputs | Run time (s) |
| --- | ---: | ---: | ---: | ---: |
| zero-shot | {z['acc']:.2f} | {z['invalid']:.2f} | {z['n_invalid']} | {z['seconds']:.0f} |
| few-shot | {f['acc']:.2f} | {f['invalid']:.2f} | {f['n_invalid']} | {f['seconds']:.0f} |

Invalid outputs count as wrong in accuracy and recall.

**Zero-shot: per-class precision and recall**

{md(per_class(z))}

**Few-shot: per-class precision and recall**

{md(per_class(f))}

**Zero-shot confusion matrix** (rows = true category, columns = predicted; invalid outputs are not in the 6 x 6 matrix)

{conf(z)}

**Few-shot confusion matrix**

{conf(f)}

**What the few-shot examples changed** (draft; rewrite it in your own words):

{draft}
""")
print("Wrote task 1 section to", REPORT)