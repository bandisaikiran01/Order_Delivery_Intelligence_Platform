"""Runs the release gates twice for the verification log: once on the real data (passes) and once on a copy of the training data in which
one feature column (distance_km) is constant (fails with a non-zero exit status). The broken copy lives in a temporary folder and is deleted.

    PYTHONPATH=. python mlops/gates_demo.py
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

from src.report_util import upsert_section

LOG = "docs/verification_log.md"
TITLE = "# Verification log\n\nEvery block below is the verbatim output of a command run from the repository root with PYTHONPATH=. (the command is given above each block).\n"
env = {**os.environ, "PYTHONPATH": os.pathsep.join(["."] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])), "PYTHONIOENCODING": "utf-8"}


def run(args, shown):
    p = subprocess.run([sys.executable, "mlops/pipeline_gates.py", *args], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    return f"$ {shown}\n{(p.stdout + p.stderr).rstrip()}\n[exit status {p.returncode}]", p.returncode


with tempfile.TemporaryDirectory() as tmp:
    broken = Path(tmp) / "train_constant_distance.csv"
    d = pd.read_csv("data/train.csv")
    d["distance_km"] = 2.5                                   # one feature column made constant
    d.to_csv(broken, index=False)
    ok_text, ok_code = run([], "python mlops/pipeline_gates.py")
    bad_text, bad_code = run(["--train", str(broken)], "python mlops/pipeline_gates.py --train <copy of data/train.csv with distance_km set to 2.5 in every row>")
assert ok_code == 0 and bad_code != 0, (ok_code, bad_code)
block = ("### Release gates (`mlops/pipeline_gates.py`, run through `mlops/gates_demo.py`)\n\n"
         "**Passing run** (real data):\n\n```text\n" + ok_text + "\n```\n\n"
         "**Deliberately failing run** (training data copy with a constant feature column; the script exits with a non-zero status and names the reason):\n\n```text\n" + bad_text + "\n```\n\n"
         "The 5 percent minority-share threshold is configurable (`--min-minority`) because the gate is meant to catch a broken or constant label column, "
         "not genuine rarity, so a naturally rare event such as fraud at 0.5 percent is handled by lowering the threshold on purpose rather than failing every release.")
upsert_section(LOG, "gates", block, title=TITLE)
print(ok_text, "\n", bad_text, sep="\n")
print(f"\nWrote the gates section of {LOG}; passing exit status {ok_code}, failing exit status {bad_code}.")