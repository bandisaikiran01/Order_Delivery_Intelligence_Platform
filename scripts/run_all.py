"""Runs every step of the project in order from the repository root, stops at the first failure and prints the time each step took.

    python scripts/run_all.py                 # everything (the Qwen steps take about 30 minutes in total)
    python scripts/run_all.py --list          # show the steps
    python scripts/run_all.py --from D1       # start at a step
    python scripts/run_all.py --only E1 E4    # run chosen steps
    python scripts/run_all.py --skip-slow     # skip the Qwen triage and judge steps and the Docker check
    python scripts/run_all.py --skip-docker   # skip only the Docker check (needs the Docker engine)
PYTHONPATH is set for you. Add --stub to force the deterministic stub instead of Qwen (ASSISTANT_LLM=stub); the results then differ from the report.
"""
import argparse
import os
import subprocess
import sys
import time

PY = sys.executable
STEPS = [  # id, description, command, slow, docker
    ("A0", "Part A: regenerate the synthetic data (seed 2026)", [PY, "data/generate_data.py"], False, False),
    ("A1", "Part A: clean, audit, split", [PY, "scripts/partA_clean_and_audit.py"], False, False),
    ("A2", "Part A: EDA and tests", [PY, "scripts/partA_eda_and_tests.py"], False, False),
    ("B1", "Part B: ETA model", [PY, "scripts/partB_eta_model.py"], False, False),
    ("B2", "Part B: cancellation risk", [PY, "scripts/partB_cancel_risk.py"], False, False),
    ("B3", "Part B: neural challenger", [PY, "scripts/partB_neural_challenger.py"], False, False),
    ("C1", "Part C: segmentation, anomalies, recommender", [PY, "scripts/partC_customer_intelligence.py"], False, False),
    ("D1", "Part D: build the Chroma index", [PY, "scripts/partD_build_index.py"], False, False),
    ("D2", "Part D: retrieval comparison", [PY, "scripts/partD_retrieval_eval.py"], False, False),
    ("D3", "Part D: ticket triage (Qwen, slow)", [PY, "scripts/partD_triage_eval.py"], True, False),
    ("D4", "Part D: similarity threshold sweep", [PY, "scripts/partD_threshold_sweep.py"], False, False),
    ("D5", "Part D: guardrail evaluation", [PY, "scripts/partD_guardrails_eval.py"], False, False),
    ("D6", "Part D: judge and failure table (Qwen, slow; uses data/human_scores.json)", [PY, "scripts/partD_judge_eval.py"], True, False),
    ("E1", "Part E: API checks", [PY, "tests/api_checks.py"], False, False),
    ("E2", "Part E: release gates, passing and failing run", [PY, "mlops/gates_demo.py"], False, False),
    ("E3", "Part E: 200 simulated requests, metrics, log lines", [PY, "mlops/simulate_traffic.py"], False, False),
    ("E4", "Part E: drift detection", [PY, "mlops/drift.py"], False, False),
    ("E5", "Part E: fairness and oversight bands", [PY, "scripts/partE_fairness_oversight.py"], False, False),
    ("E6", "Part E: privacy table, model cards, decision records", [PY, "scripts/partE_docs.py"], False, False),
    ("E7", "Part E: Docker build, run and check (needs Docker)", [PY, "scripts/docker_check.py"], True, True),
    ("E8", "Part E: report overview, API, packaging, gates, monitoring", [PY, "scripts/partE_report_head.py"], False, False),
    ("Z1", "Repository checks", [PY, "scripts/check_repo.py"], False, False),
]

ap = argparse.ArgumentParser()
ap.add_argument("--list", action="store_true")
ap.add_argument("--from", dest="start")
ap.add_argument("--only", nargs="+")
ap.add_argument("--skip-slow", action="store_true")
ap.add_argument("--skip-docker", action="store_true")
ap.add_argument("--stub", action="store_true")
a = ap.parse_args()

if a.list:
    for sid, desc, cmd, slow, dock in STEPS:
        print(f"{sid}  {desc}  [{' '.join(cmd[1:])}]")
    sys.exit(0)

env = {**os.environ, "PYTHONPATH": os.pathsep.join(["."] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])), "PYTHONIOENCODING": "utf-8"}
if a.stub:
    env["ASSISTANT_LLM"] = "stub"
ids = [s[0] for s in STEPS]
chosen = [s for s in STEPS if (not a.only or s[0] in a.only) and (not a.start or ids.index(s[0]) >= ids.index(a.start))]
if a.skip_slow:
    chosen = [s for s in chosen if not s[3]]
if a.skip_docker:
    chosen = [s for s in chosen if not s[4]]
t_all = time.time()
done = []
for sid, desc, cmd, slow, dock in chosen:
    print(f"\n==== {sid}: {desc}", flush=True)
    t0 = time.time()
    rc = subprocess.run(cmd, env=env).returncode
    done.append((sid, rc, time.time() - t0))
    if rc != 0:
        print(f"\nFAILED at step {sid} (exit status {rc}). Fix it, then continue with:  python scripts/run_all.py --from {sid}")
        break
print("\nstep  status  seconds")
for sid, rc, dt in done:
    print(f"{sid:<5} {'ok' if rc == 0 else 'FAILED':<7} {dt:7.1f}")
print(f"total {time.time() - t_all:.0f} s")
sys.exit(0 if all(rc == 0 for _, rc, _ in done) else 1)