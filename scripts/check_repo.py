"""Checks the repository against the brief's version-control and packaging rules. Run it from the repository root:

    python scripts/check_repo.py
Exit status 1 if any check fails. A line marked INFO is not a failure. With --strict an unclean working tree also fails.
"""
import re
import subprocess
import sys
from pathlib import Path

START, END = "2026-12-01", "2026-12-20"
MAX_MODEL_MB = 25
rows = []


def check(ok, name, detail=""):
    rows.append(("PASS" if ok else "FAIL", name, detail))


def info(name, detail=""):
    rows.append(("INFO", name, detail))


def git(*args):
    p = subprocess.run(["git", *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    return p.stdout if p.returncode == 0 else None


log = git("log", f"--since={START} 00:00", f"--until={END} 23:59:59", "--format=%ad|%s", "--date=short")
if log is None:
    check(False, "git history readable", "this is not a git repository or git is not installed")
else:
    commits = [l.split("|", 1) for l in log.strip().splitlines() if "|" in l]
    days = {d for d, _ in commits}
    ok_commits = [(d, m) for d, m in commits if len(m.split()) >= 5]
    ok_days = {d for d, _ in ok_commits}
    check(len(ok_commits) >= 12, "at least 12 commits (messages of at least 5 words) between 1 and 20 December 2026", f"{len(ok_commits)} qualifying of {len(commits)} commits")
    check(len(ok_days) >= 8, "qualifying commits fall on at least 8 different days", f"{len(ok_days)} days: {', '.join(sorted(ok_days))}")
    short = [(d, m) for d, m in commits if len(m.split()) < 5]
    if short:
        info("commits with fewer than 5 words (not counted above)", "; ".join(f"{d} '{m}'" for d, m in short))
    n_gen = (git("log", "--format=%h", "--", "data/generate_data.py") or "").split()
    check(len(n_gen) == 1, "data/generate_data.py was committed once and never changed", f"{len(n_gen)} commit(s) touch it")
    tracked = (git("ls-files") or "").splitlines()
    check(not [f for f in tracked if f.endswith(".ipynb")], "no notebooks tracked")
    big = [(f, Path(f).stat().st_size / 1e6) for f in tracked if Path(f).exists() and Path(f).stat().st_size > MAX_MODEL_MB * 1e6]
    check(not big, f"no tracked file over {MAX_MODEL_MB} MB", ", ".join(f"{f} {s:.1f} MB" for f, s in big))
    models = [(f, Path(f).stat().st_size / 1e6) for f in tracked if f.startswith("models/") and Path(f).exists()]
    check(models and max(s for _, s in models) < MAX_MODEL_MB, f"model files under {MAX_MODEL_MB} MB", ", ".join(f"{Path(f).name} {s:.2f} MB" for f, s in models))
    check(not [f for f in tracked if f.startswith("chroma_store/") or f.startswith("logs/") or "/.venv/" in f or f.startswith(".venv/")], "chroma_store, logs and .venv are not tracked")
    status = git("status", "--porcelain")
    clean = status is not None and status.strip() == ""
    if "--strict" in sys.argv:
        check(clean, "working tree is clean (everything committed)", (status or "").strip().replace("\n", "; ")[:200])
    else:
        info("working tree is clean" if clean else "uncommitted changes (a re-run legitimately regenerates outputs; use --strict before the final push)", (status or "").strip().replace("\n", "; ")[:200])

for f in ["README.md", "requirements.txt", "requirements-api.txt", "Dockerfile", ".dockerignore", ".gitignore", "docs/verification_log.md",
          "reports/partA_data_audit.md", "reports/partD_support_assistant.md", "reports/partE_serving_and_responsible_ai.md",
          "docs/model_card_eta.md", "docs/model_card_cancel_risk.md", "docs/decisions.md", "models/eta_pipeline.joblib", "models/cancel_pipeline.joblib",
          "models/cancel_threshold.json", "models/guardrail_threshold.json", "data/human_scores.json"]:
    check(Path(f).exists(), f"file exists: {f}")

vl = Path("docs/verification_log.md").read_text(encoding="utf-8") if Path("docs/verification_log.md").exists() else ""
for key in ["api", "docker", "gates", "monitoring"]:
    check(f"<!-- BEGIN {key} -->" in vl, f"verification log has the '{key}' block")
dk = vl.split("<!-- BEGIN docker -->")[-1].split("<!-- END docker -->")[0] if "<!-- BEGIN docker -->" in vl else ""
check(bool(dk) and "No module named" not in dk and re.search(r'"status"\s*:\s*"ok"', dk) is not None and "POST /predict/eta" in dk and "POST /predict/cancel-risk" in dk and "200 OK" in dk,
      "docker block shows a healthy container (/health ok, both predictions answered, no missing-module crash)")
check("[exit status 1]" in vl and "[exit status 0]" in vl, "gates block shows one passing and one failing run")
check("ALL API CHECKS PASSED" in vl, "api block ends with ALL API CHECKS PASSED")
req = Path("requirements.txt").read_text(encoding="utf-8") if Path("requirements.txt").exists() else ""
unpinned = [l for l in req.splitlines() if l.strip() and not l.startswith(("#", "--")) and "==" not in l]
check(req and not unpinned, "requirements.txt: every package is pinned with ==", ", ".join(unpinned))
rd = Path("README.md").read_text(encoding="utf-8") if Path("README.md").exists() else ""
check(not re.search(r"TODO|FIXME|\[YOUR|<your", rd), "README has no TODO markers")
reports = [Path(p).read_text(encoding="utf-8") for p in Path("reports").glob("*.md")] if Path("reports").exists() else []
drafts = sum(r.count("draft; rewrite") + r.count("(draft)") for r in reports)
info("report passages still labelled as drafts", f"{drafts} (read each, rewrite in your own words, then delete the label)")

w = max(len(n) for _, n, _ in rows)
for s, n, d in rows:
    print(f"{s:<5} {n:<{w}}  {d}")
fails = [r for r in rows if r[0] == "FAIL"]
print(f"\n{len(rows) - len(fails)} of {len(rows)} lines OK or informational; {len(fails)} FAILED")
sys.exit(1 if fails else 0)