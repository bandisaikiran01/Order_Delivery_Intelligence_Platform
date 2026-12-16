"""Writes requirements.txt with exact pinned versions read from the CURRENT environment (the one that produced the results).

    python scripts/make_requirements.py
Only packages this project imports are listed. Torch is pinned without its local suffix (2.x.y+cpu -> 2.x.y) and the CPU wheel index
is added at the top so the Docker image does not pull multi-gigabyte CUDA libraries. Re-run it after installing anything new.
"""
import sys
from importlib import metadata

PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "imbalanced-learn", "xgboost", "shap", "joblib", "torch", "transformers",
            "sentence-transformers", "chromadb", "fastapi", "uvicorn", "pydantic", "starlette", "httpx"]
OPTIONAL = {"accelerate", "httpx2"}

lines, missing = [], []
for name in PACKAGES:
    try:
        v = metadata.version(name).split("+")[0]
        lines.append(f"{name}=={v}")
    except metadata.PackageNotFoundError:
        missing.append(name)
if missing:
    sys.exit(f"Not installed in this environment: {', '.join(missing)}. Install them first, then re-run.")
for name in sorted(OPTIONAL):
    try:
        lines.append(f"{name}=={metadata.version(name).split('+')[0]}")
    except metadata.PackageNotFoundError:
        pass
header = (f"# Pinned from the environment that produced the results (Python {sys.version.split()[0]}).\n"
          "--extra-index-url https://download.pytorch.org/whl/cpu\n")
open("requirements.txt", "w", encoding="utf-8", newline="\n").write(header + "\n".join(lines) + "\n")
print(open("requirements.txt").read())