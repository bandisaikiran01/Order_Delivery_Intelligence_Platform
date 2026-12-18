"""Tiny helper so several scripts can each (re)write their own section of one Markdown report.
Each section lives between <!-- BEGIN key --> and <!-- END key --> markers; re-running a script
replaces only its own section, and sections are kept in the order given by ORDER."""
import re
from pathlib import Path

ORDER = ["task1", "task2", "task3", "task4", "task5", "task6",
         "overview", "api", "packaging", "gates", "monitoring", "drift", "fairness", "privacy", "oversight"]   # Part D keys, then Part E keys


def upsert_section(path, key, markdown, title="# Part D: Support assistant: triage, retrieval-augmented answers, guardrails and evaluation\n"):
    path = Path(path)
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    sections = {m.group(1): m.group(2) for m in re.finditer(r"<!-- BEGIN (\w+) -->\n(.*?)<!-- END \1 -->", text, flags=re.S)}
    sections[key] = markdown.strip() + "\n"
    keys = [k for k in ORDER if k in sections] + [k for k in sections if k not in ORDER]
    body = "\n".join(f"<!-- BEGIN {k} -->\n{sections[k]}<!-- END {k} -->\n" for k in keys)
    path.write_text(title + "\n" + body, encoding="utf-8")