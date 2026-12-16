"""Release gates (Part E, task 3): three checks that must all pass before a model may be released.

    PYTHONPATH=. python mlops/pipeline_gates.py [--train data/train.csv] [--test data/test.csv] [--min-minority 0.05]

Each gate returns (passed, reasons); every check is listed with PASS or FAIL. The script prints all three gates and exits with
status 1 if any gate failed (0 if all passed), so a CI job can stop the release on a non-zero status.

Why the minority-share threshold (default 5 percent) is configurable: the gate exists to catch a broken or constant label column,
not genuine rarity, so for a naturally rare event such as fraud at 0.5 percent the threshold is lowered on purpose instead of failing every release.
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_squared_error

import src.features as F

ROOT = Path(__file__).resolve().parents[1]
CANCEL_TARGET = "cancelled"
MIN_RMSE_REDUCTION = 0.30          # ETA test RMSE at least 30 percent below the train-mean baseline
MIN_PRAUC_LIFT = 2.0               # cancel-risk PR-AUC at least twice the positive rate
DEFAULT_MIN_MINORITY = 0.05


def _check(ok, label, detail, reasons):
    reasons.append(f"{'PASS' if ok else 'FAIL'}: {label} ({detail})")
    return bool(ok)


def load_models():
    eta = joblib.load(ROOT / "models" / "eta_pipeline.joblib")
    cancel = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")
    thr = float(json.loads((ROOT / "models" / "cancel_threshold.json").read_text())["threshold"])
    return eta, cancel, thr


def data_quality_gate(train, cancel_pipe, min_minority=DEFAULT_MIN_MINORITY):
    """Checks on the training data as the model would see it (features built by the saved pipeline's own first step)."""
    reasons, ok = [], True
    feats = cancel_pipe[0].transform(train)                                 # build_features, the same code path as serving
    prep = cancel_pipe[1]
    expected_cols = list(prep.get_feature_names_out())
    Xt = prep.transform(feats)                                              # imputation, scaling, one-hot (fitted earlier)
    n_missing = int(np.isnan(Xt).sum())
    ok &= _check(n_missing == 0, "no missing values after the pipeline's imputation", f"{n_missing} missing in {Xt.shape[0]} x {Xt.shape[1]} matrix", reasons)
    ok &= _check(list(feats.columns) == F.ALL_FEATURES and Xt.shape[1] == len(expected_cols),
                 "exact expected feature count", f"{feats.shape[1]} features built (expected {len(F.ALL_FEATURES)}), {Xt.shape[1]} model columns (expected {len(expected_cols)})", reasons)
    y = train[CANCEL_TARGET]
    binary = y.notna().all() and set(pd.unique(y)) <= {0, 1} and y.nunique() == 2
    ok &= _check(binary, "cancelled target is binary (only 0 and 1, both present)", f"values {sorted(pd.unique(y.dropna()).tolist())}, {int(y.isna().sum())} missing", reasons)
    constant = [c for c in feats.columns if feats[c].nunique(dropna=False) <= 1]
    ok &= _check(not constant, "no constant feature", "constant: " + ", ".join(constant) if constant else f"all {feats.shape[1]} features vary", reasons)
    share = float(min(y.mean(), 1 - y.mean())) if y.notna().all() else float("nan")
    ok &= _check(share >= min_minority, f"minority-class share at least {min_minority:.0%}", f"share {share:.2%}", reasons)
    return bool(ok), reasons


def model_gate(train, test, eta_pipe, cancel_pipe):
    reasons, ok = [], True
    y_te = test[F.TARGET]
    baseline = float(np.sqrt(mean_squared_error(y_te, np.full(len(y_te), train[F.TARGET].mean()))))
    pred = eta_pipe.predict(test)
    rmse = float(np.sqrt(mean_squared_error(y_te, pred)))
    red = 1 - rmse / baseline
    ok &= _check(red >= MIN_RMSE_REDUCTION, f"ETA test RMSE at least {MIN_RMSE_REDUCTION:.0%} below baseline", f"RMSE {rmse:.3f} vs baseline {baseline:.3f}, reduction {red:.1%}", reasons)
    proba = cancel_pipe.predict_proba(test)[:, 1]
    rate = float(test[CANCEL_TARGET].mean())
    pr = float(average_precision_score(test[CANCEL_TARGET], proba))
    ok &= _check(pr >= MIN_PRAUC_LIFT * rate, f"cancel-risk PR-AUC at least {MIN_PRAUC_LIFT:.0f} x the positive rate", f"PR-AUC {pr:.3f} vs {MIN_PRAUC_LIFT * rate:.3f} (positive rate {rate:.3f})", reasons)
    n_nan = int(np.isnan(proba).sum())
    ok &= _check(n_nan == 0, "predicted probabilities contain no NaN", f"{n_nan} NaN in {len(proba)}", reasons)
    return bool(ok), reasons


def output_gate(test, eta_pipe, cancel_pipe, threshold):
    reasons, ok = [], True
    proba = cancel_pipe.predict_proba(test)[:, 1]
    labels = (proba >= threshold).astype(int)
    bad = int((~np.isin(labels, [0, 1])).sum())
    ok &= _check(bad == 0 and not np.isnan(proba).any(), "cancel-risk labels are only 0 or 1", f"threshold {threshold}, labels {sorted(set(labels.tolist()))}, {int(labels.sum())} flagged of {len(labels)}", reasons)
    pred = eta_pipe.predict(test)
    n_bad = int((~(np.isfinite(pred) & (pred > 0))).sum())
    ok &= _check(n_bad == 0, "ETA predictions are all positive", f"min {np.nanmin(pred):.2f}, max {np.nanmax(pred):.2f}, {n_bad} invalid of {len(pred)}", reasons)
    return bool(ok), reasons


def run_gates(train, test, min_minority=DEFAULT_MIN_MINORITY):
    eta, cancel, thr = load_models()
    results = {"data-quality gate": data_quality_gate(train, cancel, min_minority),
               "model gate": model_gate(train, test, eta, cancel),
               "output gate": output_gate(test, eta, cancel, thr)}
    return results


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.csv")
    ap.add_argument("--test", default="data/test.csv")
    ap.add_argument("--min-minority", type=float, default=DEFAULT_MIN_MINORITY)
    a = ap.parse_args(argv)
    train, test = pd.read_csv(a.train), pd.read_csv(a.test)
    print(f"train: {a.train} ({len(train)} rows); test: {a.test} ({len(test)} rows); minority threshold {a.min_minority:.0%}")
    results = run_gates(train, test, a.min_minority)
    for name, (passed, reasons) in results.items():
        print(f"\n[{'PASS' if passed else 'FAIL'}] {name}")
        for r in reasons:
            print("   " + r)
    failed = [n for n, (p, _) in results.items() if not p]
    print("\nRELEASE GATES: " + ("ALL PASSED" if not failed else "FAILED -> " + ", ".join(failed)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())