"""Part B, Stage 3: PyTorch neural-network challenger to the Stage 2 cancellation model.

Uses the SAME fitted preprocessing as Stage 2 (taken from models/cancel_pipeline.joblib) and the same
train/test files. The test set is used only for the final comparison; early stopping, the learning-rate
scheduler and the NN's threshold use a stratified 20% validation hold-out of the training set.

Run from the repository root (after partB_cancel_risk.py has written the Stage 2 files):
    PYTHONPATH=. python scripts/partB_neural_challenger.py
(PowerShell: $env:PYTHONPATH="."; python scripts/partB_neural_challenger.py)
"""
import copy
import json
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import train_test_split

from src import features as F   # noqa: F401  (needed so the pickled pipeline can resolve src.features.build_features)

SEED = 42
BATCH = 256
MAX_EPOCHS = 60
PATIENCE = 8
COST_FN, COST_FP = 120.0, 15.0
REPORT = "reports/partB_neural_challenger.md"
CKPT = "models/cancel_mlp.pt"

torch.manual_seed(SEED)
np.random.seed(SEED)


def md(df, floatfmt="{:.4f}"):
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "| " + " | ".join("---" for _ in df.columns) + " |"]
    for _, r in df.astype(object).iterrows():
        lines.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(lines)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def cost_per_1000(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    fn = int(((y == 1) & (pred == 0)).sum()); fp = int(((y == 0) & (pred == 1)).sum())
    return (COST_FN * fn + COST_FP * fp) / len(y) * 1000.0


def evaluate(y, proba, thr):
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(pr_auc=float(average_precision_score(y, proba)),
                recall=float(tp / (tp + fn)) if (tp + fn) else 0.0,
                precision=float(tp / (tp + fp)) if (tp + fp) else 0.0,
                cost=cost_per_1000(y, pred), fn=int(fn), fp=int(fp))


# ---------------------------------------------------------------- model
class CancelMLP(nn.Module):
    """input -> 64 -> BN -> ReLU -> 32 -> BN -> ReLU -> 1 (logit). No BN or ReLU after the output layer."""

    def __init__(self, n_in):
        super().__init__()
        self.fc1, self.bn1 = nn.Linear(n_in, 64), nn.BatchNorm1d(64)
        self.fc2, self.bn2 = nn.Linear(64, 32), nn.BatchNorm1d(32)
        self.out = nn.Linear(32, 1)
        self.act = nn.ReLU()
        for lin in (self.fc1, self.fc2, self.out):          # He (Kaiming) initialisation
            nn.init.kaiming_normal_(lin.weight, nonlinearity="relu")
            nn.init.zeros_(lin.bias)

    def forward(self, x):
        x = self.act(self.bn1(self.fc1(x)))                  # batch norm BEFORE the activation
        x = self.act(self.bn2(self.fc2(x)))
        return self.out(x).squeeze(1)                        # raw logits


def predict_logits(model, X):
    model.eval()
    with torch.no_grad():                                    # evaluation without gradient tracking
        return model(X).numpy()


# ---------------------------------------------------------------- data: same split, same fitted preprocessing
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y_all = train["cancelled"].to_numpy()
y_te = test["cancelled"].to_numpy()
stage2 = joblib.load("models/cancel_pipeline.joblib")        # fitted on the whole training set in Stage 2


def to_dense(df):
    Z = stage2.named_steps["prep"].transform(stage2.named_steps["features"].transform(df.drop(columns=["cancelled"])))
    return np.asarray(Z.toarray() if hasattr(Z, "toarray") else Z, dtype=np.float32)


Z_all, Z_te = to_dense(train), to_dense(test)
n_in = Z_all.shape[1]
idx_fit, idx_val = train_test_split(np.arange(len(y_all)), test_size=0.2, stratify=y_all, random_state=SEED)
Xf, yf = torch.from_numpy(Z_all[idx_fit]), torch.from_numpy(y_all[idx_fit].astype(np.float32))
Xv, yv_np = torch.from_numpy(Z_all[idx_val]), y_all[idx_val]
Xt = torch.from_numpy(Z_te)
assert len(idx_fit) % BATCH != 1, "a final batch of size 1 would break batch normalisation"
print(f"features={n_in}  fit rows={len(idx_fit)}  validation rows={len(idx_val)} (positives {int(yv_np.sum())})  test rows={len(y_te)}")

# ---------------------------------------------------------------- task 17: architecture and parameter count
model = CancelMLP(n_in)
by_formula = (n_in * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1) + (2 * 64) + (2 * 32)   # linear layers + BN scale/shift
by_sum = sum(p.numel() for p in model.parameters())
assert by_formula == by_sum, f"parameter count mismatch: {by_formula} vs {by_sum}"
print(f"Parameters: by formula = {by_formula}, by sum(p.numel()) = {by_sum}  (equal)")

# ---------------------------------------------------------------- tasks 18-20: loss, optimiser, loop, scheduler, early stopping
n_pos = float(yf.sum()); n_neg = float(len(yf) - n_pos)
pos_weight = torch.tensor(n_neg / n_pos)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)     # sigmoid + BCE in one stable op, positives up-weighted
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
loader = DataLoader(TensorDataset(Xf, yf), batch_size=BATCH, shuffle=True,
                    generator=torch.Generator().manual_seed(SEED))

history, best_ap, best_epoch, best_state, bad, stopped_at = [], -1.0, 0, None, 0, None
for epoch in range(1, MAX_EPOCHS + 1):
    lr_used = optimizer.param_groups[0]["lr"]
    model.train()
    total, seen = 0.0, 0
    for xb, yb in loader:
        optimizer.zero_grad()                 # 1. zero the gradients
        logits = model(xb)                    # 2. forward pass
        loss = criterion(logits, yb)          # 3. loss
        loss.backward()                       # 4. backward pass
        optimizer.step()                      # 5. optimiser step
        total += loss.item() * len(xb); seen += len(xb)
    val_ap = float(average_precision_score(yv_np, sigmoid(predict_logits(model, Xv))))
    scheduler.step(val_ap)
    history.append((epoch, total / seen, val_ap, lr_used))
    print(f"epoch {epoch:2d}  loss={total / seen:.4f}  val PR-AUC={val_ap:.4f}  lr={lr_used:.6f}")
    if val_ap > best_ap:
        best_ap, best_epoch, bad = val_ap, epoch, 0
        best_state = copy.deepcopy(model.state_dict())
    else:
        bad += 1
        if bad >= PATIENCE:
            stopped_at = epoch
            print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}, val PR-AUC {best_ap:.4f})")
            break

# ---------------------------------------------------------------- checkpoint: save, reload into a fresh model, compare
model.load_state_dict(best_state)
torch.save(best_state, CKPT)
logits_best = predict_logits(model, Xv)
fresh = CancelMLP(n_in)
fresh.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=True))
ckpt_diff = float(np.abs(predict_logits(fresh, Xv) - logits_best).max())
assert ckpt_diff < 1e-6, f"checkpoint reload mismatch: {ckpt_diff}"
print(f"Checkpoint reload assertion passed (max |logit difference| = {ckpt_diff:.2e})")

# ---------------------------------------------------------------- task 21: comparison on the SAME test set
thresholds = np.round(np.arange(0.05, 0.9501, 0.01), 2)
p_val = sigmoid(logits_best)
nn_sweep = [cost_per_1000(yv_np, p_val >= t) for t in thresholds]
nn_thr = float(thresholds[int(np.argmin(nn_sweep))])         # chosen on VALIDATION predictions, never on test
p_te_nn = sigmoid(predict_logits(model, Xt))
s2_thr = float(json.load(open("models/cancel_threshold.json"))["threshold"])
p_te_s2 = stage2.predict_proba(test.drop(columns=["cancelled"]))[:, 1]
nn_res, s2_res = evaluate(y_te, p_te_nn, nn_thr), evaluate(y_te, p_te_s2, s2_thr)
cmp_df = pd.DataFrame([
    ["Stage 2 model (saved pipeline)", s2_thr, s2_res["pr_auc"], s2_res["recall"], s2_res["precision"], s2_res["cost"]],
    ["Neural network (MLP 64-32)", nn_thr, nn_res["pr_auc"], nn_res["recall"], nn_res["precision"], nn_res["cost"]],
], columns=["model", "threshold", "test PR-AUC", "recall", "precision", "cost per 1,000 orders (INR)"])
print(cmp_df.round(4).to_string(index=False))

# draft recommendation (at most 150 words); rewrite it in your own words
nn_wins = (nn_res["pr_auc"] > s2_res["pr_auc"] + 0.02) and (nn_res["cost"] < s2_res["cost"])
if nn_wins:
    rec = (f"Serve the neural network: on the same test orders it has higher PR-AUC ({nn_res['pr_auc']:.3f} vs {s2_res['pr_auc']:.3f}) "
           f"and lower cost (INR {nn_res['cost']:.0f} vs {s2_res['cost']:.0f} per 1,000 orders). The price is interpretability: it has no "
           f"built-in explanation, so SHAP or similar would be needed, and it adds a PyTorch dependency and a larger container. "
           f"Because the margin comes from {int(sum(y_te))} test positives, it should be re-checked on fresh data before release.")
else:
    rec = (f"Serve the Stage 2 model. The network does not clearly beat it: PR-AUC {nn_res['pr_auc']:.3f} vs {s2_res['pr_auc']:.3f}, "
           f"cost INR {nn_res['cost']:.0f} vs {s2_res['cost']:.0f} per 1,000 orders, on {int(sum(y_te))} test positives where small gaps are noise. "
           f"The Stage 2 model is easier to explain (SHAP on trees, readable rules from the pruned tree), cheaper to run and package "
           f"(no PyTorch in the serving image), and was trained on all training rows rather than 80 percent.")
assert len(rec.split()) <= 150, f"recommendation is {len(rec.split())} words"

# ---------------------------------------------------------------- report
stop_text = (f"early stopping triggered at epoch {stopped_at}" if stopped_at
             else f"training ran to the {MAX_EPOCHS}-epoch cap without early stopping")
epoch_df = pd.DataFrame(history, columns=["epoch", "train loss", "val PR-AUC", "learning rate"])
epoch_df["learning rate"] = epoch_df["learning rate"].map(lambda v: f"{v:.6f}")
report = f"""# Part B, Stage 3: neural-network challenger

## 1. Architecture

`CancelMLP` (a subclass of `nn.Module`): input layer of **{n_in}** preprocessed features (the same fitted preprocessing as
Stage 2, taken from `models/cancel_pipeline.joblib` and converted to dense arrays), then
Linear({n_in}, 64) - BatchNorm - ReLU, Linear(64, 32) - BatchNorm - ReLU, and Linear(32, 1) giving one logit. Batch
normalisation sits before each ReLU; the output layer has neither. All linear layers use He (Kaiming) normal
initialisation with zero biases.

**Parameter count, two ways**

| Method | Count |
| --- | ---: |
| Formula: ({n_in}x64+64) + (64x32+32) + (32x1+1) + BN scale/shift (2x64 + 2x32) | {by_formula} |
| `sum(p.numel() for p in model.parameters())` | {by_sum} |

The two are asserted equal. (Batch-norm running means and variances are buffers, not parameters.)

## 2. Training setup

Loss: `BCEWithLogitsLoss` (sigmoid plus binary cross-entropy) with `pos_weight` = {n_neg / n_pos:.2f} (negatives / positives in the
fitting rows). Optimiser: Adam, learning rate 0.001. Mini-batches of {BATCH} with shuffling on; five steps per batch in this
order: zero gradients, forward pass, loss, backward pass, optimiser step. Evaluation runs under `torch.no_grad()` with the model
in `eval()` mode.

Validation: a stratified 20% hold-out of the training set (seed 42): {len(idx_fit):,} rows for fitting, {len(idx_val):,} for
validation. Scheduler: `ReduceLROnPlateau` on validation PR-AUC (factor 0.5, patience 3). Early stopping on validation PR-AUC
with patience {PATIENCE} and a cap of {MAX_EPOCHS} epochs.

**Result:** best validation PR-AUC **{best_ap:.4f}** at epoch **{best_epoch}**;
{stop_text}.
The learning-rate column shows when the scheduler halved the rate.

{md(epoch_df)}

## 3. Checkpoint

The best weights were saved with `torch.save(model.state_dict(), "models/cancel_mlp.pt")`, reloaded into a freshly constructed
`CancelMLP`, and the validation logits compared: maximum absolute difference **{ckpt_diff:.2e}** (asserted below 1e-6).

## 4. Comparison with the Stage 2 model (same test orders)

Both models are scored on the same {len(y_te):,} test orders at a threshold that was **not** chosen on the test set: the Stage 2
model uses its saved out-of-fold threshold ({s2_thr:.2f}); the network uses the threshold with the lowest cost on its own
validation predictions ({nn_thr:.2f}). Note that the network was trained on 80% of the training rows, the Stage 2 model on all of them.

{md(cmp_df)}

## 5. Recommendation (draft, at most 150 words)

{rec}
"""
with open(REPORT, "w", encoding="utf-8") as f:
    f.write(report)
print(f"\nWrote {REPORT} and {CKPT}")