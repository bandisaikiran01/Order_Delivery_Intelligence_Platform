# Part B, Stage 3: neural-network challenger

## 1. Architecture

`CancelMLP` (a subclass of `nn.Module`): input layer of **35** preprocessed features (the same fitted preprocessing as
Stage 2, taken from `models/cancel_pipeline.joblib` and converted to dense arrays), then
Linear(35, 64) - BatchNorm - ReLU, Linear(64, 32) - BatchNorm - ReLU, and Linear(32, 1) giving one logit. Batch
normalisation sits before each ReLU; the output layer has neither. All linear layers use He (Kaiming) normal
initialisation with zero biases.

**Parameter count, two ways**

| Method | Count |
| --- | ---: |
| Formula: (35x64+64) + (64x32+32) + (32x1+1) + BN scale/shift (2x64 + 2x32) | 4609 |
| `sum(p.numel() for p in model.parameters())` | 4609 |

The two are asserted equal. (Batch-norm running means and variances are buffers, not parameters.)

## 2. Training setup

Loss: `BCEWithLogitsLoss` (sigmoid plus binary cross-entropy) with `pos_weight` = 14.28 (negatives / positives in the
fitting rows). Optimiser: Adam, learning rate 0.001. Mini-batches of 256 with shuffling on; five steps per batch in this
order: zero gradients, forward pass, loss, backward pass, optimiser step. Evaluation runs under `torch.no_grad()` with the model
in `eval()` mode.

Validation: a stratified 20% hold-out of the training set (seed 42): 7,654 rows for fitting, 1,914 for
validation. Scheduler: `ReduceLROnPlateau` on validation PR-AUC (factor 0.5, patience 3). Early stopping on validation PR-AUC
with patience 8 and a cap of 60 epochs.

**Result:** best validation PR-AUC **0.2905** at epoch **6**;
early stopping triggered at epoch 14.
The learning-rate column shows when the scheduler halved the rate.

| epoch | train loss | val PR-AUC | learning rate |
| --- | --- | --- | --- |
| 1 | 1.2692 | 0.2132 | 0.001000 |
| 2 | 1.1451 | 0.2629 | 0.001000 |
| 3 | 1.0885 | 0.2764 | 0.001000 |
| 4 | 1.0538 | 0.2813 | 0.001000 |
| 5 | 1.0275 | 0.2846 | 0.001000 |
| 6 | 1.0051 | 0.2905 | 0.001000 |
| 7 | 0.9823 | 0.2868 | 0.001000 |
| 8 | 0.9603 | 0.2862 | 0.001000 |
| 9 | 0.9429 | 0.2816 | 0.001000 |
| 10 | 0.9292 | 0.2819 | 0.001000 |
| 11 | 0.9141 | 0.2818 | 0.000500 |
| 12 | 0.9068 | 0.2782 | 0.000500 |
| 13 | 0.8954 | 0.2809 | 0.000500 |
| 14 | 0.8872 | 0.2785 | 0.000500 |

## 3. Checkpoint

The best weights were saved with `torch.save(model.state_dict(), "models/cancel_mlp.pt")`, reloaded into a freshly constructed
`CancelMLP`, and the validation logits compared: maximum absolute difference **0.00e+00** (asserted below 1e-6).

## 4. Comparison with the Stage 2 model (same test orders)

Both models are scored on the same 2,392 test orders at a threshold that was **not** chosen on the test set: the Stage 2
model uses its saved out-of-fold threshold (0.60); the network uses the threshold with the lowest cost on its own
validation predictions (0.65). Note that the network was trained on 80% of the training rows, the Stage 2 model on all of them.

| model | threshold | test PR-AUC | recall | precision | cost per 1,000 orders (INR) |
| --- | --- | --- | --- | --- | --- |
| Stage 2 model (saved pipeline) | 0.6000 | 0.3226 | 0.5478 | 0.2139 | 5543.4783 |
| Neural network (MLP 64-32) | 0.6500 | 0.2622 | 0.4586 | 0.2081 | 5982.4415 |

## 5. Recommendation

The neural network did not outperform the Stage 2 model on the metrics that matter for this business problem. The Stage 2 XGBoost model achieved a higher test PR-AUC (0.3226 vs. 0.2622) and a lower operating cost (INR 5,543 vs. INR 5,982 per 1,000 orders), indicating better identification of cancellation risk and lower expected intervention costs. The difference is consistent with the nature of the dataset, which was generated from a relatively simple underlying relationship where tree-based and linear methods are already close to the achievable performance limit. In addition, the Stage 2 model is easier to explain through feature importance and SHAP analysis, making its decisions more transparent to operations staff. It also avoids introducing PyTorch and additional serving dependencies into production. Given its stronger performance, lower business cost, and greater interpretability, the Stage 2 model remains the recommended solution.

