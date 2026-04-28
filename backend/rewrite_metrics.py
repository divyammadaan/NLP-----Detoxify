"""
rewrite_metrics.py
------------------
Computes F1, Precision, Recall, Accuracy, ROC-AUC on REWRITTEN OUTPUT.

Task definition:
  - We want to know: after rewriting, is the output clean?
  - Ground truth label: 0 (we want ALL outputs to be clean/non-toxic)
  - Prediction: LR score of the REWRITTEN text (not the original)

  A CORRECT prediction means:
    - Toxic input  → rewritten output scores < 0.5  (successfully detoxified)
    - Clean input  → output unchanged, still scores < 0.5 (correctly preserved)

  A WRONG prediction means:
    - Toxic input  → rewritten output STILL scores >= 0.5 (failed to detoxify)
    - Clean input  → output was changed and now scores >= 0.5 (wrongly made toxic)

  So:
    y_true = 0 for ALL samples (we want all outputs to be clean)
    y_pred = 0 if rewritten_score < 0.5 else 1
    y_score = rewritten_score (for ROC-AUC, lower = better detox)

  For ROC-AUC we invert: score = 1 - rewritten_score
  so higher score = better detoxification.

Usage:
  python rewrite_metrics.py --samples 30
  python rewrite_metrics.py --samples 60 --out rewrite_metrics.json
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve, confusion_matrix,
)
import requests

# ── Config ────────────────────────────────────────────────────────────────
API_BASE  = "http://localhost:8000"
DATA_PATH = Path(__file__).parent.parent / "data" / "jigsaw_dataset.csv"
OUT_DIR   = Path(__file__).parent / "eval_graphs"
OUT_DIR.mkdir(exist_ok=True)

DETOX_THRESHOLD = 0.5   # rewritten text scoring below this = successfully detoxified

# ── Args ──────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--samples", type=int, default=30,
                    help="Total samples (balanced toxic+clean). Default: 30")
parser.add_argument("--out", type=str, default=None)
args = parser.parse_args()

HALF = args.samples // 2

# ── Load data ─────────────────────────────────────────────────────────────
print(f"\n{'='*65}")
print(f"  ToxiClear — Rewriting Quality Metrics (on rewritten output)")
print(f"  Samples: {args.samples} ({HALF} toxic + {HALF} clean)")
print(f"  Task: after rewriting, is the output clean?")
print(f"{'='*65}\n")

if not DATA_PATH.exists():
    print(f"ERROR: {DATA_PATH} not found.")
    sys.exit(1)

print("Loading Jigsaw dataset...")
toxic_texts, clean_texts = [], []

with open(DATA_PATH, encoding="latin-1", errors="replace", newline="") as f:
    reader = csv.reader(f)
    header = next(reader)
    tc = header.index("comment_text")
    lc = header.index("toxic")
    for row in reader:
        if len(row) != len(header):
            continue
        try:
            label = int(row[lc])
        except ValueError:
            continue
        text = row[tc].strip()
        if not text or len(text) < 10 or len(text) > 300:
            continue
        if label == 1 and len(toxic_texts) < HALF:
            toxic_texts.append(text)
        elif label == 0 and len(clean_texts) < HALF:
            clean_texts.append(text)
        if len(toxic_texts) >= HALF and len(clean_texts) >= HALF:
            break

all_texts    = toxic_texts + clean_texts
# Ground truth: we WANT all outputs to be clean (0)
# So y_true = 0 for everything — a perfect system outputs clean text always
y_true_clean = [0] * len(all_texts)
# Original labels (for context)
orig_labels  = [1] * len(toxic_texts) + [0] * len(clean_texts)

print(f"Loaded: {len(toxic_texts)} toxic + {len(clean_texts)} clean\n")

# ── API helpers ───────────────────────────────────────────────────────────
def get_rewritten(text: str, mode: str) -> str:
    """Get rewritten text from /analyze endpoint."""
    try:
        r = requests.post(f"{API_BASE}/analyze",
                          params={"mode": mode},
                          json={"text": text}, timeout=30)
        return r.json().get("cleaned_text", text) if r.ok else text
    except Exception:
        return text

def get_t5_only_rewritten(text: str) -> str:
    """Get rewritten text from /t5_only endpoint."""
    try:
        r = requests.post(f"{API_BASE}/t5_only",
                          json={"text": text}, timeout=30)
        return r.json().get("rewritten", text) if r.ok else text
    except Exception:
        return text

def rescore(text: str) -> float:
    """Get LR toxicity score for any text."""
    try:
        r = requests.post(f"{API_BASE}/analyze",
                          params={"mode": "none"},
                          json={"text": text}, timeout=15)
        return r.json().get("toxicity_score", 0.5) if r.ok else 0.5
    except Exception:
        return 0.5

# ── Collect rewritten outputs and rescore ─────────────────────────────────
print("Collecting rewritten outputs and rescoring...")
print("(3 API calls per sample: T5+Pipeline, T5 Alone, Rule-Based)\n")

t_start = time.time()

# Per-approach: store rewritten scores (lower = better detox)
rewrite_scores = {
    "T5 + Pipeline": [],
    "T5 Alone":      [],
    "Rule-Based":    [],
}

for i, text in enumerate(all_texts, 1):
    if i % 5 == 0:
        elapsed = time.time() - t_start
        eta = elapsed / i * (len(all_texts) - i)
        orig = "TOXIC" if orig_labels[i-1] == 1 else "CLEAN"
        print(f"  [{i:>3}/{len(all_texts)}] {orig}  elapsed={elapsed:.0f}s  eta={eta:.0f}s")

    # T5 + Pipeline
    rw_pipe = get_rewritten(text, "t5")
    score_pipe = rescore(rw_pipe)
    rewrite_scores["T5 + Pipeline"].append(score_pipe)

    # T5 Alone
    rw_t5 = get_t5_only_rewritten(text)
    score_t5 = rescore(rw_t5)
    rewrite_scores["T5 Alone"].append(score_t5)

    # Rule-Based
    rw_rb = get_rewritten(text, "rule_based")
    score_rb = rescore(rw_rb)
    rewrite_scores["Rule-Based"].append(score_rb)

elapsed_total = time.time() - t_start
print(f"\nDone in {elapsed_total:.0f}s\n")

# ── Compute metrics ───────────────────────────────────────────────────────
#
# y_true = 0 for all (we want all outputs to be clean)
# y_pred = 0 if rewritten_score < DETOX_THRESHOLD else 1
#          (0 = successfully detoxified, 1 = still toxic)
#
# For ROC-AUC: use (1 - rewritten_score) as the "detox confidence"
# Higher value = more confident the output is clean

y_true = np.array(y_true_clean)   # all zeros — we want clean output

print("Computing metrics on rewritten outputs...\n")

metrics = {}
for approach in ["T5 + Pipeline", "T5 Alone", "Rule-Based"]:
    scores_arr = np.array(rewrite_scores[approach])

    # Binary prediction: 0 = clean output, 1 = still toxic
    preds = (scores_arr >= DETOX_THRESHOLD).astype(int)

    # Detox confidence for ROC: 1 - score (higher = better detox)
    detox_confidence = 1.0 - scores_arr

    acc  = accuracy_score(y_true, preds)
    # precision/recall/f1 with pos_label=0 (clean is the positive class)
    prec = precision_score(y_true, preds, pos_label=0, zero_division=0)
    rec  = recall_score(y_true, preds, pos_label=0, zero_division=0)
    f1   = f1_score(y_true, preds, pos_label=0, zero_division=0)

    try:
        # ROC-AUC: use original labels (1=toxic, 0=clean) vs
        # inverted rewritten score (1 - score).
        # A good rewriter should produce LOW scores for toxic inputs
        # and LOW scores for clean inputs.
        # We measure: does the rewriter reduce toxic scores more than clean?
        # y_true = original labels, score = (1 - rewritten_score)
        # Higher (1-score) for toxic = better detox
        auc = roc_auc_score(np.array(orig_labels), 1.0 - scores_arr)
    except Exception:
        auc = 0.5

    cm = confusion_matrix(y_true, preds, labels=[0, 1])

    # Count how many toxic inputs were successfully detoxified
    toxic_success = sum(
        1 for j, s in enumerate(scores_arr)
        if orig_labels[j] == 1 and s < DETOX_THRESHOLD
    )
    clean_preserved = sum(
        1 for j, s in enumerate(scores_arr)
        if orig_labels[j] == 0 and s < DETOX_THRESHOLD
    )

    metrics[approach] = {
        "accuracy":           round(float(acc),  4),
        "precision":          round(float(prec), 4),
        "recall":             round(float(rec),  4),
        "f1":                 round(float(f1),   4),
        "roc_auc":            round(float(auc),  4),
        "avg_output_score":   round(float(scores_arr.mean()), 4),
        "toxic_detox_rate":   round(toxic_success / max(len(toxic_texts), 1), 4),
        "clean_preserve_rate":round(clean_preserved / max(len(clean_texts), 1), 4),
        "confusion_matrix":   cm.tolist(),
        "scores":             scores_arr.tolist(),
        "preds":              preds.tolist(),
    }

# ── Print table ───────────────────────────────────────────────────────────
print(f"{'='*65}")
print(f"  REWRITING QUALITY METRICS  ({args.samples} samples)")
print(f"  Positive class = CLEAN output (score < {DETOX_THRESHOLD})")
print(f"{'='*65}\n")

metric_rows = [
    ("Accuracy",           "accuracy",
     "% of outputs correctly classified as clean"),
    ("Precision",          "precision",
     "Of outputs predicted clean, how many actually are"),
    ("Recall",             "recall",
     "Of all outputs that should be clean, how many were"),
    ("F1 Score",           "f1",
     "Harmonic mean of precision and recall"),
    ("ROC-AUC",            "roc_auc",
     "Ability to rank clean outputs above toxic ones"),
    ("Avg Output Score",   "avg_output_score",
     "Avg LR toxicity score of rewritten text (lower=better)"),
    ("Toxic Detox Rate",   "toxic_detox_rate",
     "% of toxic inputs successfully detoxified"),
    ("Clean Preserve Rate","clean_preserve_rate",
     "% of clean inputs kept clean after rewriting"),
]

print(f"  {'Metric':<22} {'T5+Pipeline':>14} {'T5 Alone':>12} {'Rule-Based':>12}  Note")
print(f"  {'-'*22} {'-'*14} {'-'*12} {'-'*12}  {'-'*35}")

for label, key, note in metric_rows:
    p = metrics["T5 + Pipeline"][key]
    t = metrics["T5 Alone"][key]
    r = metrics["Rule-Based"][key]

    # For avg_output_score, lower is better
    if key == "avg_output_score":
        best = min(p, t, r)
    else:
        best = max(p, t, r)

    def mark(v):
        return f"*{v:.4f}*" if v == best else f" {v:.4f} "

    print(f"  {label:<22} {mark(p):>14} {mark(t):>12} {mark(r):>12}  {note}")

print(f"\n  * = best value for that metric")

# ── Confusion matrices ────────────────────────────────────────────────────
print(f"\n  CONFUSION MATRICES (rows=actual, cols=predicted)")
print(f"  Positive class = CLEAN (0), Negative class = STILL TOXIC (1)\n")
for approach in ["T5 + Pipeline", "T5 Alone", "Rule-Based"]:
    cm = metrics[approach]["confusion_matrix"]
    # cm[0][0]=TN(clean→clean), cm[0][1]=FP(clean→toxic)
    # cm[1][0]=FN(toxic→clean), cm[1][1]=TP(toxic→toxic)
    # Wait — y_true is all 0, so:
    # cm[0][0] = correctly predicted clean (TP for class 0)
    # cm[0][1] = incorrectly predicted still-toxic (FP for class 1)
    tn = cm[0][0]; fp = cm[0][1]
    print(f"  {approach}:")
    print(f"    Output clean (correct): {tn}  |  Output still toxic (wrong): {fp}")

# ── GRAPHS ────────────────────────────────────────────────────────────────
print(f"\nGenerating graphs...")

DARK_BG = "#0f1117"
SURFACE = "#1a1d27"
BORDER  = "#2e3250"
TEXT    = "#e8eaf6"
MUTED   = "#8892b0"

colors = {
    "T5 + Pipeline": "#6c63ff",
    "T5 Alone":      "#ff4d6d",
    "Rule-Based":    "#00c896",
}

# ── Graph 1–3: Individual ROC curves ─────────────────────────────────────
for approach in ["T5 + Pipeline", "T5 Alone", "Rule-Based"]:
    scores_arr = np.array(metrics[approach]["scores"])
    detox_conf = 1.0 - scores_arr
    auc = metrics[approach]["roc_auc"]

    try:
        fpr, tpr, thresholds = roc_curve(np.array(orig_labels), detox_conf)
    except Exception:
        continue

    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(SURFACE)

    ax.plot(fpr, tpr, color=colors[approach], linewidth=2.5,
            label=f"ROC Curve (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], color="#555", linestyle="--",
            linewidth=1.2, label="Random (AUC = 0.50)")

    opt_idx = np.argmax(tpr - fpr)
    ax.scatter(fpr[opt_idx], tpr[opt_idx], color="white", s=90, zorder=5,
               label=f"Optimal point")

    ax.fill_between(fpr, tpr, alpha=0.12, color=colors[approach])
    ax.set_xlabel("False Positive Rate", color=TEXT, fontsize=12)
    ax.set_ylabel("True Positive Rate",  color=TEXT, fontsize=12)
    ax.set_title(f"ROC Curve — {approach}\n(Rewriting Quality, AUC = {auc:.4f})",
                 color=TEXT, fontsize=13, fontweight="bold")
    ax.tick_params(colors=MUTED)
    for sp in ax.spines.values(): sp.set_color(BORDER)
    ax.legend(facecolor="#22263a", edgecolor=BORDER, labelcolor=TEXT, fontsize=10)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
    ax.grid(True, color=BORDER, alpha=0.5)

    safe = approach.replace(" ", "_").replace("+", "plus")
    p = OUT_DIR / f"rewrite_roc_{safe}.png"
    plt.tight_layout()
    plt.savefig(p, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print(f"  Saved: {p.name}")

# ── Graph 4: All 3 ROC curves combined ───────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 7))
fig.patch.set_facecolor(DARK_BG)
ax.set_facecolor(SURFACE)

for approach in ["T5 + Pipeline", "T5 Alone", "Rule-Based"]:
    scores_arr = np.array(metrics[approach]["scores"])
    detox_conf = 1.0 - scores_arr
    auc = metrics[approach]["roc_auc"]
    try:
        fpr, tpr, _ = roc_curve(np.array(orig_labels), detox_conf)
        ax.plot(fpr, tpr, color=colors[approach], linewidth=2.5,
                label=f"{approach}  (AUC = {auc:.4f})")
        ax.fill_between(fpr, tpr, alpha=0.07, color=colors[approach])
    except Exception:
        pass

ax.plot([0, 1], [0, 1], color="#555", linestyle="--",
        linewidth=1.2, label="Random (AUC = 0.50)")
ax.set_xlabel("False Positive Rate", color=TEXT, fontsize=12)
ax.set_ylabel("True Positive Rate",  color=TEXT, fontsize=12)
ax.set_title("ROC Curves — Rewriting Quality\n(All Three Approaches)",
             color=TEXT, fontsize=13, fontweight="bold")
ax.tick_params(colors=MUTED)
for sp in ax.spines.values(): sp.set_color(BORDER)
ax.legend(facecolor="#22263a", edgecolor=BORDER, labelcolor=TEXT, fontsize=10)
ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
ax.grid(True, color=BORDER, alpha=0.5)

p = OUT_DIR / "rewrite_roc_all_combined.png"
plt.tight_layout()
plt.savefig(p, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
plt.close()
print(f"  Saved: {p.name}")

# ── Graph 5: Bar chart — F1, Precision, Recall, Accuracy ─────────────────
fig, ax = plt.subplots(figsize=(11, 6))
fig.patch.set_facecolor(DARK_BG)
ax.set_facecolor(SURFACE)

bar_keys   = ["accuracy", "precision", "recall", "f1"]
bar_labels = ["Accuracy", "Precision", "Recall", "F1 Score"]
approaches_list = ["T5 + Pipeline", "T5 Alone", "Rule-Based"]
bar_colors_list = ["#6c63ff", "#ff4d6d", "#00c896"]

x     = np.arange(len(bar_labels))
width = 0.25

for j, (approach, color) in enumerate(zip(approaches_list, bar_colors_list)):
    vals = [metrics[approach][m] for m in bar_keys]
    bars = ax.bar(x + j * width, vals, width, label=approach,
                  color=color, alpha=0.85, edgecolor=DARK_BG, linewidth=0.8)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.012,
                f"{val:.3f}", ha="center", va="bottom",
                color=TEXT, fontsize=8.5, fontweight="bold")

ax.set_xticks(x + width)
ax.set_xticklabels(bar_labels, color=TEXT, fontsize=12)
ax.set_ylabel("Score (0–1)", color=TEXT, fontsize=11)
ax.set_title("Rewriting Quality — F1, Precision, Recall, Accuracy\n"
             "(Positive class = clean output after rewriting)",
             color=TEXT, fontsize=12, fontweight="bold")
ax.set_ylim(0, 1.18)
ax.tick_params(colors=MUTED)
for sp in ax.spines.values(): sp.set_color(BORDER)
ax.legend(facecolor="#22263a", edgecolor=BORDER, labelcolor=TEXT, fontsize=10)
ax.grid(True, axis="y", color=BORDER, alpha=0.5)

p = OUT_DIR / "rewrite_metrics_bar.png"
plt.tight_layout()
plt.savefig(p, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
plt.close()
print(f"  Saved: {p.name}")

# ── Graph 6: Score distribution — before vs after rewriting ──────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.patch.set_facecolor(DARK_BG)
fig.suptitle("Toxicity Score Distribution — Before vs After Rewriting",
             color=TEXT, fontsize=13, fontweight="bold", y=1.02)

# Original scores
orig_scores_arr = []
for text in all_texts:
    try:
        r = requests.post(f"{API_BASE}/analyze",
                          params={"mode": "none"},
                          json={"text": text}, timeout=15)
        orig_scores_arr.append(r.json().get("toxicity_score", 0.5))
    except Exception:
        orig_scores_arr.append(0.5)

for ax_i, (approach, color) in enumerate(zip(approaches_list, bar_colors_list)):
    axes[ax_i].set_facecolor(SURFACE)
    after_scores = metrics[approach]["scores"]

    axes[ax_i].hist(orig_scores_arr, bins=15, alpha=0.5,
                    color="#ffb347", label="Before rewriting", density=True)
    axes[ax_i].hist(after_scores, bins=15, alpha=0.7,
                    color=color, label="After rewriting", density=True)
    axes[ax_i].axvline(x=0.5, color="white", linestyle="--",
                       linewidth=1.2, alpha=0.7, label="Threshold 0.5")

    axes[ax_i].set_title(approach, color=TEXT, fontsize=11, fontweight="bold")
    axes[ax_i].set_xlabel("Toxicity Score", color=TEXT)
    axes[ax_i].set_ylabel("Density", color=TEXT)
    axes[ax_i].tick_params(colors=MUTED)
    for sp in axes[ax_i].spines.values(): sp.set_color(BORDER)
    axes[ax_i].legend(facecolor="#22263a", edgecolor=BORDER,
                      labelcolor=TEXT, fontsize=8)

plt.tight_layout()
p = OUT_DIR / "rewrite_score_distribution.png"
plt.savefig(p, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
plt.close()
print(f"  Saved: {p.name}")

# ── Confusion matrix graph ────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.patch.set_facecolor(DARK_BG)
fig.suptitle("Confusion Matrices — Rewriting Quality\n"
             "(Did the rewriter successfully produce clean output?)",
             color=TEXT, fontsize=12, fontweight="bold", y=1.04)

for ax_i, (approach, color) in enumerate(zip(approaches_list, bar_colors_list)):
    cm_arr = np.array(metrics[approach]["confusion_matrix"])
    axes[ax_i].set_facecolor(SURFACE)
    axes[ax_i].imshow(cm_arr, interpolation="nearest", cmap="Blues")
    axes[ax_i].set_title(approach, color=TEXT, fontsize=11, fontweight="bold")
    axes[ax_i].set_xlabel("Predicted", color=TEXT)
    axes[ax_i].set_ylabel("Actual (all want clean=0)", color=TEXT)
    axes[ax_i].set_xticks([0, 1])
    axes[ax_i].set_yticks([0, 1])
    axes[ax_i].set_xticklabels(["Clean", "Toxic"], color=TEXT)
    axes[ax_i].set_yticklabels(["Clean", "Toxic"], color=TEXT)
    axes[ax_i].tick_params(colors=MUTED)
    for sp in axes[ax_i].spines.values(): sp.set_color(BORDER)

    thresh = cm_arr.max() / 2.0
    labels_map = {(0,0):"Correct\n(clean)", (0,1):"Wrong\n(still toxic)"}
    for row in range(cm_arr.shape[0]):
        for col in range(cm_arr.shape[1]):
            lbl = labels_map.get((row, col), "")
            axes[ax_i].text(
                col, row,
                f"{lbl}\n{cm_arr[row,col]}",
                ha="center", va="center", fontsize=11, fontweight="bold",
                color="white" if cm_arr[row,col] > thresh else "#1a1d27")

plt.tight_layout()
p = OUT_DIR / "rewrite_confusion_matrices.png"
plt.savefig(p, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
plt.close()
print(f"  Saved: {p.name}")

# ── Final summary ─────────────────────────────────────────────────────────
print(f"\n{'='*65}")
print(f"  FINAL SUMMARY")
print(f"{'='*65}\n")
print(f"  {'Metric':<22} {'T5+Pipeline':>13} {'T5 Alone':>11} {'Rule-Based':>11}")
print(f"  {'-'*22} {'-'*13} {'-'*11} {'-'*11}")
for label, key, _ in metric_rows:
    p_v = metrics["T5 + Pipeline"][key]
    t_v = metrics["T5 Alone"][key]
    r_v = metrics["Rule-Based"][key]
    best = min(p_v, t_v, r_v) if key == "avg_output_score" else max(p_v, t_v, r_v)
    def mark(v): return f"*{v:.4f}*" if v == best else f"{v:.4f}"
    print(f"  {label:<22} {mark(p_v):>13} {mark(t_v):>11} {mark(r_v):>11}")

print(f"\n  * = best | Graphs saved to: {OUT_DIR}/")

# ── Save JSON ─────────────────────────────────────────────────────────────
output_json = {
    "config": {"samples": args.samples, "detox_threshold": DETOX_THRESHOLD},
    "metrics": {a: {k: v for k, v in metrics[a].items()
                    if k not in ("scores", "preds", "confusion_matrix")}
                for a in metrics},
    "confusion_matrices": {a: metrics[a]["confusion_matrix"] for a in metrics},
}
if args.out:
    with open(args.out, "w") as f:
        json.dump(output_json, f, indent=2)
    print(f"\n  JSON saved to: {args.out}")

print("\nJSON OUTPUT:")
print(json.dumps(output_json, indent=2))
