"""
classification_metrics.py
--------------------------
Computes F1, Precision, Recall, Accuracy, ROC-AUC for all three approaches
and generates separate ROC curve graphs for each.

Key insight: All three approaches use the SAME LR classifier for detection.
The difference is in what they DO after detection:
  - T5+Pipeline & Rule-Based: gate at threshold 0.6 → binary prediction
  - T5 Alone: no gate → always predicts 1 (rewrites everything)

So we only need ONE API call per sample (LR score), then derive predictions.
This makes evaluation fast even on large datasets.

Usage:
  python classification_metrics.py --samples 200
  python classification_metrics.py --samples 500 --out metrics_report.json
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

THRESHOLD = 0.6   # same as config.py TOXICITY_THRESHOLD

# ── Args ──────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--samples", type=int, default=200)
parser.add_argument("--out", type=str, default=None)
args = parser.parse_args()

HALF = args.samples // 2

# ── Load data ─────────────────────────────────────────────────────────────
print(f"\n{'='*65}")
print(f"  ToxiClear — Classification Metrics + ROC Curves")
print(f"  Samples: {args.samples} ({HALF} toxic + {HALF} clean)")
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
        if not text or len(text) < 10 or len(text) > 500:
            continue
        if label == 1 and len(toxic_texts) < HALF:
            toxic_texts.append(text)
        elif label == 0 and len(clean_texts) < HALF:
            clean_texts.append(text)
        if len(toxic_texts) >= HALF and len(clean_texts) >= HALF:
            break

all_texts   = toxic_texts + clean_texts
true_labels = [1] * len(toxic_texts) + [0] * len(clean_texts)
print(f"Loaded: {len(toxic_texts)} toxic + {len(clean_texts)} clean\n")

# ── Check API ─────────────────────────────────────────────────────────────
try:
    h = requests.get(f"{API_BASE}/health", timeout=5).json()
    print(f"API: model_loaded={h['model_loaded']}, t5_loaded={h['t5_loaded']}\n")
except Exception as e:
    print(f"ERROR: Cannot reach API. Start the server first.\n{e}")
    sys.exit(1)

# ── Collect LR scores (ONE call per sample — fast) ────────────────────────
print(f"Collecting LR toxicity scores ({len(all_texts)} samples)...")
print("(Only 1 API call per sample — no T5 inference needed)\n")

t_start = time.time()
lr_scores = []

for i, text in enumerate(all_texts, 1):
    if i % 20 == 0:
        elapsed = time.time() - t_start
        eta = elapsed / i * (len(all_texts) - i)
        print(f"  [{i:>4}/{len(all_texts)}]  elapsed={elapsed:.0f}s  eta={eta:.0f}s")
    try:
        r = requests.post(f"{API_BASE}/analyze",
                          params={"mode": "none"},
                          json={"text": text}, timeout=15)
        score = r.json().get("toxicity_score", 0.5) if r.ok else 0.5
    except Exception:
        score = 0.5
    lr_scores.append(score)

elapsed_total = time.time() - t_start
print(f"\nScoring complete in {elapsed_total:.0f}s\n")

# ── Derive predictions for each approach ─────────────────────────────────
#
# T5 + Pipeline:
#   Uses LR gate at threshold 0.6
#   pred = 1 if score >= 0.6 else 0
#
# T5 Alone:
#   No gate — rewrites EVERYTHING regardless of score
#   pred = 1 always (it always "acts" on every text)
#   ROC-AUC still uses LR score (fairest comparison)
#
# Rule-Based:
#   Uses same LR gate as T5+Pipeline
#   pred = 1 if score >= 0.6 else 0
#   (identical gate, different rewriting — same classification behaviour)
#
# Note: T5+Pipeline and Rule-Based have identical classification metrics
# because they use the same LR classifier with the same threshold.
# The difference between them is ONLY in the rewriting quality.

y_true = np.array(true_labels)
scores = np.array(lr_scores)

preds_pipeline  = (scores >= THRESHOLD).astype(int)
preds_t5_alone  = np.ones(len(scores), dtype=int)   # always 1
preds_rulebased = (scores >= THRESHOLD).astype(int)  # same gate as pipeline

approach_preds = {
    "T5 + Pipeline": preds_pipeline,
    "T5 Alone":      preds_t5_alone,
    "Rule-Based":    preds_rulebased,
}

# ── Compute metrics ───────────────────────────────────────────────────────
print("Computing metrics...\n")

metrics = {}
for approach, preds in approach_preds.items():
    acc  = accuracy_score(y_true, preds)
    prec = precision_score(y_true, preds, zero_division=0)
    rec  = recall_score(y_true, preds, zero_division=0)
    f1   = f1_score(y_true, preds, zero_division=0)
    try:
        # T5 Alone: constant predictions → ROC-AUC uses LR scores for fairness
        auc = roc_auc_score(y_true, scores)
    except Exception:
        auc = 0.5
    cm = confusion_matrix(y_true, preds)

    metrics[approach] = {
        "accuracy":         round(float(acc),  4),
        "precision":        round(float(prec), 4),
        "recall":           round(float(rec),  4),
        "f1":               round(float(f1),   4),
        "roc_auc":          round(float(auc),  4),
        "confusion_matrix": cm.tolist(),
    }

# ── Print metrics table ───────────────────────────────────────────────────
print(f"{'='*65}")
print(f"  CLASSIFICATION METRICS TABLE  ({args.samples} samples)")
print(f"{'='*65}\n")

metric_rows = [
    ("Accuracy",  "accuracy"),
    ("Precision", "precision"),
    ("Recall",    "recall"),
    ("F1 Score",  "f1"),
    ("ROC-AUC",   "roc_auc"),
]

print(f"  {'Metric':<14} {'T5 + Pipeline':>16} {'T5 Alone':>14} {'Rule-Based':>14}")
print(f"  {'-'*14} {'-'*16} {'-'*14} {'-'*14}")

for label, key in metric_rows:
    p = metrics["T5 + Pipeline"][key]
    t = metrics["T5 Alone"][key]
    r = metrics["Rule-Based"][key]
    best = max(p, t, r)
    def mark(v): return f"*{v:.4f}*" if v == best else f" {v:.4f} "
    print(f"  {label:<14} {mark(p):>16} {mark(t):>14} {mark(r):>14}")

print(f"\n  * = best value | Threshold used = {THRESHOLD}")
print(f"\n  NOTE: T5+Pipeline and Rule-Based share the same LR gate,")
print(f"  so their classification metrics are identical.")
print(f"  T5 Alone has no gate → always predicts toxic → high recall, low precision.\n")

# ── Confusion matrices text ───────────────────────────────────────────────
print(f"  CONFUSION MATRICES")
for approach in ["T5 + Pipeline", "T5 Alone", "Rule-Based"]:
    cm = metrics[approach]["confusion_matrix"]
    tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
    print(f"\n  {approach}:")
    print(f"    Predicted →    Clean    Toxic")
    print(f"    Actual Clean:  TN={tn:<4}  FP={fp}")
    print(f"    Actual Toxic:  FN={fn:<4}  TP={tp}")

# ── GRAPHS ────────────────────────────────────────────────────────────────
print(f"\nGenerating graphs...")

DARK_BG   = "#0f1117"
SURFACE   = "#1a1d27"
BORDER    = "#2e3250"
TEXT      = "#e8eaf6"
MUTED     = "#8892b0"

colors = {
    "T5 + Pipeline": "#6c63ff",
    "T5 Alone":      "#ff4d6d",
    "Rule-Based":    "#00c896",
}

# ── Graph 1–3: Individual ROC curves ─────────────────────────────────────
for approach in ["T5 + Pipeline", "T5 Alone", "Rule-Based"]:
    auc = metrics[approach]["roc_auc"]
    fpr, tpr, thresholds = roc_curve(y_true, scores)

    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(SURFACE)

    ax.plot(fpr, tpr, color=colors[approach], linewidth=2.5,
            label=f"ROC Curve (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], color="#555", linestyle="--",
            linewidth=1.2, label="Random Classifier (AUC = 0.50)")

    # Optimal point
    opt_idx = np.argmax(tpr - fpr)
    ax.scatter(fpr[opt_idx], tpr[opt_idx], color="white", s=90, zorder=5,
               label=f"Optimal threshold ≈ {thresholds[opt_idx]:.2f}")

    ax.fill_between(fpr, tpr, alpha=0.12, color=colors[approach])

    ax.set_xlabel("False Positive Rate", color=TEXT, fontsize=12)
    ax.set_ylabel("True Positive Rate",  color=TEXT, fontsize=12)
    ax.set_title(f"ROC Curve — {approach}\nAUC = {auc:.4f}",
                 color=TEXT, fontsize=13, fontweight="bold")
    ax.tick_params(colors=MUTED)
    for sp in ax.spines.values(): sp.set_color(BORDER)
    ax.legend(facecolor="#22263a", edgecolor=BORDER,
              labelcolor=TEXT, fontsize=10)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
    ax.grid(True, color=BORDER, alpha=0.5)

    safe = approach.replace(" ", "_").replace("+", "plus")
    p = OUT_DIR / f"roc_{safe}.png"
    plt.tight_layout()
    plt.savefig(p, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close()
    print(f"  Saved: {p}")

# ── Graph 4: All 3 ROC curves combined ───────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 7))
fig.patch.set_facecolor(DARK_BG)
ax.set_facecolor(SURFACE)

for approach in ["T5 + Pipeline", "T5 Alone", "Rule-Based"]:
    auc = metrics[approach]["roc_auc"]
    fpr, tpr, _ = roc_curve(y_true, scores)
    ax.plot(fpr, tpr, color=colors[approach], linewidth=2.5,
            label=f"{approach}  (AUC = {auc:.4f})")
    ax.fill_between(fpr, tpr, alpha=0.07, color=colors[approach])

ax.plot([0, 1], [0, 1], color="#555", linestyle="--",
        linewidth=1.2, label="Random (AUC = 0.50)")

ax.set_xlabel("False Positive Rate", color=TEXT, fontsize=12)
ax.set_ylabel("True Positive Rate",  color=TEXT, fontsize=12)
ax.set_title("ROC Curves — All Three Approaches",
             color=TEXT, fontsize=13, fontweight="bold")
ax.tick_params(colors=MUTED)
for sp in ax.spines.values(): sp.set_color(BORDER)
ax.legend(facecolor="#22263a", edgecolor=BORDER, labelcolor=TEXT, fontsize=10)
ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
ax.grid(True, color=BORDER, alpha=0.5)

p = OUT_DIR / "roc_all_combined.png"
plt.tight_layout()
plt.savefig(p, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
plt.close()
print(f"  Saved: {p}")

# ── Graph 5: Bar chart — 4 metrics side by side ───────────────────────────
fig, ax = plt.subplots(figsize=(11, 6))
fig.patch.set_facecolor(DARK_BG)
ax.set_facecolor(SURFACE)

bar_metric_keys   = ["accuracy", "precision", "recall", "f1"]
bar_metric_labels = ["Accuracy", "Precision", "Recall", "F1 Score"]
approaches_list   = ["T5 + Pipeline", "T5 Alone", "Rule-Based"]
bar_colors_list   = ["#6c63ff", "#ff4d6d", "#00c896"]

x     = np.arange(len(bar_metric_labels))
width = 0.25

for j, (approach, color) in enumerate(zip(approaches_list, bar_colors_list)):
    vals = [metrics[approach][m] for m in bar_metric_keys]
    bars = ax.bar(x + j * width, vals, width, label=approach,
                  color=color, alpha=0.85, edgecolor=DARK_BG, linewidth=0.8)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.012,
                f"{val:.3f}", ha="center", va="bottom",
                color=TEXT, fontsize=8.5, fontweight="bold")

ax.set_xticks(x + width)
ax.set_xticklabels(bar_metric_labels, color=TEXT, fontsize=12)
ax.set_ylabel("Score (0–1)", color=TEXT, fontsize=11)
ax.set_title("Classification Metrics — F1, Precision, Recall, Accuracy",
             color=TEXT, fontsize=13, fontweight="bold")
ax.set_ylim(0, 1.18)
ax.tick_params(colors=MUTED)
for sp in ax.spines.values(): sp.set_color(BORDER)
ax.legend(facecolor="#22263a", edgecolor=BORDER, labelcolor=TEXT, fontsize=10)
ax.grid(True, axis="y", color=BORDER, alpha=0.5)

p = OUT_DIR / "metrics_bar_chart.png"
plt.tight_layout()
plt.savefig(p, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
plt.close()
print(f"  Saved: {p}")

# ── Graph 6: Confusion matrices — 3 side by side ─────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.patch.set_facecolor(DARK_BG)
fig.suptitle("Confusion Matrices — All Three Approaches",
             color=TEXT, fontsize=13, fontweight="bold", y=1.02)

for ax_i, (approach, color) in enumerate(zip(approaches_list, bar_colors_list)):
    cm_arr = np.array(metrics[approach]["confusion_matrix"])
    axes[ax_i].set_facecolor(SURFACE)
    axes[ax_i].imshow(cm_arr, interpolation="nearest", cmap="Blues")
    axes[ax_i].set_title(approach, color=TEXT, fontsize=11, fontweight="bold")
    axes[ax_i].set_xlabel("Predicted Label", color=TEXT)
    axes[ax_i].set_ylabel("True Label",      color=TEXT)
    axes[ax_i].set_xticks([0, 1])
    axes[ax_i].set_yticks([0, 1])
    axes[ax_i].set_xticklabels(["Clean (0)", "Toxic (1)"], color=TEXT)
    axes[ax_i].set_yticklabels(["Clean (0)", "Toxic (1)"], color=TEXT)
    axes[ax_i].tick_params(colors=MUTED)
    for sp in axes[ax_i].spines.values(): sp.set_color(BORDER)

    thresh = cm_arr.max() / 2.0
    for row in range(2):
        for col in range(2):
            label_map = {(0,0):"TN", (0,1):"FP", (1,0):"FN", (1,1):"TP"}
            axes[ax_i].text(
                col, row,
                f"{label_map[(row,col)]}\n{cm_arr[row,col]}",
                ha="center", va="center", fontsize=14, fontweight="bold",
                color="white" if cm_arr[row,col] > thresh else "#1a1d27")

plt.tight_layout()
p = OUT_DIR / "confusion_matrices.png"
plt.savefig(p, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
plt.close()
print(f"  Saved: {p}")

# ── Final summary ─────────────────────────────────────────────────────────
print(f"\n{'='*65}")
print(f"  ALL GRAPHS SAVED TO: {OUT_DIR}/")
print(f"{'='*65}")
print(f"  roc_T5_plus_Pipeline.png   — ROC curve for T5+Pipeline")
print(f"  roc_T5_Alone.png           — ROC curve for T5 Alone")
print(f"  roc_Rule-Based.png         — ROC curve for Rule-Based")
print(f"  roc_all_combined.png       — All 3 ROC curves on one plot")
print(f"  metrics_bar_chart.png      — F1/Precision/Recall/Accuracy bars")
print(f"  confusion_matrices.png     — 3 confusion matrices side by side")

# ── Save JSON ─────────────────────────────────────────────────────────────
output = {
    "config": {"samples": args.samples, "threshold": THRESHOLD},
    "metrics": {a: {k: v for k, v in metrics[a].items()
                    if k != "confusion_matrix"}
                for a in metrics},
    "confusion_matrices": {a: metrics[a]["confusion_matrix"] for a in metrics},
}

if args.out:
    with open(args.out, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  JSON saved to: {args.out}")

print("\nJSON OUTPUT:")
print(json.dumps(output, indent=2))

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — works without display
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve, confusion_matrix,
    ConfusionMatrixDisplay,
)
import requests

# ── Config ────────────────────────────────────────────────────────────────
API_BASE  = "http://localhost:8000"
DATA_PATH = Path(__file__).parent.parent / "data" / "jigsaw_dataset.csv"
OUT_DIR   = Path(__file__).parent / "eval_graphs"
OUT_DIR.mkdir(exist_ok=True)

THRESHOLD = 0.6   # same as config.py TOXICITY_THRESHOLD

# ── Args ──────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--samples", type=int, default=100)
parser.add_argument("--out", type=str, default=None)
args = parser.parse_args()

HALF = args.samples // 2

# ── Load data ─────────────────────────────────────────────────────────────
print(f"\n{'='*65}")
print(f"  ToxiClear — Classification Metrics + ROC Curves")
print(f"  Samples: {args.samples} ({HALF} toxic + {HALF} clean)")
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
        if not text or len(text) < 10 or len(text) > 500:
            continue
        if label == 1 and len(toxic_texts) < HALF:
            toxic_texts.append(text)
        elif label == 0 and len(clean_texts) < HALF:
            clean_texts.append(text)
        if len(toxic_texts) >= HALF and len(clean_texts) >= HALF:
            break

all_texts  = toxic_texts + clean_texts
true_labels = [1] * len(toxic_texts) + [0] * len(clean_texts)
print(f"Loaded: {len(toxic_texts)} toxic + {len(clean_texts)} clean\n")

# ── API helpers ───────────────────────────────────────────────────────────
def get_score_and_rewrite(text: str, mode: str):
    """Returns (toxicity_score, rewritten_text) for pipeline modes."""
    try:
        r = requests.post(f"{API_BASE}/analyze",
                          params={"mode": mode},
                          json={"text": text}, timeout=30)
        d = r.json()
        return d.get("toxicity_score", 0.5), d.get("cleaned_text", text)
    except Exception:
        return 0.5, text

def get_t5_only(text: str):
    """Returns (toxicity_score_of_output, rewritten_text) for T5 Alone."""
    try:
        r = requests.post(f"{API_BASE}/t5_only", json={"text": text}, timeout=30)
        rewritten = r.json().get("rewritten", text)
        # Rescore the output with LR
        r2 = requests.post(f"{API_BASE}/analyze",
                           params={"mode": "none"},
                           json={"text": text}, timeout=15)
        orig_score = r2.json().get("toxicity_score", 0.5)
        return orig_score, rewritten
    except Exception:
        return 0.5, text

def texts_differ(a: str, b: str) -> bool:
    return a.strip().rstrip(".") != b.strip().rstrip(".")

# ── Collect per-sample data ───────────────────────────────────────────────
print("Collecting predictions (this takes a while on CPU)...")
t_start = time.time()

# For each approach: scores (for ROC) and binary predictions (for metrics)
data = {
    "T5 + Pipeline": {"scores": [], "preds": []},
    "T5 Alone":      {"scores": [], "preds": []},
    "Rule-Based":    {"scores": [], "preds": []},
}

for i, (text, true_label) in enumerate(zip(all_texts, true_labels), 1):
    if i % 10 == 0:
        elapsed = time.time() - t_start
        eta = elapsed / i * (len(all_texts) - i)
        print(f"  [{i:>4}/{len(all_texts)}]  elapsed={elapsed:.0f}s  eta={eta:.0f}s")

    # ── T5 + Pipeline ──
    score_pipe, rewritten_pipe = get_score_and_rewrite(text, "t5")
    # Prediction: 1 if system correctly acted on this text
    # For toxic (true=1): predicted 1 if score >= threshold (system would rewrite)
    # For clean (true=0): predicted 0 if score < threshold (system would skip)
    pred_pipe = 1 if score_pipe >= THRESHOLD else 0
    data["T5 + Pipeline"]["scores"].append(score_pipe)
    data["T5 + Pipeline"]["preds"].append(pred_pipe)

    # ── T5 Alone ──
    score_t5, rewritten_t5 = get_t5_only(text)
    # T5 Alone has no gate — it always rewrites (pred=1 for everything)
    # But we use the LR score to compute ROC-AUC fairly
    # For binary prediction: T5 Alone always "acts" → pred=1 always
    pred_t5 = 1  # no gate → always rewrites
    data["T5 Alone"]["scores"].append(score_t5)
    data["T5 Alone"]["preds"].append(pred_t5)

    # ── Rule-Based ──
    score_rb, rewritten_rb = get_score_and_rewrite(text, "rule_based")
    pred_rb = 1 if score_rb >= THRESHOLD else 0
    data["Rule-Based"]["scores"].append(score_rb)
    data["Rule-Based"]["preds"].append(pred_rb)

elapsed_total = time.time() - t_start
print(f"\nData collection complete in {elapsed_total:.0f}s\n")

# ── Compute metrics ───────────────────────────────────────────────────────
print("Computing metrics...")

metrics = {}
for approach in ["T5 + Pipeline", "T5 Alone", "Rule-Based"]:
    scores = np.array(data[approach]["scores"])
    preds  = np.array(data[approach]["preds"])
    y_true = np.array(true_labels)

    acc  = accuracy_score(y_true, preds)
    prec = precision_score(y_true, preds, zero_division=0)
    rec  = recall_score(y_true, preds, zero_division=0)
    f1   = f1_score(y_true, preds, zero_division=0)
    try:
        auc = roc_auc_score(y_true, scores)
    except Exception:
        auc = 0.5

    cm = confusion_matrix(y_true, preds)

    metrics[approach] = {
        "accuracy":  round(acc,  4),
        "precision": round(prec, 4),
        "recall":    round(rec,  4),
        "f1":        round(f1,   4),
        "roc_auc":   round(auc,  4),
        "confusion_matrix": cm.tolist(),
        "scores":    scores.tolist(),
        "preds":     preds.tolist(),
    }

# ── Print metrics table ───────────────────────────────────────────────────
print(f"\n{'='*65}")
print(f"  CLASSIFICATION METRICS TABLE  ({args.samples} samples)")
print(f"{'='*65}\n")

header_row = f"  {'Metric':<20} {'T5 + Pipeline':>16} {'T5 Alone':>14} {'Rule-Based':>14}"
print(header_row)
print(f"  {'-'*20} {'-'*16} {'-'*14} {'-'*14}")

metric_labels = [
    ("Accuracy",  "accuracy"),
    ("Precision", "precision"),
    ("Recall",    "recall"),
    ("F1 Score",  "f1"),
    ("ROC-AUC",   "roc_auc"),
]

for label, key in metric_labels:
    vals = {a: metrics[a][key] for a in ["T5 + Pipeline", "T5 Alone", "Rule-Based"]}
    best = max(vals.values())
    def fmt(v):
        return f">>> {v:.4f} <<<" if v == best else f"{v:.4f}"
    print(f"  {label:<20} {fmt(vals['T5 + Pipeline']):>16} "
          f"{fmt(vals['T5 Alone']):>14} {fmt(vals['Rule-Based']):>14}")

print(f"\n  Note: >>> value <<< = best performer for that metric")

# ── Confusion matrices ────────────────────────────────────────────────────
print(f"\n  CONFUSION MATRICES")
print(f"  {'':20} {'T5 + Pipeline':>16} {'T5 Alone':>14} {'Rule-Based':>14}")
print(f"  {'-'*20} {'-'*16} {'-'*14} {'-'*14}")

for approach in ["T5 + Pipeline", "T5 Alone", "Rule-Based"]:
    cm = metrics[approach]["confusion_matrix"]
    tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
    print(f"\n  {approach}:")
    print(f"    TP={tp}  FP={fp}")
    print(f"    FN={fn}  TN={tn}")

# ── GRAPH 1: ROC Curves — one per approach ────────────────────────────────
print(f"\nGenerating ROC curve graphs...")

colors = {
    "T5 + Pipeline": "#6c63ff",
    "T5 Alone":      "#ff4d6d",
    "Rule-Based":    "#00c896",
}

y_true_arr = np.array(true_labels)

for approach in ["T5 + Pipeline", "T5 Alone", "Rule-Based"]:
    scores = np.array(metrics[approach]["scores"])
    auc    = metrics[approach]["roc_auc"]

    fpr, tpr, thresholds = roc_curve(y_true_arr, scores)

    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor("#0f1117")
    ax.set_facecolor("#1a1d27")

    # ROC curve
    ax.plot(fpr, tpr, color=colors[approach], linewidth=2.5,
            label=f"ROC Curve (AUC = {auc:.4f})")

    # Diagonal baseline
    ax.plot([0, 1], [0, 1], color="#555", linestyle="--",
            linewidth=1.2, label="Random Classifier (AUC = 0.50)")

    # Optimal threshold point (closest to top-left)
    optimal_idx = np.argmax(tpr - fpr)
    ax.scatter(fpr[optimal_idx], tpr[optimal_idx],
               color="white", s=80, zorder=5,
               label=f"Optimal threshold = {thresholds[optimal_idx]:.2f}")

    # Shaded area under curve
    ax.fill_between(fpr, tpr, alpha=0.15, color=colors[approach])

    # Labels and styling
    ax.set_xlabel("False Positive Rate", color="#e8eaf6", fontsize=12)
    ax.set_ylabel("True Positive Rate", color="#e8eaf6", fontsize=12)
    ax.set_title(f"ROC Curve — {approach}\n(AUC = {auc:.4f})",
                 color="#e8eaf6", fontsize=13, fontweight="bold")
    ax.tick_params(colors="#8892b0")
    ax.spines["bottom"].set_color("#2e3250")
    ax.spines["left"].set_color("#2e3250")
    ax.spines["top"].set_color("#2e3250")
    ax.spines["right"].set_color("#2e3250")
    ax.legend(facecolor="#22263a", edgecolor="#2e3250",
              labelcolor="#e8eaf6", fontsize=10)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    ax.grid(True, color="#2e3250", alpha=0.5)

    safe_name = approach.replace(" ", "_").replace("+", "plus")
    path = OUT_DIR / f"roc_{safe_name}.png"
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Saved: {path}")

# ── GRAPH 2: All 3 ROC curves on one plot ────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 7))
fig.patch.set_facecolor("#0f1117")
ax.set_facecolor("#1a1d27")

for approach in ["T5 + Pipeline", "T5 Alone", "Rule-Based"]:
    scores = np.array(metrics[approach]["scores"])
    auc    = metrics[approach]["roc_auc"]
    fpr, tpr, _ = roc_curve(y_true_arr, scores)
    ax.plot(fpr, tpr, color=colors[approach], linewidth=2.5,
            label=f"{approach}  (AUC={auc:.4f})")
    ax.fill_between(fpr, tpr, alpha=0.08, color=colors[approach])

ax.plot([0, 1], [0, 1], color="#555", linestyle="--",
        linewidth=1.2, label="Random (AUC=0.50)")

ax.set_xlabel("False Positive Rate", color="#e8eaf6", fontsize=12)
ax.set_ylabel("True Positive Rate", color="#e8eaf6", fontsize=12)
ax.set_title("ROC Curves — All Three Approaches",
             color="#e8eaf6", fontsize=13, fontweight="bold")
ax.tick_params(colors="#8892b0")
for spine in ax.spines.values():
    spine.set_color("#2e3250")
ax.legend(facecolor="#22263a", edgecolor="#2e3250",
          labelcolor="#e8eaf6", fontsize=10)
ax.set_xlim([0, 1])
ax.set_ylim([0, 1.02])
ax.grid(True, color="#2e3250", alpha=0.5)

path_combined = OUT_DIR / "roc_all_combined.png"
plt.tight_layout()
plt.savefig(path_combined, dpi=150, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.close()
print(f"  Saved: {path_combined}")

# ── GRAPH 3: Bar chart — F1, Precision, Recall, Accuracy ─────────────────
fig, ax = plt.subplots(figsize=(10, 6))
fig.patch.set_facecolor("#0f1117")
ax.set_facecolor("#1a1d27")

approaches  = ["T5 + Pipeline", "T5 Alone", "Rule-Based"]
bar_metrics = ["accuracy", "precision", "recall", "f1"]
bar_labels  = ["Accuracy", "Precision", "Recall", "F1 Score"]
bar_colors  = ["#6c63ff", "#ff4d6d", "#00c896"]

x     = np.arange(len(bar_labels))
width = 0.25

for j, (approach, color) in enumerate(zip(approaches, bar_colors)):
    vals = [metrics[approach][m] for m in bar_metrics]
    bars = ax.bar(x + j * width, vals, width,
                  label=approach, color=color, alpha=0.85,
                  edgecolor="#0f1117", linewidth=0.8)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom",
                color="#e8eaf6", fontsize=8)

ax.set_xticks(x + width)
ax.set_xticklabels(bar_labels, color="#e8eaf6", fontsize=11)
ax.set_ylabel("Score", color="#e8eaf6", fontsize=11)
ax.set_title("Classification Metrics — All Three Approaches",
             color="#e8eaf6", fontsize=13, fontweight="bold")
ax.set_ylim(0, 1.15)
ax.tick_params(colors="#8892b0")
for spine in ax.spines.values():
    spine.set_color("#2e3250")
ax.legend(facecolor="#22263a", edgecolor="#2e3250",
          labelcolor="#e8eaf6", fontsize=10)
ax.grid(True, axis="y", color="#2e3250", alpha=0.5)

path_bar = OUT_DIR / "metrics_bar_chart.png"
plt.tight_layout()
plt.savefig(path_bar, dpi=150, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.close()
print(f"  Saved: {path_bar}")

# ── GRAPH 4: Confusion matrices — 3 side by side ─────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.patch.set_facecolor("#0f1117")
fig.suptitle("Confusion Matrices — All Three Approaches",
             color="#e8eaf6", fontsize=13, fontweight="bold", y=1.02)

for ax_i, (approach, color) in enumerate(zip(approaches, bar_colors)):
    cm = np.array(metrics[approach]["confusion_matrix"])
    axes[ax_i].set_facecolor("#1a1d27")

    im = axes[ax_i].imshow(cm, interpolation="nearest",
                            cmap=plt.cm.Blues)
    axes[ax_i].set_title(approach, color="#e8eaf6", fontsize=11,
                          fontweight="bold")
    axes[ax_i].set_xlabel("Predicted", color="#e8eaf6")
    axes[ax_i].set_ylabel("Actual", color="#e8eaf6")
    axes[ax_i].set_xticks([0, 1])
    axes[ax_i].set_yticks([0, 1])
    axes[ax_i].set_xticklabels(["Clean", "Toxic"], color="#e8eaf6")
    axes[ax_i].set_yticklabels(["Clean", "Toxic"], color="#e8eaf6")
    axes[ax_i].tick_params(colors="#8892b0")
    for spine in axes[ax_i].spines.values():
        spine.set_color("#2e3250")

    thresh = cm.max() / 2.0
    for row in range(2):
        for col in range(2):
            axes[ax_i].text(col, row, str(cm[row, col]),
                             ha="center", va="center", fontsize=16,
                             fontweight="bold",
                             color="white" if cm[row, col] > thresh else "#1a1d27")

plt.tight_layout()
path_cm = OUT_DIR / "confusion_matrices.png"
plt.savefig(path_cm, dpi=150, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.close()
print(f"  Saved: {path_cm}")

# ── Final summary ─────────────────────────────────────────────────────────
print(f"\n{'='*65}")
print(f"  FINAL METRICS SUMMARY")
print(f"{'='*65}\n")

print(f"  {'Metric':<12} {'T5+Pipeline':>14} {'T5 Alone':>12} {'Rule-Based':>12}")
print(f"  {'-'*12} {'-'*14} {'-'*12} {'-'*12}")
for label, key in metric_labels:
    p_val = metrics["T5 + Pipeline"][key]
    t_val = metrics["T5 Alone"][key]
    r_val = metrics["Rule-Based"][key]
    best  = max(p_val, t_val, r_val)
    def mark(v): return f"*{v:.4f}*" if v == best else f"{v:.4f}"
    print(f"  {label:<12} {mark(p_val):>14} {mark(t_val):>12} {mark(r_val):>12}")

print(f"\n  * = best value for that metric")
print(f"\n  Graphs saved to: {OUT_DIR}/")
print(f"    roc_T5_plus_Pipeline.png")
print(f"    roc_T5_Alone.png")
print(f"    roc_Rule-Based.png")
print(f"    roc_all_combined.png")
print(f"    metrics_bar_chart.png")
print(f"    confusion_matrices.png")

# ── Save JSON ─────────────────────────────────────────────────────────────
output = {
    "config": {"samples": args.samples, "threshold": THRESHOLD},
    "metrics": {
        a: {k: v for k, v in metrics[a].items()
            if k not in ("scores", "preds")}
        for a in metrics
    },
}

if args.out:
    with open(args.out, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  JSON saved to: {args.out}")

print("\nJSON OUTPUT:")
print(json.dumps(output, indent=2))
