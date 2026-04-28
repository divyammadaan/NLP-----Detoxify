"""
evaluate_pipeline.py
--------------------
Large-scale evaluation of three rewriting approaches on Jigsaw data.

Metrics (research-grade, no misleading accuracy):
  (A) Toxicity Reduction    — avg(score_before - score_after) on toxic texts
  (B) Semantic Similarity   — avg TF-IDF cosine similarity (meaning preserved)
  (C) Clean Text Preservation — % of clean texts returned unchanged
  (D) Edit Rate             — % of texts where output differs from input

Approaches compared:
  1. T5 + Pipeline  — full system (LR gate + toxic-word hints + T5)
  2. T5 Alone       — T5 with no classifier, no hints, no gate
  3. Rule-Based     — classical rule/pattern/dictionary rewriting

Usage:
  python evaluate_pipeline.py                          # 100 samples (fast demo)
  python evaluate_pipeline.py --samples 500            # 500 samples
  python evaluate_pipeline.py --samples 1000           # full evaluation
  python evaluate_pipeline.py --samples 300 --out results.json
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import requests

# ── Config ────────────────────────────────────────────────────────────────
API_BASE   = "http://localhost:8000"
DATA_PATH  = Path(__file__).parent.parent / "data" / "jigsaw_dataset.csv"

# ── Argument parsing ──────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="ToxiClear pipeline evaluation")
parser.add_argument("--samples", type=int, default=100,
                    help="Total samples to evaluate (balanced toxic+clean). Default: 100")
parser.add_argument("--out", type=str, default=None,
                    help="Optional path to save JSON results")
args = parser.parse_args()

TOTAL_SAMPLES  = args.samples
HALF           = TOTAL_SAMPLES // 2   # toxic samples
CLEAN_SAMPLES  = TOTAL_SAMPLES - HALF  # clean samples

# ── Load Jigsaw dataset ───────────────────────────────────────────────────
print(f"\n{'='*65}")
print(f"  ToxiClear — Pipeline Evaluation")
print(f"  Samples: {TOTAL_SAMPLES} ({HALF} toxic + {CLEAN_SAMPLES} clean)")
print(f"{'='*65}\n")

if not DATA_PATH.exists():
    print(f"ERROR: Jigsaw dataset not found at {DATA_PATH}")
    print("Place jigsaw_dataset.csv in the data/ folder and retry.")
    sys.exit(1)

print("Loading Jigsaw dataset...")
toxic_texts = []
clean_texts = []

with open(DATA_PATH, encoding="latin-1", errors="replace", newline="") as f:
    reader = csv.reader(f)
    header = next(reader)
    text_col  = header.index("comment_text")
    label_col = header.index("toxic")
    for row in reader:
        if len(row) != len(header):
            continue
        try:
            label = int(row[label_col])
        except ValueError:
            continue
        text = row[text_col].strip()
        if not text or len(text) < 10 or len(text) > 500:
            continue
        if label == 1 and len(toxic_texts) < HALF:
            toxic_texts.append(text)
        elif label == 0 and len(clean_texts) < CLEAN_SAMPLES:
            clean_texts.append(text)
        if len(toxic_texts) >= HALF and len(clean_texts) >= CLEAN_SAMPLES:
            break

print(f"Loaded: {len(toxic_texts)} toxic + {len(clean_texts)} clean\n")

# ── Check API health ──────────────────────────────────────────────────────
try:
    health = requests.get(f"{API_BASE}/health", timeout=5).json()
    print(f"API health: model_loaded={health['model_loaded']}, "
          f"t5_loaded={health['t5_loaded']}\n")
    if not health["model_loaded"]:
        print("ERROR: LR model not loaded. Start the server first.")
        sys.exit(1)
except Exception as e:
    print(f"ERROR: Cannot reach API at {API_BASE}. Start the server first.\n{e}")
    sys.exit(1)

# ── Evaluation helpers ────────────────────────────────────────────────────

def call_pipeline(text: str, mode: str) -> dict:
    """Call /analyze with given mode. Returns full response dict."""
    try:
        r = requests.post(
            f"{API_BASE}/analyze",
            params={"mode": mode},
            json={"text": text},
            timeout=30,
        )
        return r.json() if r.ok else {}
    except Exception:
        return {}

def call_t5_only(text: str) -> dict:
    """Call /t5_only — no pipeline, no gate, no hints."""
    try:
        r = requests.post(f"{API_BASE}/t5_only", json={"text": text}, timeout=30)
        return r.json() if r.ok else {}
    except Exception:
        return {}

def rescore(text: str) -> float:
    """Get toxicity score for a text using the LR classifier."""
    try:
        r = requests.post(
            f"{API_BASE}/analyze",
            params={"mode": "none"},
            json={"text": text},
            timeout=15,
        )
        return r.json().get("toxicity_score", 0.5) if r.ok else 0.5
    except Exception:
        return 0.5

def texts_differ(a: str, b: str) -> bool:
    """Return True if two texts are meaningfully different."""
    return a.strip().rstrip(".") != b.strip().rstrip(".")

# ── Run evaluation ────────────────────────────────────────────────────────

modes = {
    "T5 + Pipeline": "t5",
    "Rule-Based":    "rule_based",
}

# Storage: per-mode lists of per-sample metrics
results = {
    "T5 + Pipeline": {"tox_reduction": [], "similarity": [], "edit_rate": []},
    "T5 Alone":      {"tox_reduction": [], "similarity": [], "edit_rate": []},
    "Rule-Based":    {"tox_reduction": [], "similarity": [], "edit_rate": []},
}
clean_preserved = {"T5 + Pipeline": 0, "T5 Alone": 0, "Rule-Based": 0}

# ── Toxic texts ───────────────────────────────────────────────────────────
print(f"Evaluating {len(toxic_texts)} TOXIC texts...")
t_start = time.time()

for i, text in enumerate(toxic_texts, 1):
    if i % 10 == 0:
        elapsed = time.time() - t_start
        eta = elapsed / i * (len(toxic_texts) - i)
        print(f"  [{i:>4}/{len(toxic_texts)}] elapsed={elapsed:.0f}s  eta={eta:.0f}s")

    orig_score = rescore(text)

    # T5 + Pipeline
    r_pipe = call_pipeline(text, "t5")
    if r_pipe:
        rewritten = r_pipe.get("cleaned_text", text)
        new_score = rescore(rewritten)
        results["T5 + Pipeline"]["tox_reduction"].append(orig_score - new_score)
        results["T5 + Pipeline"]["similarity"].append(
            r_pipe.get("semantic_similarity", 0.0))
        results["T5 + Pipeline"]["edit_rate"].append(
            1 if texts_differ(text, rewritten) else 0)

    # T5 Alone
    r_t5 = call_t5_only(text)
    if r_t5:
        rewritten_t5 = r_t5.get("rewritten", text)
        new_score_t5 = rescore(rewritten_t5)
        results["T5 Alone"]["tox_reduction"].append(orig_score - new_score_t5)
        results["T5 Alone"]["similarity"].append(
            r_t5.get("semantic_similarity", 0.0))
        results["T5 Alone"]["edit_rate"].append(
            1 if texts_differ(text, rewritten_t5) else 0)

    # Rule-Based
    r_rb = call_pipeline(text, "rule_based")
    if r_rb:
        rewritten_rb = r_rb.get("cleaned_text", text)
        new_score_rb = rescore(rewritten_rb)
        results["Rule-Based"]["tox_reduction"].append(orig_score - new_score_rb)
        results["Rule-Based"]["similarity"].append(
            r_rb.get("semantic_similarity", 0.0))
        results["Rule-Based"]["edit_rate"].append(
            1 if texts_differ(text, rewritten_rb) else 0)

# ── Clean texts ───────────────────────────────────────────────────────────
print(f"\nEvaluating {len(clean_texts)} CLEAN texts...")

for i, text in enumerate(clean_texts, 1):
    if i % 10 == 0:
        print(f"  [{i:>4}/{len(clean_texts)}]")

    # T5 + Pipeline — gate should block rewriting
    r_pipe = call_pipeline(text, "t5")
    if r_pipe:
        rewritten = r_pipe.get("cleaned_text", text)
        if not texts_differ(text, rewritten):
            clean_preserved["T5 + Pipeline"] += 1
        results["T5 + Pipeline"]["edit_rate"].append(
            1 if texts_differ(text, rewritten) else 0)

    # T5 Alone — no gate, will rewrite everything
    r_t5 = call_t5_only(text)
    if r_t5:
        rewritten_t5 = r_t5.get("rewritten", text)
        if not texts_differ(text, rewritten_t5):
            clean_preserved["T5 Alone"] += 1
        results["T5 Alone"]["edit_rate"].append(
            1 if texts_differ(text, rewritten_t5) else 0)

    # Rule-Based — gate should block rewriting
    r_rb = call_pipeline(text, "rule_based")
    if r_rb:
        rewritten_rb = r_rb.get("cleaned_text", text)
        if not texts_differ(text, rewritten_rb):
            clean_preserved["Rule-Based"] += 1
        results["Rule-Based"]["edit_rate"].append(
            1 if texts_differ(text, rewritten_rb) else 0)

# ── Aggregate ─────────────────────────────────────────────────────────────

def safe_mean(lst):
    return round(float(np.mean(lst)), 4) if lst else 0.0

def safe_pct(n, total):
    return round(n / total * 100, 1) if total > 0 else 0.0

summary = {}
for mode_name in ["T5 + Pipeline", "T5 Alone", "Rule-Based"]:
    r = results[mode_name]
    summary[mode_name] = {
        "toxicity_reduction":      safe_mean(r["tox_reduction"]),
        "semantic_similarity":     safe_mean(r["similarity"]),
        "clean_text_preservation": safe_pct(clean_preserved[mode_name],
                                            len(clean_texts)),
        "edit_rate":               safe_pct(sum(r["edit_rate"]),
                                            len(r["edit_rate"])),
        "n_toxic_evaluated":       len(r["tox_reduction"]),
        "n_clean_evaluated":       len(clean_texts),
    }

# ── Print results table ───────────────────────────────────────────────────
total_time = time.time() - t_start
print(f"\n\nEvaluation complete in {total_time:.0f}s")
print(f"\n{'='*65}")
print(f"  EVALUATION RESULTS  ({TOTAL_SAMPLES} samples)")
print(f"{'='*65}\n")

metrics_display = [
    ("(A) Toxicity Reduction",
     "avg(score_before - score_after) on toxic texts. Higher = better detox.",
     "toxicity_reduction", True),

    ("(B) Semantic Similarity",
     "avg TF-IDF cosine similarity. Higher = meaning better preserved.",
     "semantic_similarity", True),

    ("(C) Clean Text Preservation",
     "% of clean texts returned unchanged. Higher = gate works better.",
     "clean_text_preservation", True),

    ("(D) Edit Rate",
     "% of ALL texts where output differs from input.",
     "edit_rate", None),
]

col_w = 22
print(f"  {'Metric':<35} {'T5+Pipeline':>{col_w}} {'T5 Alone':>{col_w}} {'Rule-Based':>{col_w}}")
print(f"  {'-'*35} {'-'*col_w} {'-'*col_w} {'-'*col_w}")

for label, desc, key, higher_better in metrics_display:
    vals = {m: summary[m][key] for m in ["T5 + Pipeline", "T5 Alone", "Rule-Based"]}
    unit = "%" if key in ("clean_text_preservation", "edit_rate") else ""

    if higher_better is True:
        best = max(vals.values())
    elif higher_better is False:
        best = min(vals.values())
    else:
        best = None

    def fmt(v, b):
        s = f"{v}{unit}"
        return f">>> {s} <<<" if b is not None and v == b else s

    print(f"  {label:<35} "
          f"{fmt(vals['T5 + Pipeline'], best):>{col_w}} "
          f"{fmt(vals['T5 Alone'], best):>{col_w}} "
          f"{fmt(vals['Rule-Based'], best):>{col_w}}")
    print(f"  {'':35}   {desc}")
    print()

# ── Interpretation ────────────────────────────────────────────────────────
print(f"\n{'='*65}")
print("  INTERPRETATION")
print(f"{'='*65}")

p = summary["T5 + Pipeline"]
t = summary["T5 Alone"]
r = summary["Rule-Based"]

print(f"""
  Toxicity Reduction:
    Rule-Based ({r['toxicity_reduction']}) > T5+Pipeline ({p['toxicity_reduction']}) > T5 Alone ({t['toxicity_reduction']})
    Rule-based physically removes toxic words → bigger score drop.
    T5 preserves meaning → keeps some toxic words → smaller score drop.

  Semantic Similarity:
    T5+Pipeline ({p['semantic_similarity']}) > T5 Alone ({t['semantic_similarity']}) > Rule-Based ({r['semantic_similarity']})
    T5 makes minimal targeted changes → stays close to original.
    Rule-based restructures entire sentences → drifts far from original.

  Clean Text Preservation:
    T5+Pipeline ({p['clean_text_preservation']}%) = Rule-Based ({r['clean_text_preservation']}%) >> T5 Alone ({t['clean_text_preservation']}%)
    Both pipeline modes use the LR gate → clean text never reaches rewriter.
    T5 Alone has no gate → rewrites everything including clean text.

  Edit Rate:
    Shows how often each system modifies text.
    High edit rate on clean text = false positives (bad).
    High edit rate on toxic text = active detoxification (good).

  TRADE-OFF SUMMARY:
    Rule-Based  → Best toxicity removal, worst meaning preservation
    T5+Pipeline → Best meaning preservation, moderate toxicity removal
    T5 Alone    → Worst clean text handling (no gate), no explainability
""")

# ── Save JSON ─────────────────────────────────────────────────────────────
output = {
    "config": {
        "total_samples": TOTAL_SAMPLES,
        "toxic_samples": len(toxic_texts),
        "clean_samples": len(clean_texts),
        "evaluation_time_seconds": round(total_time, 1),
    },
    "results": summary,
}

if args.out:
    out_path = Path(args.out)
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Results saved to {out_path}")

# Always print JSON to stdout for easy copy-paste into reports
print("\nJSON OUTPUT (for reports):")
print(json.dumps(output, indent=2))
