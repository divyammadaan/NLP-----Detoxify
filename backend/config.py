"""
config.py
---------
Central configuration for the ToxiClear pipeline.

All tuneable parameters live here so ablation studies and experiments
can be run by changing a single file — no hunting through endpoint code.

Ablation axes:
  - TOXICITY_THRESHOLD   : sensitivity of the classifier gate
  - USE_PIPELINE_AWARE_T5: whether toxic-word hints are injected into T5 input
  - MAX_TOXIC_WORDS      : how many hint words are passed to T5
  - DEFAULT_REWRITE_MODE : default rewriting strategy for /analyze
"""

# ---------------------------------------------------------------------------
# Classification gate
# ---------------------------------------------------------------------------

# Minimum toxicity score (0–1) required to trigger rewriting.
# Texts scoring below this are returned unchanged.
# Ablation: try 0.4, 0.5, 0.6, 0.7 to study precision/recall trade-off.
TOXICITY_THRESHOLD: float = 0.6

# ---------------------------------------------------------------------------
# Pipeline-aware T5 input
# ---------------------------------------------------------------------------

# When True, the top toxic words extracted by the classifier are injected
# into the T5 prompt as: "detoxify: [TOXIC=word1,word2] <text>"
# This bridges the classical NLP explanation layer with the neural rewriter.
# Ablation: set False to compare plain "detoxify: <text>" baseline.
USE_PIPELINE_AWARE_T5: bool = True

# Maximum number of toxic words to include in the T5 hint prefix.
# More words = richer signal but longer input; 3–5 is the sweet spot.
MAX_TOXIC_WORDS: int = 5

# ---------------------------------------------------------------------------
# Rewriting mode
# ---------------------------------------------------------------------------

# Default rewriting strategy used by /analyze when no ?mode= param is given.
# Options: "t5" | "rule_based" | "none"
DEFAULT_REWRITE_MODE: str = "t5"

# ---------------------------------------------------------------------------
# T5 generation parameters
# ---------------------------------------------------------------------------

# Beam search width — higher = better quality, slower inference.
T5_NUM_BEAMS: int = 4

# Hard cap on generated token count.
T5_MAX_LENGTH: int = 128

# Maximum input token length (including the "detoxify: [TOXIC=...] " prefix).
T5_MAX_INPUT_LENGTH: int = 256

# Prevents the model from repeating the same n-gram in output.
T5_NO_REPEAT_NGRAM_SIZE: int = 3
