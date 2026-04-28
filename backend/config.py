"""
config.py
---------
Central configuration for the ToxiClear pipeline.

All tuneable parameters live here so ablation studies and experiments
can be run by changing a single file — no hunting through endpoint code.

Ablation axes:
  - TOXICITY_THRESHOLD   : sensitivity of the classifier gate
  - USE_PIPELINE_AWARE_T5: whether toxic-word hints are injected into T5 input
  - USE_STRONG_PROMPT    : use stronger instruction prefix vs plain "detoxify:"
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
# into the T5 prompt as a natural-language hint.
# Ablation: set False to compare plain prefix baseline.
USE_PIPELINE_AWARE_T5: bool = True

# Maximum number of toxic words to include in the T5 hint prefix.
# More words = richer signal but longer input; 3–5 is the sweet spot.
MAX_TOXIC_WORDS: int = 5

# ---------------------------------------------------------------------------
# T5 prompt style
# ---------------------------------------------------------------------------

# When True, uses a stronger, more explicit instruction prefix:
#   "rewrite politely and remove offensive language: remove these offensive
#    words: word1, word2. <text>"
# When False, uses the original compact prefix:
#   "detoxify: [TOXIC=word1,word2] <text>"
# NOTE: The T5 model was fine-tuned on "detoxify: " prefix.
# USE_STRONG_PROMPT=True will only work if the model was trained on that format.
# Keep False unless you retrain the model on the new prefix.
USE_STRONG_PROMPT: bool = False

# Plain prefix used when USE_STRONG_PROMPT=False and no toxic words available.
T5_PLAIN_PREFIX: str = "detoxify: "

# Strong prefix used when USE_STRONG_PROMPT=True.
T5_STRONG_PREFIX: str = "rewrite politely and remove offensive language: "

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
T5_NUM_BEAMS: int = 5

# Hard cap on generated token count.
T5_MAX_LENGTH: int = 128

# Maximum input token length (including the prompt prefix).
T5_MAX_INPUT_LENGTH: int = 256

# Prevents the model from repeating the same n-gram in output.
T5_NO_REPEAT_NGRAM_SIZE: int = 3

# Penalises repeated tokens — values > 1.0 discourage repetition.
# 1.0 = no penalty (original behaviour), 1.2–1.5 = moderate penalty.
T5_REPETITION_PENALTY: float = 1.3
