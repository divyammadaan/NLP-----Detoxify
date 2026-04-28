"""
t5_model.py
-----------
T5-based text detoxification module.

Loads a fine-tuned T5 model from local path and uses it to rewrite
toxic text into neutral form.

Model path: backend/models/t5-detox-finetuned/
Expected files: config.json, model.safetensors, tokenizer.json,
                tokenizer_config.json, generation_config.json

Public API:
    load_t5_model()                          → bool  (call once at startup)
    t5_loaded()                              → bool
    rewrite_with_t5(text)                    → str   (plain detoxify prefix)
    rewrite_with_t5_aware(text, toxic_words) → dict  (pipeline-aware prefix)
    build_t5_input(text, toxic_words)        → str   (input string, exported for logging)
"""

import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model path
# ---------------------------------------------------------------------------

T5_MODEL_DIR = Path(__file__).parent / "models" / "t5-detox-finetuned"

# ---------------------------------------------------------------------------
# Singleton state — loaded once at startup, reused for every request
# ---------------------------------------------------------------------------

_tokenizer = None
_model = None
_t5_available = False   # set to True only after successful load


def load_t5_model() -> bool:
    """
    Load T5 tokenizer and model from local directory.
    Called once during FastAPI startup via lifespan.

    Returns True if loaded successfully, False otherwise.
    """
    global _tokenizer, _model, _t5_available

    if _t5_available:
        return True  # already loaded

    if not T5_MODEL_DIR.exists():
        logger.warning(
            f"T5 model directory not found: {T5_MODEL_DIR}. "
            "Falling back to rule-based rewriting."
        )
        return False

    try:
        # Import here so the rest of the app works even if transformers
        # is not installed (graceful degradation).
        from transformers import T5ForConditionalGeneration, T5Tokenizer

        logger.info(f"Loading T5 tokenizer from {T5_MODEL_DIR} ...")
        _tokenizer = T5Tokenizer.from_pretrained(str(T5_MODEL_DIR))

        logger.info(f"Loading T5 model from {T5_MODEL_DIR} ...")
        _model = T5ForConditionalGeneration.from_pretrained(str(T5_MODEL_DIR))

        # CPU inference — no .cuda() call
        _model.eval()

        _t5_available = True
        logger.info("T5 model loaded successfully (CPU mode).")
        return True

    except ImportError:
        logger.warning(
            "transformers library not installed. "
            "Run: pip install transformers sentencepiece. "
            "Falling back to rule-based rewriting."
        )
        return False

    except Exception as e:
        logger.error(f"Failed to load T5 model: {e}")
        return False


def t5_loaded() -> bool:
    """Return True if the T5 model is ready for inference."""
    return _t5_available


def rewrite_with_t5(text: str) -> str:
    """
    Rewrite toxic text using the fine-tuned T5 model (plain prefix).

    Input format: "detoxify: <text>"

    Use rewrite_with_t5_aware() instead when toxic words are available
    from the classifier — it produces higher-quality outputs.

    Returns the original text unchanged if inference fails.
    """
    if not _t5_available or _tokenizer is None or _model is None:
        raise RuntimeError("T5 model is not loaded. Call load_t5_model() first.")

    # Import config here to avoid circular imports at module load time
    from config import (T5_NUM_BEAMS, T5_MAX_LENGTH, T5_MAX_INPUT_LENGTH,
                        T5_NO_REPEAT_NGRAM_SIZE, T5_REPETITION_PENALTY,
                        T5_PLAIN_PREFIX)

    try:
        import torch

        input_text = T5_PLAIN_PREFIX + text.strip()
        return _run_generation(input_text, T5_NUM_BEAMS, T5_MAX_LENGTH,
                               T5_MAX_INPUT_LENGTH, T5_NO_REPEAT_NGRAM_SIZE,
                               T5_REPETITION_PENALTY)

    except Exception as e:
        logger.error(f"T5 inference failed: {e}")
        return text


# ---------------------------------------------------------------------------
# Pipeline-aware input construction
# ---------------------------------------------------------------------------

def build_t5_input(text: str, toxic_words: Optional[list[str]] = None) -> str:
    """
    Construct the T5 input string.

    Two prompt styles controlled by USE_STRONG_PROMPT in config.py:

    Strong prompt (USE_STRONG_PROMPT=True):
        With toxic words:
            "rewrite politely and remove offensive language: remove these
             offensive words: word1, word2. <text>"
        Without toxic words:
            "rewrite politely and remove offensive language: <text>"

    Compact prompt (USE_STRONG_PROMPT=False):
        With toxic words:
            "detoxify: [TOXIC=word1,word2] <text>"
        Without toxic words:
            "detoxify: <text>"

    Parameters
    ----------
    text : str
        The original toxic text.
    toxic_words : list[str] | None
        Top toxic words extracted from the classifier explanation.

    Returns
    -------
    str — the fully constructed T5 input string.
    """
    from config import (MAX_TOXIC_WORDS, USE_STRONG_PROMPT,
                        T5_PLAIN_PREFIX, T5_STRONG_PREFIX)

    # Sanitise toxic words
    cleaned_words = []
    if toxic_words:
        cleaned_words = [w.strip().lower() for w in toxic_words
                         if w.strip()][:MAX_TOXIC_WORDS]

    if USE_STRONG_PROMPT:
        # Natural-language instruction — more explicit for the model
        if cleaned_words:
            word_list = ", ".join(cleaned_words)
            return (f"{T5_STRONG_PREFIX}"
                    f"remove these offensive words: {word_list}. "
                    f"{text.strip()}")
        else:
            return f"{T5_STRONG_PREFIX}{text.strip()}"
    else:
        # Original compact prefix
        if cleaned_words:
            hint = ",".join(cleaned_words)
            return f"{T5_PLAIN_PREFIX}[TOXIC={hint}] {text.strip()}"
        else:
            return f"{T5_PLAIN_PREFIX}{text.strip()}"


def rewrite_with_t5_aware(
    text: str,
    toxic_words: Optional[list[str]] = None,
) -> dict:
    """
    Pipeline-aware T5 rewriting.

    Constructs the input using build_t5_input() so the classifier's
    toxic-word signal is passed directly into the T5 generation step.

    Parameters
    ----------
    text : str
        Original toxic text.
    toxic_words : list[str] | None
        Toxic words from the classifier explanation (used as hint prefix).

    Returns
    -------
    dict with keys:
        rewritten  : str   — detoxified output
        t5_input   : str   — the exact string fed to T5 (for logging/response)
        mode_used  : str   — always "t5"
    """
    if not _t5_available or _tokenizer is None or _model is None:
        raise RuntimeError("T5 model is not loaded. Call load_t5_model() first.")

    from config import (USE_PIPELINE_AWARE_T5, T5_NUM_BEAMS, T5_MAX_LENGTH,
                        T5_MAX_INPUT_LENGTH, T5_NO_REPEAT_NGRAM_SIZE,
                        T5_REPETITION_PENALTY)

    try:
        import torch

        # Build input — respect the USE_PIPELINE_AWARE_T5 config flag
        words_to_use = toxic_words if USE_PIPELINE_AWARE_T5 else None
        t5_input = build_t5_input(text, words_to_use)

        rewritten = _run_generation(
            t5_input, T5_NUM_BEAMS, T5_MAX_LENGTH,
            T5_MAX_INPUT_LENGTH, T5_NO_REPEAT_NGRAM_SIZE,
            T5_REPETITION_PENALTY,
        )

        return {
            "rewritten": rewritten,
            "t5_input": t5_input,
            "mode_used": "t5",
        }

    except Exception as e:
        logger.error(f"T5 pipeline-aware inference failed: {e}")
        raise  # let caller handle fallback


# ---------------------------------------------------------------------------
# Shared generation helper (DRY)
# ---------------------------------------------------------------------------

def _run_generation(
    input_text: str,
    num_beams: int,
    max_length: int,
    max_input_length: int,
    no_repeat_ngram_size: int,
    repetition_penalty: float = 1.0,
) -> str:
    """
    Tokenise input_text, run beam-search generation, decode and return output.
    Runs on CPU with torch.no_grad() — safe for concurrent requests.
    """
    import torch

    inputs = _tokenizer(
        input_text,
        return_tensors="pt",
        max_length=max_input_length,
        truncation=True,
        padding=False,
    )

    with torch.no_grad():
        output_ids = _model.generate(
            inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
            num_beams=num_beams,
            max_length=max_length,
            early_stopping=True,
            no_repeat_ngram_size=no_repeat_ngram_size,
            repetition_penalty=repetition_penalty,
        )

    return _tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
