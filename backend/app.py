"""
app.py
------
FastAPI backend for the Explainable Toxic Text Normalization system.

Endpoints:
  POST /analyze        — full pipeline: classify + explain + rewrite
                         ?mode=t5 | rule_based | none  (ablation switch)
  POST /preprocess     — NLP pipeline only
  POST /train          — retrain classifier
  POST /rewrite        — rewrite text (?mode=t5 or ?mode=rule_based)
  GET  /health         — health check (includes t5_loaded flag)
  GET  /model/info     — model metadata
"""

import logging
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from preprocessing import preprocess
from model import ToxicityClassifier, train_model, MODEL_PATH, EXTRACTOR_PATH
from explain import Explainer
from rewrite import TextRewriter, compute_similarity
import t5_model as t5

# ---------------------------------------------------------------------------
# Configuration — all tuneable parameters imported from config.py
# ---------------------------------------------------------------------------
from config import (
    TOXICITY_THRESHOLD,
    USE_PIPELINE_AWARE_T5,
    MAX_TOXIC_WORDS,
    DEFAULT_REWRITE_MODE,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Global state
# ---------------------------------------------------------------------------

clf: ToxicityClassifier | None = None
explainer: Explainer | None = None
rewriter = TextRewriter()


def load_or_train_model():
    """Load saved model or train on demo data if not found."""
    global clf, explainer
    clf = ToxicityClassifier()
    if MODEL_PATH.exists() and EXTRACTOR_PATH.exists():
        try:
            clf.load()
            logger.info("Model loaded from disk.")
        except Exception as e:
            logger.warning(f"Failed to load model ({e}), training on demo data...")
            jigsaw_path = Path(__file__).parent.parent / "data" / "jigsaw_dataset.csv"
            clf = train_model(
                jigsaw_csv=str(jigsaw_path) if jigsaw_path.exists() else None
            )
    else:
        logger.info("No saved model found. Training on demo data...")
        jigsaw_path = Path(__file__).parent.parent / "data" / "jigsaw_dataset.csv"
        clf = train_model(
            jigsaw_csv=str(jigsaw_path) if jigsaw_path.exists() else None
        )
    explainer = Explainer(clf)


# ---------------------------------------------------------------------------
# Lifespan (startup/shutdown)
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    load_or_train_model()
    # Load T5 model (non-blocking — falls back gracefully if unavailable)
    t5.load_t5_model()
    yield
    logger.info("Shutting down.")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Explainable Toxic Text Normalization API",
    description=(
        "Classical NLP + Interpretable ML pipeline for toxicity detection, "
        "explanation, and text rewriting. Supports T5-based and rule-based rewriting."
    ),
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000, example="You are so stupid!")

class FeatureItem(BaseModel):
    feature: str
    category: str
    value: float
    weight: float
    contribution: float
    human_label: str
    direction: str

class AnalyzeResponse(BaseModel):
    # --- Core fields ---
    original: str
    toxicity_score: float
    label: str
    # Rewritten text (also stored as cleaned_text for frontend compatibility)
    cleaned_text: str
    # --- Explainability ---
    explanation: list[FeatureItem]
    summary: str
    toxic_words: list[str]
    aggressive_patterns_found: list[str]
    sentiment_summary: str
    structural_flags: list[str]
    # --- Rewriting ---
    rewrite_changes: list[str]
    rewrite_mode: str           # "t5" | "rule_based" | "none"
    t5_input: str | None        # exact string fed to T5 (None if not used)
    # --- Evaluation metric ---
    semantic_similarity: float  # cosine TF-IDF similarity: original vs rewritten

class PreprocessRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)

class TrainRequest(BaseModel):
    jigsaw_csv: str | None = None
    sample_size: int = 10000
    max_tfidf_features: int = 10000
    C: float = 1.0


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": clf is not None and clf._trained,
        "t5_loaded": t5.t5_loaded(),
    }


@app.get("/model/info")
def model_info():
    if clf is None or not clf._trained:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {
        "model_type": "LogisticRegression",
        "n_features": len(clf.feature_names_) if clf.feature_names_ else "unknown",
        "feature_groups": ["tfidf_ngrams", "linguistic", "toxicity_indicators", "structural"],
        "interpretable": True,
        "uses_transformers": False,
    }


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(
    request: AnalyzeRequest,
    mode: str = Query(
        default=DEFAULT_REWRITE_MODE,
        description=(
            "Rewriting mode for ablation studies: "
            "'t5' (neural), 'rule_based' (classical), 'none' (classify only)"
        ),
        pattern="^(t5|rule_based|none)$",
    ),
):
    """
    Full hybrid NLP pipeline:
      1. Classify toxicity (Logistic Regression + hand-crafted features)
      2. Generate explanation (feature contributions — fully interpretable)
      3. Extract toxic words from explanation (bridge to neural rewriter)
      4. Rewrite text — T5 (pipeline-aware) | rule-based | none
      5. Compute semantic similarity (meaning preservation metric)

    Ablation modes via ?mode=:
      t5         — neural rewriting with classifier hint prefix
      rule_based — classical rule/pattern/dictionary rewriting
      none       — classification + explanation only, no rewriting
    """
    if clf is None or not clf._trained:
        raise HTTPException(status_code=503, detail="Model not loaded")

    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Empty text")

    try:
        # ------------------------------------------------------------------
        # Step 1 + 2: Classify and explain
        # ------------------------------------------------------------------
        exp = explainer.explain(text, top_n=8)
        exp_dict = explainer.to_dict(exp)
        toxicity_score = exp_dict["toxicity_score"]
        is_toxic = toxicity_score >= TOXICITY_THRESHOLD

        # ------------------------------------------------------------------
        # Step 3: Extract toxic words from explanation (pipeline bridge)
        # These are the lexical features with the highest positive contribution
        # to the toxicity score — extracted from the LR explanation layer.
        # ------------------------------------------------------------------
        toxic_words: list[str] = exp_dict["toxic_words"]  # from OFFENSIVE_WORDS dict
        # Also pull high-contribution TF-IDF lexical features as supplementary hints
        tfidf_hints = [
            f["feature"].replace("tfidf:", "")
            for f in exp_dict["top_features"]
            if f["feature"].startswith("tfidf:") and f["contribution"] > 0
        ][:MAX_TOXIC_WORDS]
        # Merge: dict toxic words first (higher signal), then TF-IDF hints
        combined_toxic = list(dict.fromkeys(toxic_words + tfidf_hints))[:MAX_TOXIC_WORDS]

        # ------------------------------------------------------------------
        # [PIPELINE] log — research-grade traceability
        # ------------------------------------------------------------------
        logger.info(
            f"[PIPELINE] score={toxicity_score:.4f} | "
            f"toxic={is_toxic} | rewrite={is_toxic and mode != 'none'} | "
            f"mode={mode if is_toxic else 'none'}"
        )
        if combined_toxic:
            logger.info(f"[PIPELINE] toxic_words={combined_toxic}")

        # ------------------------------------------------------------------
        # Step 4: Rewrite (only if toxic and mode != "none")
        # ------------------------------------------------------------------
        if is_toxic and mode != "none":
            rewrite_result = rewriter.rewrite_with_pos(
                text,
                mode=mode,
                toxic_words=combined_toxic,   # pipeline-aware bridge
            )
        else:
            # Clean text or ablation mode=none — skip rewriting
            rewrite_result = {
                "original": text,
                "rewritten": text,
                "t5_input": None,
                "changes": [],
                "toxicity_reduced": False,
                "mode_used": "none",
            }

        # Log T5 input for traceability
        if rewrite_result.get("t5_input"):
            logger.info(f"[PIPELINE] t5_input={rewrite_result['t5_input']!r}")

        cleaned = rewrite_result["rewritten"]

        # ------------------------------------------------------------------
        # Step 5: Semantic similarity (meaning preservation metric)
        # ------------------------------------------------------------------
        sim = compute_similarity(text, cleaned)

        return AnalyzeResponse(
            original=text,
            toxicity_score=toxicity_score,
            label=exp_dict["label"],
            cleaned_text=cleaned,
            explanation=[FeatureItem(**f) for f in exp_dict["top_features"]],
            summary=exp_dict["summary"],
            toxic_words=exp_dict["toxic_words"],
            aggressive_patterns_found=exp_dict["aggressive_patterns_found"],
            sentiment_summary=exp_dict["sentiment_summary"],
            structural_flags=exp_dict["structural_flags"],
            rewrite_changes=rewrite_result["changes"],
            rewrite_mode=rewrite_result["mode_used"],
            t5_input=rewrite_result.get("t5_input"),
            semantic_similarity=sim,
        )

    except Exception as e:
        logger.exception("Error during analysis")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/preprocess")
def preprocess_text(request: PreprocessRequest):
    """Run only the NLP preprocessing pipeline and return structured output."""
    try:
        result = preprocess(request.text)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/train")
def train_endpoint(request: TrainRequest):
    """
    Retrain the model (useful for updating with new data).
    Provide path to Jigsaw CSV or leave empty for demo data.
    """
    global clf, explainer
    try:
        clf = train_model(
            jigsaw_csv=request.jigsaw_csv,
            sample_size=request.sample_size,
            max_tfidf_features=request.max_tfidf_features,
            C=request.C,
        )
        explainer = Explainer(clf)
        return {"status": "trained", "message": "Model retrained successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/rewrite")
def rewrite_only(
    request: AnalyzeRequest,
    mode: str = Query(
        default=DEFAULT_REWRITE_MODE,
        description="Rewriting mode: 't5' (fine-tuned T5) or 'rule_based' (classical rules)",
        pattern="^(t5|rule_based)$",
    ),
):
    """
    Rewrite text without full classification.

    Query params:
      ?mode=t5          — use fine-tuned T5 model (default)
      ?mode=rule_based  — use classical rule-based pipeline

    T5 mode falls back to rule_based automatically if the model is not loaded.
    Note: without classification, no toxic-word hints are available for T5.
    Use /analyze for the full pipeline-aware experience.
    """
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Empty text")

    result = rewriter.rewrite_with_pos(text, mode=mode)
    result["semantic_similarity"] = compute_similarity(result["original"], result["rewritten"])
    return result


@app.post("/t5_only")
def t5_only_rewrite(request: AnalyzeRequest):
    """
    ABLATION ENDPOINT — T5 with NO NLP pipeline whatsoever.

    Bypasses:
      ✗ No Logistic Regression classifier
      ✗ No toxicity gate (rewrites everything regardless of score)
      ✗ No feature extraction
      ✗ No toxic word hints ([TOXIC=...] prefix NOT added)
      ✗ No explainability

    Input goes directly to T5 with plain prefix: "detoxify: <text>"
    This is what the system would look like WITHOUT the NLP pipeline.
    Used to demonstrate the value of the NLP pipeline in ablation studies.
    """
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Empty text")

    if not t5.t5_loaded():
        raise HTTPException(status_code=503, detail="T5 model not loaded")

    # Plain T5 — no pipeline, no hints, no gate, no classification
    plain_input = f"detoxify: {text}"
    rewritten = t5.rewrite_with_t5(text)   # uses plain prefix, no toxic_words
    sim = compute_similarity(text, rewritten)

    logger.info(f"[T5_ONLY] No NLP pipeline | input={plain_input!r} | output={rewritten!r}")

    return {
        "original":           text,
        "rewritten":          rewritten,
        "t5_input":           plain_input,
        "semantic_similarity": sim,
        "mode_used":          "t5_only",
        "nlp_pipeline_used":  False,
        "toxicity_score":     None,   # not computed — no classifier
        "toxic_words":        None,   # not extracted — no NLP pipeline
        "explanation":        None,   # not available — no LR
        "note": (
            "This endpoint bypasses the entire NLP pipeline. "
            "T5 receives raw text with no toxic-word hints, no gate, no explainability. "
            "Compare with /analyze?mode=t5 to see the pipeline's contribution."
        ),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
