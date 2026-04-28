# Detoxify-Web — Real-Time Toxic Text Detection and Neutralization

An explainable hybrid NLP system that detects toxic text, explains why it is toxic, and rewrites it into a neutral form using a pipeline-aware fine-tuned T5 model — deployed as a Chrome Extension for real-time usage.

---

## What It Does

- Detects toxic text using an interpretable **Logistic Regression** classifier
- Explains predictions via **feature contribution scores** (value × weight)
- Rewrites toxic text using a **fine-tuned T5 model** guided by toxic word hints from the classifier
- Falls back to a **rule-based engine** (ParaDetox mappings, regex, dictionary replacement)
- Runs as a **Chrome Extension** for real-time content moderation in the browser

---

## Three Approaches (Ablation Study)

| Approach | Description |
|---|---|
| **T5 + Pipeline** | Fine-tuned T5 with toxic word hints from the LR classifier (main system) |
| **T5 Alone** | Fine-tuned T5 with no pipeline guidance — rewrites everything blindly |
| **Rule-Based** | Classical regex, ParaDetox phrase mappings, word dictionary replacement |

---

## Model Performance

### Classification Metrics (200 samples, threshold = 0.6)

| Metric | T5 + Pipeline | Rule-Based | T5 Alone |
|---|---|---|---|
| Accuracy | 0.9100 | 0.9100 | 0.5000 |
| Precision | 0.9457 | 0.9457 | 0.5000 |
| Recall | 0.8700 | 0.8700 | 1.0000 |
| F1 Score | 0.9062 | 0.9062 | 0.6667 |
| ROC-AUC | 0.9697 | 0.9697 | 0.9697 |

### Rewriting Quality Metrics (30 samples)

| Metric | T5 + Pipeline | Rule-Based | T5 Alone |
|---|---|---|---|
| F1 Score | 0.7500 | 0.7234 | 0.6667 |
| Toxic Detox Rate | 0.2000 | 0.1333 | 0.0000 |
| Clean Preserve Rate | 1.0000 | 1.0000 | 1.0000 |
| Avg Output Score | 0.4945 | 0.4873 | 0.5167 |

---

## Tech Stack

- **Backend:** FastAPI, Python 3.11
- **ML:** Scikit-learn (Logistic Regression, TF-IDF, MaxAbsScaler)
- **NLP:** spaCy, NLTK (VADER), TF-IDF n-grams
- **Neural Rewriting:** Fine-tuned T5-small (Hugging Face Transformers)
- **Frontend:** HTML, CSS, JavaScript
- **Extension:** Chrome Manifest V3

---

## Project Structure

```
backend/
  app.py                    # FastAPI backend
  model.py                  # Logistic Regression classifier
  features.py               # Feature extraction (TF-IDF + linguistic)
  preprocessing.py          # spaCy + VADER NLP pipeline
  explain.py                # Feature contribution explainer
  rewrite.py                # Hybrid rewriting engine
  t5_model.py               # Fine-tuned T5 rewriting
  config.py                 # Thresholds and ablation config
  train_model.py            # Training script
  classification_metrics.py # Classification evaluation (all 3 approaches)
  rewrite_metrics.py        # Rewriting quality evaluation
  evaluate_pipeline.py      # Full pipeline evaluation
  eval_graphs/              # ROC curves, confusion matrices, bar charts
  models/                   # Saved model files (pkl + T5 checkpoint)

frontend/
  index.html / script.js / style.css

extension/
  manifest.json / content.js / background.js / popup.html / popup.js

data/
  jigsaw_dataset.csv        # Training data (download separately)
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/analyze?mode=t5` | Full pipeline: classify + explain + rewrite |
| POST | `/analyze?mode=rule_based` | Full pipeline with rule-based rewriting |
| POST | `/analyze?mode=none` | Classify + explain only, no rewriting |
| POST | `/rewrite` | Rewrite only (no classification) |
| POST | `/t5_only` | T5 ablation — no pipeline, no hints |
| POST | `/train` | Retrain the classifier |
| GET | `/health` | Health check (model + T5 status) |

---

## How to Run

**1. Install dependencies**
```bash
python setup.py
```

**2. Train the model**
```bash
cd backend
python train_model.py ../data/jigsaw_dataset.csv
```

**3. Start the backend**
```bash
uvicorn app:app --reload --port 8000
```

**4. Start the frontend**
```bash
cd ../frontend
python -m http.server 3000
```

**5. Load Chrome Extension**
```
chrome://extensions → Enable Developer Mode → Load unpacked → select extension/
```

---

## Evaluation

Run classification metrics across all 3 approaches:
```bash
python classification_metrics.py --samples 200 --out metrics_report.json
```

Run rewriting quality metrics:
```bash
python rewrite_metrics.py --samples 30 --out rewrite_metrics.json
```

Graphs are saved to `backend/eval_graphs/`.

---

## Dataset

The system is trained on the [Jigsaw Toxic Comment Classification Dataset](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge). Download `train.csv`, rename it to `jigsaw_dataset.csv`, and place it in the `data/` folder.

---

## License

MIT License
