# ToxiClear — Complete Project Prompt for ChatGPT

---

## PROJECT OVERVIEW

I have built a project called **ToxiClear** (also called "Detoxify Web — Chrome Add-on to Rewrite Hate Speech"). It is a hybrid, explainable NLP system that:

1. **Detects** toxic/hate speech using classical ML (Logistic Regression)
2. **Explains** WHY the text is toxic using feature contributions
3. **Rewrites** toxic text into neutral language using two approaches:
   - Fine-tuned T5 neural model (primary)
   - Rule-based classical NLP engine (fallback + ablation)
4. **Deploys** as a FastAPI backend + HTML/CSS/JS frontend + Chrome Extension

**Core Philosophy:** No black-box models for detection/explanation. Everything is interpretable. T5 is only used for rewriting, not detection.

---

## TECH STACK

| Component | Technology | Why |
|---|---|---|
| Backend API | FastAPI (Python 3.12) | Fast, async, auto-docs |
| Classifier | Logistic Regression (sklearn) | Fully interpretable weights |
| NLP Pipeline | spaCy (en_core_web_sm) + NLTK | Classical, no GPU |
| Features | TF-IDF + hand-crafted dense features | Explainable |
| Neural Rewriter | Fine-tuned T5 (HuggingFace) | High quality rewriting |
| Rule Rewriter | ParaDetox mappings + regex + dict | Explainable fallback |
| Frontend | Vanilla HTML/CSS/JS | No framework |
| Extension | Chrome Manifest V3 | Real-time browser use |
| Training Data | Jigsaw Toxic Comment Dataset (Kaggle) | 158,888 real comments |
| Rewrite Data | ParaDetox dataset (pattern extraction only) | Toxic→neutral pairs |

---

## DATASET

### Jigsaw Toxic Comment Classification Dataset
- Source: Kaggle / Google Jigsaw
- Size: 158,888 Wikipedia comments
- Columns: `comment_text`, `toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`
- Label used: binary `toxic` (0 or 1)
- We balanced to **10,000 samples** (5,000 toxic + 5,000 clean) to match T5 training scale
- 80/20 stratified train/test split → 8,000 train, 2,000 test

### ParaDetox Dataset
- Source: HuggingFace / s-nlp
- Contains human-written toxic→neutral sentence pairs
- We did NOT train any model on it
- We extracted ~35 phrase-level mappings for the rule-based rewriter
- Example: "what the hell" → "what exactly", "you are such a" → "you seem to be a"

### T5 Fine-tuning
- Model: T5 (Text-to-Text Transfer Transformer)
- Fine-tuned externally on ParaDetox dataset
- Stored locally at: `backend/models/t5-detox-finetuned/`
- Files: config.json, model.safetensors, tokenizer.json, generation_config.json
- Training prefix: `"detoxify: <text>"`

---

## COMPLETE PIPELINE ARCHITECTURE

```
User Input Text
      ↓
[STAGE 1] PREPROCESSING (preprocessing.py)
      ↓
[STAGE 2] FEATURE EXTRACTION (features.py)
      ↓
[STAGE 3] LOGISTIC REGRESSION CLASSIFICATION (model.py)
      ↓
[STAGE 4] EXPLAINER — feature contributions (explain.py)
      ↓
[STAGE 5] REWRITING — T5 or Rule-Based (rewrite.py / t5_model.py)
      ↓
[STAGE 6] SEMANTIC SIMILARITY — evaluation metric (rewrite.py)
      ↓
API Response with all fields
```

---

## STAGE 1: PREPROCESSING (preprocessing.py)

Uses **spaCy en_core_web_sm** (classical statistical model, NOT transformer-based) + **NLTK VADER**.

Steps applied to every input text:

1. **clean_text** — removes URLs, non-ASCII characters, collapses whitespace
2. **tokenize** — spaCy rule-based tokenizer (handles contractions, punctuation)
3. **lowercase** — normalize surface forms (HATE = hate)
4. **remove_stopwords** — removes "the", "is", "at" BUT keeps negations ("not", "no", "never")
5. **lemmatize** — spaCy lookup+rule lemmatizer: "hating"→"hate", "running"→"run"
6. **POS tagging** — spaCy statistical tagger (OntoNotes): NOUN, VERB, ADJ, PRON, etc.
7. **dependency parsing** — spaCy arc-eager parser: subject-verb-object relationships
8. **VADER sentiment** — rule-based: neg, neu, pos, compound scores

**Real example for "You are so STUPID!!! I hate you, go to hell you worthless idiot!":**
- Tokens: ['You', 'are', 'so', 'STUPID', '!', '!', '!', 'I', 'hate', 'you', ...]
- Lemmas: ['you', 'be', 'so', 'stupid', '!', '!', '!', 'i', 'hate', 'you', ...]
- POS: [('You','PRON'), ('are','AUX'), ('STUPID','NOUN'), ('hate','VERB'), ('worthless','ADJ'), ('idiot','NOUN')]
- Sentiment: neg=0.752, compound=-0.973

---

## STAGE 2: FEATURE EXTRACTION (features.py)

Converts preprocessed text into a **10,024-dimensional numeric vector**.

### Group 1: TF-IDF Features (10,000 features)
- `TfidfVectorizer(max_features=10000, ngram_range=(1,3), sublinear_tf=True, min_df=2)`
- Unigrams + bigrams + trigrams
- `sublinear_tf=True` → log(1+tf) reduces impact of very frequent terms
- Captures multi-word toxic phrases: "shut up", "go die", "go to hell"
- Fitted on 8,000 training texts, applied to all inputs
- Fast regex-based cleaning (no spaCy) for bulk training

### Group 2: Toxicity Indicator Features (6 features)
- `offensive_word_ratio` — count of offensive words / total tokens (from 29-word curated dictionary)
- `offensive_word_abs` — min(offensive_count/5, 1.0) — absolute count capped
- `neg_sentiment` — VADER negative score
- `compound_negativity` — (1 - VADER_compound) / 2 → remapped to [0,1]
- `subject_insult_dep` — 1 if dependency parse finds subject pointing to insult word
- `aggressive_pattern_score` — fraction of 5 regex patterns matched

**Offensive word dictionary (29 words):** stupid, idiot, moron, dumb, hate, kill, die, ugly, loser, trash, garbage, worthless, pathetic, disgusting, retard, freak, bastard, jerk, ass, damn, hell, crap, shut up, go away, nobody cares, get lost, screw you, go to hell, piece of

**5 Aggressive regex patterns:**
1. `you (are|r|were) (so)? (stupid|dumb|ugly|worthless|pathetic|...)`
2. `i hate (you|this|them|him|her)`
3. `(kill|destroy|hurt|attack) (you|them|him|her|yourself)`
4. `shut up`
5. `go (to hell|die|away|kill yourself)`

### Group 3: Linguistic Features (12 features)
- POS ratios for 8 POS types: NOUN, VERB, ADJ, ADV, PRON, INTJ, ADP, DET
- `pronoun_2nd_person_ratio` — "you/your/yourself/u" count / total tokens
- `present_verb_ratio` — VBP+VBZ tags / total
- `imperative_ratio` — VB tags / total
- `intj_ratio` — INTJ tags / total

### Group 4: Structural Features (6 features)
- `caps_ratio` — ALL CAPS words (len>2) / total tokens
- `exclamation_score` — min(count/3, 1.0)
- `question_score` — min(count/3, 1.0)
- `repeated_char_score` — regex `(.)\1{2,}` matches / 3
- `ellipsis_score` — `\.{2,}` matches / 2
- `short_aggressive` — 1.0 if len<30 AND exclamation>0

**Real example features for "You are so STUPID!!! I hate you, go to hell you worthless idiot!":**
- offensive_words found: ['stupid', 'hate', 'hell', 'worthless', 'idiot']
- offensive_word_ratio: 5/13 = 0.385
- neg_sentiment: 0.752
- compound_negativity: 0.986
- patterns matched: 3/5 (you are [insult], I hate you, go to hell)
- ALL CAPS words: ['STUPID!!!']
- exclamation marks: 4
- pronoun_ratio: 3/13 = 0.231

---

## STAGE 3: LOGISTIC REGRESSION CLASSIFICATION (model.py)

### Model Configuration
```python
LogisticRegression(
    C=1.0,                    # inverse regularization (higher = less regularization)
    max_iter=1000,
    solver="lbfgs",           # Limited-memory BFGS optimizer
    class_weight="balanced",  # handles class imbalance
    random_state=42,
)
MaxAbsScaler()  # scales sparse matrix without centering (preserves sparsity)
```

### Why Logistic Regression (not BERT/GPT)?
- **Interpretable**: each feature has a signed weight — directly readable
- **Calibrated probabilities**: output is a real 0–1 toxicity score
- **Fast**: milliseconds per inference, no GPU needed
- **Regularization**: C=1.0 prevents overfitting
- **Explainable**: contribution = feature_value × weight (exact, not approximated)

### The Math
```
z = w1×f1 + w2×f2 + ... + w10024×f10024 + bias
P(toxic) = sigmoid(z) = 1 / (1 + e^(-z))
```

**Real example:**
- z = 16.5481
- P(toxic) = 1/(1+e^-16.55) = 1.0000
- Label: TOXIC

### Training Results (on 10,000 Jigsaw samples, 2,000 test)
- Accuracy: **87.9%**
- Precision: **89.5%**
- Recall: **85.9%**
- F1 Score: **87.7%**
- ROC-AUC: **95.1%**

### The Gate
```python
TOXICITY_THRESHOLD = 0.6  # from config.py
if toxicity_score >= 0.6:
    → trigger rewriting
else:
    → return original text unchanged
```

---

## STAGE 4: EXPLAINER (explain.py)

### Method: Direct Weight × Value Contribution
```
contribution_i = feature_value_i × model_weight_i
```

This is NOT LIME, NOT SHAP — it is the exact Logistic Regression coefficient multiplied by the feature value. Fully transparent, no approximation.

### Top Features for "You are so STUPID!!! I hate you, go to hell you worthless idiot!"

| Feature | Value | Weight | Contribution | Direction |
|---|---|---|---|---|
| offensive_word_abs | 1.0000 | +5.3714 | +5.3714 | ↑ TOXIC |
| neg_sentiment | 0.7520 | +4.5873 | +3.4496 | ↑ TOXIC |
| aggressive_pattern_score | 1.5000 | +1.6486 | +2.4729 | ↑ TOXIC |
| pronoun_2nd_person_ratio | 0.4615 | +4.3439 | +2.0049 | ↑ TOXIC |
| offensive_word_ratio | 0.7692 | +2.4974 | +1.9211 | ↑ TOXIC |
| compound_negativity | 0.9863 | +1.2483 | +1.2313 | ↑ TOXIC |

### Additional Explainer Outputs
- **Toxic words**: ['go to hell', 'hate', 'hell', 'idiot', 'stupid', 'worthless']
- **Aggressive patterns**: ['you are [insult]', 'I hate you/this/them', 'go to hell / go die']
- **Structural flags**: ['ALL CAPS words: STUPID!!!', '4 exclamation marks', 'Repeated characters detected']
- **Sentiment**: Strongly negative (compound=-0.97)

---

## STAGE 5A: RULE-BASED REWRITING (rewrite.py)

Applied in strict order. Each step modifies the current text and passes it to the next step.

### Step A: ParaDetox Phrase Mappings (~35 entries)
- Longest-match-first (sorted by phrase length descending)
- Case-insensitive regex substitution
- Examples:
  - "what the hell" → "what exactly"
  - "you are such a" → "you seem to be a"
  - "you're worthless" → "you're struggling"
  - "i hate this" → "I strongly dislike this"
  - "nobody is ever going to" → "it may take time before people will"

### Step B: Regex Pattern Rules (~18 rules)
- Structural sentence rewriting using capture groups
- Examples:
  - `\byou\s+(are|r|were)\s+(so\s+)?(\w+)` → "I think this perspective may be \3"
  - `\bi\s+hate\s+(you|this|them)` → "I strongly disagree with \1"
  - `\bgo\s+(to\s+hell|die|kill\s+yourself)` → "please reconsider"
  - `\bshut\s+up` → "please stop"
  - `[!]{2,}` → "." (reduce excessive exclamation marks)

### Step C: Word Dictionary Replacement (~30 entries)
- Word-boundary regex: `\b<word>\b` (no partial matches)
- Examples:
  - "stupid" → "mistaken"
  - "idiot" → "person"
  - "hate" → "strongly dislike"
  - "worthless" → "struggling"
  - "pathetic" → "struggling"
  - "kill" → "stop"
  - "hell" → "very much"

### Step D: ALL CAPS Normalization
- `token.isupper() and len(token) > 2 and token.isalpha()`
- SHOUTING → Shouting (title case)

### Step E: Repeated Character Normalization
- `re.sub(r"(.)\1{2,}", r"\1\1", text)` — max 2 repeats
- "stuuupid" → "stupid", "haaate" → "hate"

### Step F: POS Template Fallback (only if no changes yet)
- Uses spaCy POS tags to detect aggressive structures
- Pattern 1: PRON(you) + VERB(be) + ADJ → "I think this perspective may be [adj]"
- Pattern 2: I + hate/despise + you/them → "I strongly disagree with [target]"

### Real Trace for "You are so STUPID!!! I hate you, go to hell you worthless idiot!"

```
Input:    You are so STUPID!!! I hate you, go to hell you worthless idiot!

Step A:   No ParaDetox mappings matched
          → You are so STUPID!!! I hate you, go to hell you worthless idiot!

Step B:   MATCH: "you are so X" → "I think this perspective may be X"
          → I think this perspective may be STUPID!!! I hate you, go to hell you worthless idiot!
          MATCH: "I hate you" → "I strongly disagree with you"
          → I think this perspective may be STUPID!!! I strongly disagree with you, go to hell you worthless idiot!
          MATCH: "go to hell" → "please reconsider"
          → I think this perspective may be STUPID!!! I strongly disagree with you, please reconsider you worthless idiot!
          MATCH: "!!!" → "."
          → I think this perspective may be STUPID. I strongly disagree with you, please reconsider you worthless idiot!

Step C:   'worthless' → 'struggling'
          'stupid' → 'mistaken'
          'idiot' → 'person'
          → I think this perspective may be mistaken. I strongly disagree with you, please reconsider you struggling person!

Step D:   No ALL CAPS remaining
Step E:   No repeated characters remaining
Step F:   Skipped (changes already made)

Output:   I think this perspective may be mistaken. I strongly disagree with you, please reconsider you struggling person!
Changes:  7 transformations applied
Similarity: 0.2128
```

---

## STAGE 5B: T5 NEURAL REWRITING (t5_model.py)

### Model Details
- Architecture: T5 (Text-to-Text Transfer Transformer)
- Fine-tuned on: ParaDetox dataset
- Location: `backend/models/t5-detox-finetuned/`
- Inference: CPU only, `model.eval()` + `torch.no_grad()`

### Generation Parameters (from config.py)
```python
T5_NUM_BEAMS = 4              # beam search width
T5_MAX_LENGTH = 128           # max output tokens
T5_MAX_INPUT_LENGTH = 256     # max input tokens
T5_NO_REPEAT_NGRAM_SIZE = 3   # prevents repetition
```

### Pipeline-Aware Input Construction (KEY INNOVATION)
The NLP pipeline's LR explanation layer feeds toxic words directly into T5:

**Without pipeline (T5 Alone):**
```
detoxify: You are so stupid, I hate you!!
```

**With pipeline (T5 + Pipeline):**
```
detoxify: [TOXIC=hate,stupid] You are so stupid, I hate you!!
```

The `[TOXIC=...]` prefix tells T5 exactly which words to neutralize. This bridges classical NLP explainability with neural rewriting.

### Toxic Word Extraction for T5 Hint
```python
# From LR explanation
toxic_words = exp_dict["toxic_words"]          # from OFFENSIVE_WORDS dict
tfidf_hints = [f["feature"].replace("tfidf:","")
               for f in exp_dict["top_features"]
               if f["feature"].startswith("tfidf:") and f["contribution"] > 0]
combined = list(dict.fromkeys(toxic_words + tfidf_hints))[:MAX_TOXIC_WORDS]
```

### Fallback Chain
```
T5 available? → use T5 with pipeline hints
T5 not loaded? → use rule-based
Both fail? → return original text
No crash ever
```

---

## STAGE 6: SEMANTIC SIMILARITY (rewrite.py)

```python
def compute_similarity(text1, text2) -> float:
    vectorizer = TfidfVectorizer()
    tfidf = vectorizer.fit_transform([text1, text2])
    sim = cosine_similarity(tfidf[0], tfidf[1])[0][0]
    return round(float(sim), 4)
```

- Uses TF-IDF cosine similarity
- Range: 0.0 (completely different) to 1.0 (identical)
- Measures meaning preservation after rewriting
- Returned in every API response as `semantic_similarity`

---

## CONFIGURATION (config.py)

All tuneable parameters in one file for ablation studies:

```python
TOXICITY_THRESHOLD = 0.6      # gate: when to trigger rewriting
USE_PIPELINE_AWARE_T5 = True  # inject [TOXIC=...] hints into T5
MAX_TOXIC_WORDS = 5           # max hint words passed to T5
DEFAULT_REWRITE_MODE = "t5"   # t5 | rule_based | none
T5_NUM_BEAMS = 4              # beam search quality
T5_MAX_LENGTH = 128           # max output length
T5_MAX_INPUT_LENGTH = 256     # max input length
T5_NO_REPEAT_NGRAM_SIZE = 3   # no repeated n-grams
```

---

## API ENDPOINTS (app.py)

| Endpoint | Method | Description |
|---|---|---|
| `/analyze?mode=t5` | POST | Full pipeline: classify + explain + T5 rewrite |
| `/analyze?mode=rule_based` | POST | Full pipeline: classify + explain + rule rewrite |
| `/analyze?mode=none` | POST | Classify + explain only, no rewriting |
| `/rewrite?mode=t5` | POST | T5 rewrite without classification |
| `/rewrite?mode=rule_based` | POST | Rule rewrite without classification |
| `/t5_only` | POST | T5 with NO NLP pipeline (ablation endpoint) |
| `/health` | GET | Returns model_loaded + t5_loaded |
| `/model/info` | GET | Model metadata |
| `/preprocess` | GET | NLP pipeline output only |
| `/train` | POST | Retrain the LR classifier |

### Full /analyze Response Structure
```json
{
  "original": "You are so stupid, I hate you!!",
  "toxicity_score": 1.00,
  "label": "toxic",
  "cleaned_text": "You are so wrong, I hate you.",
  "explanation": [
    {"feature": "neg_sentiment", "category": "toxicity", "value": 0.691,
     "weight": 4.587, "contribution": 3.170, "direction": "increases toxicity",
     "human_label": "↑ Negative sentiment score (0.69)"},
    ...
  ],
  "summary": "This text is classified as TOXIC (score: 1.00). Offensive words detected: hate, stupid...",
  "toxic_words": ["hate", "stupid"],
  "aggressive_patterns_found": ["you are [insult]", "I hate you/this/them"],
  "sentiment_summary": "Strongly negative (compound=-0.87)",
  "structural_flags": ["2 exclamation marks"],
  "rewrite_changes": ["[t5] Detoxified using fine-tuned T5 model"],
  "rewrite_mode": "t5",
  "t5_input": "detoxify: [TOXIC=hate,stupid] You are so stupid, I hate you!!",
  "semantic_similarity": 0.7799
}
```

---

## THREE APPROACHES — DETAILED COMPARISON

### Approach 1: T5 + NLP Pipeline (Our Full System)

**Flow:**
```
Text → Preprocessing → Feature Extraction → LR Classifier
     → Explainer → Extract toxic words → Build [TOXIC=...] hint
     → T5 with hint → Semantic similarity → Response
```

**Characteristics:**
- Has a gate (only rewrites if score ≥ 0.6)
- T5 gets explicit toxic word hints from LR explanation
- Full explainability (feature contributions, toxic words, patterns)
- Natural, fluent output
- Fallback to rule-based if T5 fails

### Approach 2: T5 Alone (No NLP Pipeline)

**Flow:**
```
Text → T5 directly ("detoxify: <text>") → Response
```

**Characteristics:**
- NO gate — rewrites everything including clean text
- NO toxic word hints — T5 guesses what to fix
- ZERO explainability
- No fallback
- Blind rewriter

### Approach 3: NLP Pipeline + Rule-Based (No T5)

**Flow:**
```
Text → Preprocessing → Feature Extraction → LR Classifier
     → Explainer → Rule-Based Rewriter (6 steps) → Semantic similarity → Response
```

**Characteristics:**
- Has gate (only rewrites if score ≥ 0.6)
- Every change is logged and explainable
- Aggressive detoxification (removes toxic words physically)
- Sometimes produces awkward sentences
- Always works, no model needed, instant

---

## ACCURACY RESULTS (13 samples: 10 toxic + 3 clean)

| Metric | T5 + Pipeline | T5 Alone | Rule-Based |
|---|---|---|---|
| Detection Accuracy | **100%** | 100%* | **100%** |
| Detox Accuracy (score drop >0.1) | 40% | 30% | **90%** |
| Semantic Similarity | **0.697** | 0.666 | 0.262 |
| Clean Text Accuracy | **100%** | **0%** | **100%** |
| Overall Accuracy | 61.5% | 46.2% | **92.3%** |

*T5 Alone borrows LR for scoring — has no classifier of its own

### Explanation of Each Metric

**Detection Accuracy 100% for all:**
All three use the same LR classifier for detection. On clear-cut toxic sentences from Jigsaw, LR achieves 100%. The asterisk on T5 Alone means it has no classifier — we borrowed LR just to score it.

**Detox Accuracy — Rule-Based wins (90%):**
Rule-based physically removes toxic words. T5 preserves meaning but keeps some toxic words ("I hate you" → "I hate you." — "hate" stays). Without [TOXIC=...] hints, T5 Alone is even worse at targeting specific words.

**Semantic Similarity — T5+Pipeline wins (0.697):**
T5 makes minimal targeted changes. Rule-based restructures entire sentences (similarity drops to 0.262).

**Clean Text Accuracy — T5 Alone FAILS (0%):**
T5 Alone rewrote all 3 clean sentences (even removing a period counts as a change). T5+Pipeline and Rule-Based both have the LR gate which blocked rewriting for scores below 0.6.

**Overall Accuracy — Rule-Based wins (92.3%):**
Rule-based correctly handles both toxic (detoxifies aggressively) and clean (gate blocks rewriting). T5+Pipeline scores 61.5% because T5 doesn't always drop the toxicity score enough even though output reads naturally.

---

## CHROME EXTENSION (extension/)

- **content.js**: TreeWalker scans DOM for text nodes (15–1000 chars), sends to /analyze, replaces toxic nodes with purple-underlined cleaned text, MutationObserver for dynamic content
- **background.js**: Service worker, tracks stats (analyzed/modified), manages ON/OFF badge
- **popup.html/js**: Toggle switch, stats display, backend health check, opens full UI
- Toxicity threshold: 0.6 (only rewrites if score ≥ 0.6)
- Batch: 10 nodes at a time, 300ms debounce
- Manifest V3, permissions: activeTab, storage, scripting

---

## KEY DESIGN DECISIONS

1. **LR not BERT for classification**: 4% accuracy trade-off for full interpretability
2. **MaxAbsScaler not StandardScaler**: preserves TF-IDF sparsity
3. **Pipeline-aware T5 input**: bridges classical NLP explanation with neural rewriting
4. **Threshold gate**: prevents T5 from running on clean text
5. **Dual rewriting modes**: T5 for quality, rule-based for explainability + fallback
6. **ParaDetox as rules not training data**: extracted patterns, didn't train on it
7. **VADER for sentiment**: rule-based, no training, fast, interpretable
8. **spaCy en_core_web_sm**: classical statistical model, not transformer-based

---

## WHERE THE SYSTEM PERFORMS BEST AND WORST

### Best Performance
- Detection: 100% on clear toxic text (LR is very strong)
- Meaning preservation: 0.697 similarity (T5+Pipeline)
- Clean text protection: 100% (LR gate works perfectly)
- Explainability: unique — no other approach provides this

### Worst Performance
- Detox accuracy: only 40% (T5 keeps some toxic words for naturalness)
- T5 artifacts: [TOXIC=...] prefix occasionally leaks into output
- Rule-based similarity: 0.262 (sentences drift far from original)
- T5 Alone clean text: 0% (no gate = rewrites everything)

---

## VIVA-READY ANSWERS

**Q: Why not just use T5 alone?**
A: T5 alone is a blind rewriter — no gate, no explainability, rewrites clean text (0% clean text accuracy). The NLP pipeline adds intelligence: it decides IF rewriting is needed, WHAT is toxic, and WHY.

**Q: Why Logistic Regression not BERT?**
A: LR is fully interpretable — contribution = value × weight. BERT needs SHAP/LIME approximations. The whole point of this project is explainability.

**Q: What is the pipeline-aware T5 input?**
A: Instead of "detoxify: text", we use "detoxify: [TOXIC=word1,word2] text". The LR explanation layer extracts which words are toxic and passes them as hints to T5. This bridges classical NLP with neural NLP.

**Q: Why is rule-based detox accuracy 90% but T5 only 40%?**
A: Rule-based physically removes toxic words. T5 preserves meaning — it rewrites "stupid" as "wrong" but keeps "hate" because "hate" is part of the sentence structure. High detox accuracy vs high semantic similarity is the fundamental trade-off.

**Q: What is semantic similarity?**
A: TF-IDF cosine similarity between original and rewritten text. Measures meaning preservation. T5+Pipeline: 0.697 (good), Rule-Based: 0.262 (poor — sentences drift far).

**Q: What is the Jigsaw dataset?**
A: 158,888 Wikipedia comments labeled for toxicity by Google/Jigsaw. We balanced to 10,000 samples (5,000 toxic + 5,000 clean) to match T5 training scale.

**Q: What is ParaDetox?**
A: A dataset of human-written toxic→neutral pairs. We extracted 35 phrase mappings for rule-based rewriting. We did NOT train any model on it.

**Q: What is MaxAbsScaler?**
A: Scales features by dividing by max absolute value. Unlike StandardScaler, it doesn't subtract the mean — so TF-IDF sparse matrices stay sparse (memory efficient).

---

Now you have the complete picture of ToxiClear. Ask me anything about the architecture, results, code, design decisions, or viva questions.
