# Truthfulness Classifier for Political Statements

A machine learning system for binary truthfulness detection on the LIAR benchmark dataset. The pipeline combines RoBERTa semantic embeddings with handcrafted metadata features, optimised via Bayesian hyperparameter search, and produces SHAP-backed natural-language explanations per prediction.

> Stefanatou Gerasimina — Data Science Challenge, Satalia 2025

---

## Table of Contents

1. [Problem Framing](#1-problem-framing)
2. [Dataset](#2-dataset)
3. [Exploratory Data Analysis](#3-exploratory-data-analysis)
   - [3.1 Label Distribution](#31-label-distribution)
   - [3.2 Text Statistics](#32-text-statistics)
   - [3.3 Speaker Characteristics](#33-speaker-characteristics)
   - [3.4 Subject Matter](#34-subject-matter)
   - [3.5 Geographic Signal](#35-geographic-signal)
   - [3.6 Statement Context](#36-statement-context)
   - [3.7 Data Quality & Preprocessing Decisions](#37-data-quality--preprocessing-decisions)
4. [Feature Engineering](#4-feature-engineering)
5. [Modelling](#5-modelling)
6. [Results & Discussion](#6-results--discussion)
7. [Explainability](#7-explainability)
8. [Future Work](#8-future-work)
9. [Usage](#9-usage)

---

## 1. Problem Framing

The original LIAR dataset uses six ordinal labels (`pants-fire → true`). This was collapsed to a binary classification task, which is both more tractable and more practically useful — the downstream consumer of this system needs a clear verdict, not a six-point scale.

| Binary Class | Original Labels | Share |
|---|---|---|
| `TRUE` | true, mostly-true, half-true | 55.7% |
| `FALSE` | barely-true, false, pants-fire | 44.3% |

The collapse threshold (`half-true → TRUE`) is a deliberate design choice. Half-true statements contain at least a factual nucleus; collapsing them into FALSE would penalise claims that are imprecise rather than deliberately deceptive.

The problem is intentionally harder than it looks: the dataset is drawn from PolitiFact, meaning statements were already selected for being non-trivially checkable. Base-rate guessing gives ~55.7% accuracy; a useful model needs to learn structural and contextual signals beyond the text alone.

---

## 2. Dataset

**Source:** LIAR dataset (Wang, 2017) — 9,627 statements from PolitiFact with human fact-check labels.

> ⚠️ The dataset is **not included** in this repository due to file size. You need to download it manually before running anything.

**Download from Kaggle:**
[https://www.kaggle.com/datasets/gmbnomis/liar-dataset](https://www.kaggle.com/datasets/gmbnomis/liar-dataset)

After downloading, place the CSV file at exactly this path relative to the project root:

```
data/
└── data.csv    # 9,627 rows × 8 columns  ← must be here
```

```bash
mkdir -p data
mv /path/to/downloaded/data.csv data/data.csv
```

The training script expects the file at `data/data.csv` — this path is hardcoded in `train_final.py`.

| Column | Type | Description |
|---|---|---|
| `Label` | categorical (6) | Original PolitiFact verdict |
| `statement` | free text | The claim to be evaluated |
| `subjects` | `$`-delimited list | Topic tags (e.g. `economy$jobs`) |
| `speaker_name` | string | Person making the claim |
| `speaker_job` | string | Role/title of speaker (1,067 unique raw values) |
| `speaker_state` | string | US state |
| `speaker_affiliation` | string | Political party or group |
| `statement_context` | string | Venue (e.g. "a debate", "in a tweet") |

---

## 3. Exploratory Data Analysis

### 3.1 Label Distribution

The six-class distribution is fairly uniform, with `half-true` being the modal class (~21%). After binary collapsing, the dataset is mildly imbalanced at 55.7 / 44.3 — manageable without aggressive resampling, but important to account for in the objective function.

```
Label distribution (6-class)
─────────────────────────────
half-true      ~21%
false          ~18%
mostly-true    ~18%
barely-true    ~16%
true           ~15%
pants-fire     ~12%
```

### 3.2 Text Statistics

Four surface-level features were derived from statement text and tested for discriminative power against the binary label.

**Word count** — TRUE and FALSE statements have nearly identical word count distributions (KDE curves overlap substantially). The means differ by less than one word. This feature contributes marginal signal on its own but interacts with other features.

**Number count** — This is the strongest surface-level signal. TRUE statements contain significantly more numeric tokens (dates, percentages, dollar amounts). The KDE for TRUE shows a heavier right tail:

```
Mean number_count
─────────────────
FALSE: 1.31
TRUE:  1.74   (+33% more numeric tokens)
```

The underlying mechanism is straightforward: factual claims tend to be anchored to specific, verifiable data points. Fabricated or exaggerated claims rely more on vague qualitative language.

**Exclamation marks** — Near-zero mean for both classes; negligible signal in this corpus. Political statements are typically made in formal contexts (debates, interviews), not informal emotional writing.

**Question marks** — Similarly close to zero across both classes. Excluded from the final feature set.

**Subject count** (`$`-delimited tags) — Statements tagged with multiple subjects are slightly more associated with FALSE, possibly because multi-topic claims are harder to verify in full and more susceptible to selective framing.

### 3.3 Speaker Characteristics

**Political affiliation** is a strong predictor, but requires careful handling due to severe cardinality and sparsity.

Raw affiliation has 78 unique values. The majority of entries outside the top four categories have fewer than 50 observations, making per-category truth rates statistically unreliable. Two analyses were run:

*All affiliations (including sparse):*
Several small categories show 100% TRUE or 100% FALSE rates — but these are artefacts of small sample sizes (e.g., `constitution-party` n=4), not genuine signal.

*Filtered to affiliations with ≥50 statements:*

| Affiliation | Truth Rate | n |
|---|---|---|
| independent | 70.7% | ~150 |
| democrat | 66.0% | 3,123 |
| republican | ~50.5% | 4,244 |
| none | ~55.0% | ~800 |
| organization | 45.9% | ~300 |

Republicans dominate the dataset volume (4,244 vs 3,123 Democrats), a sampling artefact of PolitiFact's coverage focus. The ~15pp gap between Democrat and Republican truth rates is a genuine pattern in the data, but should not be interpreted as a causal claim — the difference is partly a function of who gets fact-checked.

**Speaker job** presents a similar cardinality challenge: 1,067 unique raw values after lowercasing, many of which are near-duplicates with minor typographic variation. Fuzzy matching with Levenshtein distance ≤1 (excluding numeric role suffixes like district numbers) was applied to collapse variants, reducing unique values before manual grouping into 8 categories:

| Job Group | Truth Rate |
|---|---|
| candidate | ~73% |
| president | ~68% |
| senator/representative | ~58% |
| governor | ~56% |
| media | ~55% |
| academic | ~54% |
| business | ~52% |
| elected_official (state) | 30.2% |

The low truth rate for state-level elected officials is notable — this group faces lower national scrutiny than federal figures, potentially creating less deterrence against false claims.

The "unknown" group (n=2,670, 27.7% of data) is the largest single category and shows near-random truth rates, meaning it contributes no discriminative signal for job-level features. It is retained as its own category rather than dropped, as its presence itself is informative (speakers without an identifiable job title are distributed differently from named officeholders).

### 3.4 Subject Matter

Subjects are multi-valued (one statement can have multiple tags) and were exploded for per-subject analysis. Subjects with fewer than 100 statements were excluded from rate calculations.

**High FALSE-rate subjects (controversial / emotionally charged):**

| Subject | FALSE Rate | n |
|---|---|---|
| religion | 69.4% | ~150 |
| terrorism | 53.3% | ~200 |
| abortion | 51.1% | ~350 |
| gays-and-lesbians | 51.9% | ~270 |
| health-care | 54.2% | 1,084 |
| medicare | 59.1% | ~350 |

**High TRUE-rate subjects (economic / data-driven):**

| Subject | TRUE Rate | n |
|---|---|---|
| workers | 66.8% | 262 |
| debt | 66.4% | ~300 |
| economy | 64.0% | 1,080 |
| deficit | 63.0% | ~290 |
| jobs | 61.3% | 667 |
| state-finances | 61.4% | ~200 |

The pattern is mechanistically interpretable: economic claims reference published statistics (unemployment rates, GDP figures, CBO reports) that are objectively verifiable and harder to falsify without detection. Socially controversial subjects involve normative framing, cherry-picked statistics, and definitional disputes that are harder to reduce to a single TRUE/FALSE verdict — and therefore attract more half-truths that fall below the binary threshold.

**Feature engineering implication:** Rather than one-hot encoding all subjects (>200 unique values with very long tails), a single continuous `subject_truth_rate` feature was computed per statement as the mean historical truth rate across all of the statement's subject tags. This compresses the information efficiently and generalises to unseen subject combinations.

### 3.5 Geographic Signal

State-level analysis filtered to states with at least 30 statements:

```
Highest truth rates          Lowest truth rates
──────────────────           ──────────────────
Vermont      71.1%           Pennsylvania  48.2%
Illinois     70.9%           New Hampshire ~49%
Maryland     ~68%            Florida       ~50%
```

Vermont and Illinois are the home states of Bernie Sanders and Barack Obama respectively — two of the most prolific speakers in the dataset — which significantly inflates their state-level rates. This is a speaker-leakage artefact rather than a genuine geographic effect, and is a reason to be cautious about over-interpreting state-level features without controlling for speaker identity.

Swing states (Pennsylvania, New Hampshire) show lower truth rates, consistent with a higher density of contested political claims in competitive environments.

### 3.6 Statement Context

Raw context has 4,075 unique values. A keyword-based grouping was applied after analysis of the top 50 contexts:

| Context Type | Truth Rate | Notes |
|---|---|---|
| tv / entertainment | 66.7% | Comedy/late-night shows; claims fact-checked publicly |
| press release / interview | ~60% | Formal, prepared statements |
| debate | ~58% | Adversarial but structured |
| speech | ~56% | Wide variance by speaker |
| radio | 39.5% | Less accountable medium |
| chain email | 35.4% | Lowest; no attribution, viral spread |

A KMeans-based clustering approach (k=5, features: per-context truth rate) was explored as an alternative encoding. The resulting clusters were interpretable but the keyword grouping was preferred for its transparency and robustness to unseen context strings.

### 3.7 Data Quality & Preprocessing Decisions

**Missing values:**

| Column | Missing | Handling |
|---|---|---|
| `speaker_job` | 27.7% | Fill → `unknown`; group into 8 categories |
| `speaker_state` | 21.5% | Fill → `unknown`; one-hot encode |
| `statement_context` | 1.0% | Fill → `""`; categorise by keyword |

**Speaker name normalisation:** 2,635 unique raw names contain variants (`Barack Obama`, `B. Obama`, `Pres. Obama`). A two-step normalisation pipeline was applied:
1. Lowercase, strip punctuation, collapse whitespace
2. Fuzzy matching with `fuzz.token_sort_ratio ≥ 85` to identify canonical forms

This reduces unique identities while preserving district-differentiated names (e.g., `u.s. representative, florida district 22` ≠ `u.s. representative, florida district 23`). Critically, this is applied as a **preprocessing step before any fold split**, making it deterministic and leakage-free.

**State normalisation:** Similar fuzzy deduplication applied to state values; manual corrections for known errors (`'tex' → 'texas'`, `'uknown' → NaN`, `'arkansas' → 'kansas'` for the mislabelled entry).

---

## 4. Feature Engineering

All target-dependent statistics (truth rates, frequency encodings) are computed **inside each training fold** and applied to the held-out validation fold. The `FeatureEngineer` class is instantiated fresh per fold during CV. This is the critical design constraint that prevents leakage from speaker-level and subject-level encodings into validation data.

The final feature matrix is a horizontally stacked sparse matrix (`scipy.sparse.hstack`) combining all groups below.

| # | Group | Dimensionality | Type |
|---|---|---|---|
| 1 | Text statistics | 4 | Dense: word count, number count, has_%, has_$ |
| 2 | Speaker name | 2 | Dense: frequency + truth rate |
| 3 | Subject truth rate | 1 | Dense: mean truth rate across statement's subjects |
| 4 | Speaker job | 8 | One-hot |
| 5 | Political affiliation | 4 | One-hot |
| 6 | Speaker state | ~52 | One-hot |
| 7 | Statement context | ~8 | One-hot |
| 8 | RoBERTa embeddings | 768 | Dense: CLS token, `roberta-base` |

**Total feature dimensionality: ~847** (dominated by BERT's 768 dims)

### Feature Engineering Notes

**Why continuous truth rate over one-hot for speaker/subject?** One-hot encoding speakers (2,635 unique values) would create an extremely sparse, high-dimensional representation with severe overfitting risk for low-frequency speakers. A single continuous `name_truth_rate` compresses the same information into one dimension and generalises to speakers seen only once in training.

**Why RoBERTa over bag-of-words or TF-IDF?** The n-gram analysis during EDA showed that simple lexical features (top unigrams, bigrams) do not cleanly separate the classes — the vocabulary overlap between TRUE and FALSE statements is high. RoBERTa's contextualised representations capture semantic nuances (hedging language, specificity, rhetorical framing) that surface n-grams miss.

**Why frozen embeddings?** For this dataset size (~9k samples), fine-tuning RoBERTa end-to-end carries a high overfitting risk without careful regularisation. Using frozen CLS embeddings provides strong pre-trained semantic representations as fixed features, with XGBoost learning the mapping from embedding space to labels.

---

## 5. Modelling

### Algorithm

**XGBoost** was selected for its strong performance on mixed-type tabular data, native support for sparse matrices, and efficient handling of class imbalance via `scale_pos_weight`.

Class imbalance correction:
```python
scale_pos_weight = n_negative / n_positive  # = 44.3 / 55.7 ≈ 0.80
```

### Hyperparameter Optimisation

**Optuna** with the TPE (Tree-structured Parzen Estimator) sampler — 15 trials, each evaluated with 5-fold stratified CV. The objective is mean F1 score across folds (chosen over accuracy given the class imbalance, and over AUC to optimise for the operating point rather than the full ROC curve).

| Parameter | Search Range | Rationale |
|---|---|---|
| `max_depth` | [3, 8] | Controls model capacity |
| `learning_rate` | [0.01, 0.30] log-scale | Learning dynamics |
| `n_estimators` | [100, 500] | Ensemble size |
| `subsample` | [0.6, 1.0] | Row-level stochasticity |
| `colsample_bytree` | [0.6, 1.0] | Feature-level stochasticity |
| `min_child_weight` | [1, 10] | Minimum leaf regularisation |
| `reg_alpha` | [0.0, 1.0] | L1 regularisation |
| `reg_lambda` | [0.0, 2.0] | L2 regularisation |
| `gamma` | [0.0, 1.0] | Split gain threshold |

**Best parameters (example run):**

```
max_depth:         8     → deep trees to capture feature interactions
learning_rate:     0.12  → moderate; compensated by n_estimators
n_estimators:      201
subsample:         0.94  → near-full row sampling
colsample_bytree:  ~0.8
min_child_weight:  ~3    → mild leaf regularisation
```

### Validation Strategy

Pure Stratified K-Fold (k=5) with no train/test split — the full dataset is used for CV evaluation, and the final model is trained on 100% of the data. This is appropriate given the dataset size (~9k samples); a held-out test set would reduce training data without adding meaningful evaluation confidence.

The FeatureEngineer is re-fitted from scratch on each training fold (no cross-fold contamination).

---

## 6. Results & Discussion

| Metric | Value |
|---|---|
| CV F1 (mean, 5-fold) | **0.666** |
| CV F1 (std, 5-fold) | **±0.009** |

The very low standard deviation (±0.009 across folds) indicates the model is stable — the F1 score is consistent regardless of which data partition is held out. This suggests the learned patterns generalise across different subsets of speakers and topics, rather than fitting idiosyncratic patterns in specific folds.

### Contextualising the F1

Direct comparison with the literature requires care due to different label formulations:

| System | Task | Score |
|---|---|---|
| Wang (2017) — original LIAR paper | 6-class, logistic regression | 27% accuracy |
| Wang (2017) — LSTM + metadata | 6-class | 27% accuracy |
| This work | Binary (3+3 collapse) | 0.666 F1 |

The binary formulation is inherently easier than 6-class, but direct binary baselines on LIAR are less commonly reported. A majority-class baseline achieves F1 ≈ 0.59 on this binary split (predicting all TRUE); the model's 0.666 represents a meaningful improvement in discriminative power, particularly on the minority (FALSE) class.

### What the Model Has Learned

SHAP global feature importance (estimated from the final model) shows that the `name_truth_rate` and `bert_*` features are the dominant drivers. This is interpretable:

- **`name_truth_rate`**: The single strongest signal — a speaker's prior honesty record is highly predictive of whether any given statement is true. This is consistent with the political science literature on "source credibility."
- **RoBERTa embeddings**: The 768 BERT dimensions collectively capture linguistic style differences. TRUE statements tend toward concrete, specific language; FALSE statements show more rhetorical amplification and vague generalisations.
- **`subject_truth_rate`**: Third-ranked; the topic domain carries structural information about the truthfulness base rate.
- **`number_count`**: Surface-level but consistently positive — numeric specificity correlates with factuality.

The model shows lower confidence (and lower accuracy) on statements from rare or unknown speakers, where `name_truth_rate` falls back to the dataset prior — these cases are flagged in the explanation output.

---

## 7. Explainability

SHAP `TreeExplainer` computes per-prediction feature contributions. A lightweight significance filter (t-test, p > 0.05 against background distribution) is applied to suppress noise contributions before generating the explanation.

The top 3 contributing features are translated to natural language:

| Feature pattern | Generated explanation |
|---|---|
| `name_truth_rate` > 0.65 | "speaker has good track record (72% true)" |
| `name_truth_rate` < 0.45 | "speaker often makes false claims (38% true)" |
| `subject_truth_rate` > 0.60 | "topic is usually factual (64%)" |
| `number_count` ≥ 2 | "contains 3 specific numbers" |
| `has_percentage` = 1 | "includes percentage" |
| `bert_*` (positive SHAP) | "language sounds factual" |
| `bert_*` (negative SHAP) | "language seems questionable" |

**Confidence tiers:**

| Model probability | Confidence label |
|---|---|
| > 0.75 | "pretty confident" |
| 0.60–0.75 | "fairly confident" |
| < 0.60 | "not very confident" + disclaimer |

**Example output:**
```
Statement:  "The unemployment rate is 3.5%, the lowest in 50 years."
Prediction: TRUE  |  Confidence: 83%
Explanation: I'm pretty confident this is TRUE. Here's why: contains 2 specific
             numbers, speaker has good track record (68% true), topic is usually
             factual (64%).
```

---

## 8. Future Work

### Feature Engineering
- **Named Entity Recognition**: extract persons, organisations, and dates; link factual entities to knowledge bases (Wikidata, DBpedia) to score whether referenced facts are verifiable. Claims that reference real, traceable entities tend to be more constrained in what they can assert.
- **Sentiment & subjectivity features**: polarity and subjectivity scores (e.g., from VADER or TextBlob). The EDA showed that FALSE statements use more emotionally charged language; this should be captured explicitly rather than left implicit in the BERT embeddings.
- **Claim specificity score**: quantify how falsifiable a statement is. Vague generalisations ("crime is up") are structurally harder to verify and more often misleading than specific quantified claims.

### Model Architecture
- **Fine-tune RoBERTa/DeBERTa** end-to-end rather than using frozen CLS embeddings. The current frozen approach is robust but cannot capture task-specific nuances — sarcasm, dog-whistles, hedging language — that fine-tuning would learn. Requires careful regularisation given dataset size; consider gradient checkpointing and low-rank adaptation (LoRA).
- **Ensemble**: combine the XGBoost metadata-feature model with a fine-tuned transformer. The two models make errors on different examples (XGBoost errs on unknown speakers; the transformer errs on stylistically ambiguous language), making them good ensemble candidates.
- **Bayesian approach for uncertain samples**: for statements where the model confidence is below ~0.6, apply a Bayesian model that explicitly represents uncertainty over the label distribution rather than forcing a hard prediction.

### Evaluation
- **Probability calibration**: current confidence values are XGBoost raw probabilities, which are not well-calibrated. Apply Platt scaling or isotonic regression to ensure that "83% confident" genuinely corresponds to ~83% empirical accuracy.
- **Temporal evaluation**: split by statement date (PolitiFact data spans 2007–2016) and evaluate whether the model generalises across time periods. Speaker truth rates change over time; a model trained on 2007–2013 data may not generalise to 2014–2016 without recalibration.
- **Calibration by speaker frequency**: evaluate separately on high-frequency speakers (>50 statements) vs rare speakers (1–5 statements), where `name_truth_rate` is unreliable due to small sample size.

---

## 9. Usage

### Setup

```bash
pip install pandas numpy scikit-learn xgboost optuna \
            transformers torch fuzzywuzzy python-Levenshtein \
            shap joblib tqdm scipy
```

### Before Running: Data & BERT Embeddings

> ⚠️ Both the dataset and the pre-computed model artefacts are **excluded from this repository** due to file size. You need to set them up locally before running either script.

**Step 1 — Download the dataset** (see [Section 2](#2-dataset) for instructions). The file must be at `data/data.csv`.

**Step 2 — Generate the BERT embeddings cache.** On the first run, `train_final.py` will extract RoBERTa embeddings for all 9,627 statements and save them to `models/bert_cache.npy` (~28 MB). This takes ~5–10 minutes on CPU and only needs to happen once. On all subsequent runs the cache is loaded directly, skipping extraction.

```
First run:   RoBERTa extraction → saves models/bert_cache.npy  (~5–10 min)
Later runs:  loads models/bert_cache.npy directly              (~seconds)
```

**Step 3 — Run training.** Once `data/data.csv` is in place:

```bash
python train_final.py
```

### Training

Configurable in `__main__`:
```python
dataset_path = 'data/data.csv'
output_dir   = 'models'
n_trials     = 15   # Optuna trials; increase for better hyperparameter coverage
n_folds      = 5    # CV folds
```

Training stages:
```
[1/6] load & preprocess
[2/6] fuzzy name matching (one-time preprocessing)
[3/6] RoBERTa embedding extraction  ← cached to models/bert_cache.npy after first run
[4/6] Optuna hyperparameter tuning  ← ~10–15 min
[5/6] final CV evaluation
[6/6] train on full data → save to models/
```

All output is written to `models/` (created automatically if it does not exist):

```
models/
├── xgboost_model.pkl       # Final XGBoost classifier
├── feature_engineer.pkl    # Fitted FeatureEngineer (fit on full data)
├── feature_names.pkl       # Feature name list (for SHAP alignment)
├── name_mapping.pkl        # Fuzzy name normalisation map
├── best_params.pkl         # Best Optuna hyperparameters
└── bert_cache.npy          # RoBERTa embeddings cache (9,627 × 768) — ~28 MB
```

> `models/` and `data/` are both in `.gitignore` and will not be committed.

### Inference

```python
from predict_final import Predictor

predictor = Predictor('models')

result = predictor.predict({
    'statement': 'The unemployment rate is 3.5%, the lowest in 50 years.',
    'speaker_name': 'joe biden',
    'speaker_job': 'President',
    'speaker_affiliation': 'democrat',
    'subjects': 'economy$jobs',   # $-delimited, same format as training data
    'statement_context': 'in a press briefing'
})

print(result['prediction'])    # 'TRUE' | 'FALSE'
print(result['confidence'])    # float in [0, 1]
print(result['explanation'])   # human-readable rationale
print(result['top_features'])  # list of (feature_name, shap_value, feature_value)
```

Only `statement` is required. All metadata fields are optional — missing values fall back to the dataset prior distributions learned during training.

### Quick Demo

```bash
python predict_final.py
```

---

## Repository Structure

```
├── data/                     # ← NOT in repo; download data.csv manually (see Section 2)
│   └── data.csv
├── models/                   # ← NOT in repo; generated by train_final.py
│   ├── xgboost_model.pkl
│   ├── feature_engineer.pkl
│   ├── feature_names.pkl
│   ├── name_mapping.pkl
│   ├── best_params.pkl
│   └── bert_cache.npy        # generated on first training run
├── eda.ipynb                 # Full EDA with all plots
├── train_final.py            # Training pipeline (FeatureEngineer + XGBoost + Optuna)
├── predict_final.py          # Predictor class + SHAP explanation
├── .gitignore
└── README.md
```

---

## References

- Wang, W. Y. (2017). "Liar, Liar Pants on Fire": A New Benchmark Dataset for Fake News Detection. *ACL 2017*. [arXiv:1705.00648](https://arxiv.org/abs/1705.00648)
- Liu, Y. et al. (2019). RoBERTa: A Robustly Optimized BERT Pretraining Approach. [arXiv:1907.11692](https://arxiv.org/abs/1907.11692)
- Lundberg, S. M., & Lee, S. I. (2017). A Unified Approach to Interpreting Model Predictions. *NeurIPS 2017*.
- Akiba, T. et al. (2019). Optuna: A Next-generation Hyperparameter Optimization Framework. *KDD 2019*.
