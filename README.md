# A Machine Learning Framework for Analyzing E-Commerce Customer Behavior
### A Case Study of Sawa Citi Supermarket, Rwanda

> Master's Thesis in Computer Science — 2026

---

## Overview

This repository contains the complete thesis project: written chapters (Markdown source) and the Python machine learning pipeline that produces all empirical results for Chapters 4 and 5.

**Case study:** Sawa Citi Supermarket (Brood Rwanda Limited), Kigali, Rwanda  
**Data:** POS transaction data from two branches — HQ (March 2026) and Kisimenti (March–May 2026)  
**Total records:** 26,533 line items across 16,597 transactions from 2,056 named customers

---

## ML Pipeline Results (Sawa Citi data)

| Track | Algorithm | Key Metric |
|---|---|---|
| A — Customer Segmentation | K-Means (k=3) + RFM | Silhouette = 0.496 |
| B — Purchase-Intent Classification | XGBoost (best) | ROC-AUC = 0.9995, F1 = 0.985 |
| B — Purchase-Intent Classification | Random Forest | ROC-AUC = 0.9988, F1 = 0.966 |
| B — Purchase-Intent Classification | Logistic Regression (baseline) | ROC-AUC = 0.964, F1 = 0.817 |
| C — Product Recommendation | Item-Based CF (cosine similarity) | Precision@10 = 0.026, MAP = 0.062 |

**Customer segments discovered:**
| Segment | Count | Avg Monetary (RWF) | Avg Frequency |
|---|---|---|---|
| Champions | 363 | 101,548 | 4.3 days |
| Potential Loyalists | 80 | 15,609 | 1.6 days |
| At-Risk Customers | 1,613 | 5,298 | 1.1 days |

---

## Repository Structure

```
thesis/
├── CLAUDE.md                        # Project rules (read this first for Claude Code)
├── README.md
├── .gitignore
├── chapters/                        # Thesis writing (Markdown source)
│   ├── 01_introduction.md
│   ├── 02_literature_review.md
│   ├── 03_methodology.md
│   ├── 04_results.md                # pending — uses pipeline outputs
│   └── 05_conclusion.md             # pending
├── references/
│   └── references.bib               # IEEE bibliography (single, end of document)
├── figures/                         # Diagrams for the thesis
│   ├── conceptual_framework.svg
│   └── methodology_pipeline.svg
├── templates/                       # Pandoc reference docs, CSL style file
├── output/                          # Compiled .docx files (git-ignored)
└── code/                            # ML pipeline
    ├── run_pipeline.py              # Single entry point — runs all steps
    ├── requirements.txt
    ├── data/
    │   ├── raw/                     # Original Excel files (git-ignored — sensitive)
    │   ├── processed/               # Cleaned data (git-ignored)
    │   └── benchmark/               # Sakar et al. UCI benchmark (comparison only)
    ├── notebooks/
    │   └── 01_eda.ipynb             # Exploratory data analysis
    ├── src/
    │   ├── preprocessing.py         # Load, clean, feature engineering
    │   ├── segmentation.py          # K-Means + RFM (Track A)
    │   ├── classification.py        # LR / RF / XGBoost + SMOTE (Track B)
    │   ├── recommendation.py        # Item-based CF (Track C)
    │   └── evaluation.py            # Aggregate results + dashboard figure
    └── results/
        ├── figures/                 # All generated PNG charts
        └── tables/                  # CSV result tables for thesis
```

---

## Quick Start

### 1. Place the raw data files

Copy the two Excel files into `code/data/raw/`:
```
code/data/raw/BROOD SALES MARCH  2026 H Q.xlsx
code/data/raw/KISIMENTI SALES 3 MONTHS.xls
```

### 2. Install dependencies

```bash
pip install -r code/requirements.txt
```

### 3. Run the full pipeline

```bash
cd code
python run_pipeline.py
```

Or run individual steps:

```bash
python run_pipeline.py --step preprocess
python run_pipeline.py --step segment
python run_pipeline.py --step classify
python run_pipeline.py --step recommend
python run_pipeline.py --step evaluate
```

All results (figures + tables) are written to `code/results/`.

### 4. Launch EDA notebook

```bash
cd code
jupyter lab notebooks/01_eda.ipynb
```

---

## Methodology

### Theoretical Framework
**S-O-R (Stimulus–Organism–Response)** [Mehrabian & Russell, 1974] integrated with **TAM** [Davis, 1989], with **TPB** [Ajzen, 1991] as a complementary lens.

### Three ML Tracks

**Track A — Customer Segmentation**
- RFM features (Recency, Frequency, Monetary) per named customer
- Log-transformed + StandardScaler before K-Means
- Optimal k via Silhouette Score + Davies–Bouldin + Elbow (WCSS)

**Track B — Purchase-Intent Classification**
- Unit of analysis: basket/transaction
- Target: high-value basket (total ≥ 75th percentile of basket totals = 5,300 RWF)
- Stratified 80/20 train/test split; SMOTE applied to **training partition only**
- 5-fold stratified cross-validation for model selection

**Track C — Product Recommendation**
- Named customer × product interaction matrix (quantity-weighted)
- Item–item cosine similarity
- Evaluated via leave-one-out (hold out most recent purchase date per customer)
- Precision@K, Recall@K, MAP (K = 5 and 10)

---

## Citation Style

IEEE numbered citations `[N]` throughout. Single consolidated bibliography at the end of the full document. Reference window: 2020–2026, with three exceptions (Mehrabian & Russell 1974, Davis 1989, Ajzen 1991).

---

## Data Privacy

Primary data is from Sawa Citi Supermarket under a formal data-sharing arrangement. All data was pre-anonymized at source. **Raw data is NOT committed** to this repository (covered by `.gitignore`).

---

## License

Academic work — all rights reserved by the student author. Code in `code/src/` may be reused with attribution.
