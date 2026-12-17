# Credit Explanation Stability Under Shift (CESS)

**Working study:** Global SHAP Ranking Stability and Predictive Deterioration Under Distribution Shift: Evidence from Credit Risk Modelling.  
**Target:** EAI AfricaTEK 2027 (short research paper, subject to final CFP confirmation).

## Research questions

- RQ1: How does the predictive discrimination of fixed credit-risk classifiers differ across conventional held-out, later-period and external-shock mortgage populations?
- RQ2: To what extent do global SHAP feature-importance rankings remain similar across populations after excluding unused predictors and accounting for sampling variability?

## Run in order

1. `notebooks/01_Data_Audit.ipynb`
2. `notebooks/02_Model_Development.ipynb`
3. `notebooks/03_Performance_and_Drift.ipynb`
4. `notebooks/04_SHAP_Stability.ipynb`
5. `notebooks/05_Results_and_Figures.ipynb`

See [`STUDY_PROTOCOL.md`](STUDY_PROTOCOL.md) for the complete prespecified design.

## Data and reproducibility

Place licensed raw data under `data/raw/` and never commit it. `data/processed/`, `outputs/` and `models/` are also ignored. Use the training population alone to fit transformations and model parameters. Record the seed, package versions, predictor definitions and data provenance. Never tune against OOS/OOT/OOU. Keep all new results distinct from the earlier rejected journal study.

## Setup

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter lab
```

Python 3.12 is suitable if the chosen package versions are compatible. For strict reproduction, export the exact installed versions after experiments: `pip freeze > environment-lock.txt`.

## Suggested paper deliverables

- Table 1: cohort and default prevalence
- Table 2: AUROC, AP, CIs and OOS-referenced differences
- Table 3: all-feature versus active-feature SHAP ranking sensitivity
- Figure 1: evaluation design
- Figure 2: discrimination by population
- Figure 3: explanation stability with resampling uncertainty

**Do not report previous paper numbers as outcomes of this new run.**
