# Study Protocol

**Project:** Credit Explanation Stability Under Shift (CESS)  
**Working paper title:** *Global SHAP Ranking Stability and Predictive Deterioration Under Distribution Shift: Evidence from Credit Risk Modelling*  
**Intended venue:** EAI AfricaTEK 2027, Artificial Intelligence, Data Science and Intelligent Systems  
**Design:** Retrospective, comparative, observational machine-learning evaluation with fixed-model transport and explanation-stability sensitivity analysis  
**Version:** 1.0 — 17 December 2026; prospective analytical protocol, not a report of completed results.

## 1. Rationale and research problem

Credit-risk models are often interpreted through global rankings of SHAP feature attributions. A stable ranking may be reassuring when model outputs are used in changing populations, but ranking stability is not a direct test of predictive accuracy or the conditional relationship between features and outcomes. The original study reported declining discrimination under population shift while high SHAP rank correlations persisted. Subsequent methodological review highlighted the need to compare genuinely held-out reference populations, use consistent preprocessing, distinguish active from inactive predictors, and quantify sampling variability. The new study retains the core empirical setting but tests the narrower, falsifiable question of what global explanation rankings do—and do not—indicate about the performance of a fixed model.

## 2. Aim and objectives

**Aim:** To evaluate how global SHAP feature-importance ranking stability relates to predictive discrimination changes across held-out mortgage credit-risk populations, with particular attention to inactive predictors and sampling variability.

1. Establish reliable, leakage-audited training and evaluation populations with a common model-input representation.
2. Estimate discrimination of frozen credit-risk models on OOS, OOT and OOU populations, using OOS as the primary reference and never using it for tuning.
3. Quantify global SHAP ranking agreement for all eligible features versus model-active features, alongside top-k overlap and within-OOS sampling variation.
4. Characterise selected predictor shifts to contextualise—but not causally explain—observed differences in performance and explanations.

## 3. Research questions and planned interpretation

**RQ1.** How does the predictive discrimination of fixed credit-risk classifiers differ across conventional held-out, later-period and external-shock mortgage populations?

**RQ2.** To what extent do global SHAP feature-importance rankings remain similar across populations after excluding unused predictors and accounting for sampling variability?

**Exploratory question.** How do a few preselected input-distribution diagnostics contextualise differences in predictive discrimination and global explanation profiles?

There is no directional preregistered hypothesis that explanation stability must persist. All outcomes—including substantial ranking change—are reportable. SHAP importance of a fixed fitted model is computed from features and model outputs and does not directly measure realised correctness or outcome conditional shift.

## 4. Data source, prediction task and units

Reuse the existing Freddie Mac mortgage-derived FM12 Red four-population dataset, subject to verification of its provenance, version, access terms, unit of observation, time definitions and outcome specification from original documentation. The previous analysis reported approximately 1,473,200 records across Train (263,029), OOS (263,513), OOT (420,137) and OOU (526,521); these are prior counts to be independently reverified in the new pipeline, not new-study findings. The binary label `DFlag` reportedly represents a 12-month serious-delinquency outcome; verify the exact definition, horizon, observation date and follow-up completeness. Verify whether records can represent repeated loans, borrowers or properties across populations, and investigate identifiers before removing them.

The four population labels are maintained as dataset labels. *OOS* is the conventional held-out same-window population and is the primary comparison baseline. *OOT* is later-period evaluation. *OOU* is a distinct population associated with an external-shock period, but its geographic composition and the specific shock exposure must be verified before describing it as a geographic domain shift or making causal claims. Report both counts and outcome prevalence for all populations.

## 5. Experimental design and safeguards

### 5.1 Data audit and prediction-time eligibility

Check target presence, class counts, duplicate rows, overlapping IDs, chronology, missingness, source versions and feature descriptions. Build the feature schema using Train only; evaluate other populations against this schema. Exclude identifiers, outcome-derived variables, post-origination/post-decision variables and any variables unavailable at the intended prediction time. Investigate `OEIR`, `CLoan_to_value` and `OLoan_to_value` with original field definitions rather than inferring meaning from abbreviated names. A serious leakage finding requires corrected models and transparent reporting, not a cosmetic exclusion after evaluation.

### 5.2 Data types and preprocessing

Apply one deterministic representation to all populations, with transformations learned only on Train. In the former implementation `CLoan_to_value` and `OLoan_to_value` appeared as strings in Train/OOS/OOT but numeric in OOU; investigate raw values including `**`, missing categories and fractional measurements. Prefer explicit numeric parsing where original definitions support numeric quantities; otherwise preserve categorical semantics with a single Train-fitted category mapping, never per-population `cat.codes`. Preserve the exact feature order; store the schema and fitted preprocessing with each model. Treat sparse geography indicators consistently. Do not use OOS, OOT or OOU to choose imputation statistics, scaling parameters, encodings, features or hyperparameters.

### 5.3 Predictive models

Fit three prespecified reference models on Train only: logistic regression (linear baseline), random forest (tree ensemble baseline) and LightGBM (primary explainable model). Fix seeds (42) and document complete hyperparameters. Use stable, justified settings and either no hyperparameter tuning or tuning exclusively within Train using a documented internal split. Once selected, freeze models. Keep class-weighting choices explicit: weighting changes the probability scale, so the study does not claim calibrated risk from raw weighted outputs. Save fitted preprocessing pipelines, predictions and software versions. Do not compare in-sample Train scores as if they measured transport deterioration.

### 5.4 Predictive performance (RQ1)

Primary measure: AUROC. Secondary measure: average precision (AP/AUPRC), reported with population prevalence and an AP/prevalence ratio to guard against misinterpretation under changing base rates. Compute 95% confidence intervals using a prespecified 1,000-replicate bootstrap with seed 42; resample at the independent loan/borrower unit if repeated units exist. Report OOS, OOT and OOU values, plus OOS–OOT and OOS–OOU differences with paired resampling only where samples are genuinely paired and otherwise independent bootstrap differences. Do not use test data to select thresholds or tune models. Exclude recall, specificity, Brier, ECE and decision-curve analysis from the main conference experiment unless a material finding requires them.

### 5.5 Descriptive input shift (exploratory)

Preselect a small set of interpretable model-relevant predictors, including `OEIR` and the two loan-to-value variables if validated as prediction-time features. For continuous predictors, compare missingness and distributional summaries and use a consistently specified, reference-binned PSI or scaled Wasserstein statistic; for binary/categorical variables prefer proportion differences or total variation distance rather than unstable quantile-binned PSI. If PSI is used, define smoothing, reference-only bins, missing handling and exclusion rules once. Avoid mixing implementations, aggregating across incommensurate feature scales, or attributing downstream performance loss to a single variable without further evidence. No domain classifier is required for the minimal conference design; if included, report a transparent held-out setup and an OEIR-exclusion sensitivity comparison.

### 5.6 Global SHAP importance and stability (RQ2)

Use TreeSHAP for the frozen LightGBM model, with identical prediction representation, SHAP configuration, output scale and background/reference approach across populations. Predeclare a fixed sample size of 2,500 observations per evaluation population and a repeat-resampling sensitivity analysis (e.g., 20 independent draws per population, seed sequence stored). Sampling should be stratified or otherwise justified when outcome prevalence differs; the primary estimand should reflect the **natural population distribution**, and stratified sampling requires appropriate weights if used. Save sampled record identifiers or reproducible indices, raw SHAP values, signed/absolute attribution summaries and all feature names.

Compute global importance `mean(abs(SHAP))` per feature for OOS, OOT and OOU. Derive the active-feature set from the frozen LightGBM model's positive split counts—not from population-specific attribution values. Earlier frozen-model inspection found 416 active and 1,050 inactive features among 1,466 model inputs; this is an **old-model diagnostic**, not a presumed result of the new model. Compare ranking stability across (i) all eligible features, clearly labelled as a sensitivity analysis, and (ii) the fixed model-active set as primary. Calculate Spearman's rho with average tie ranks, Kendall tau-b, and top-5/top-10/top-20 Jaccard or overlap proportions with deterministic ties. Compare OOS to OOT and OOU; do not use Train as primary explanatory reference. Quantify within-OOS variation using the same repeat-sampling procedure, including uncertainty bands and variation in top-k selection. Additionally report normalised mean-absolute-SHAP importance profiles or selected feature-level attribution distributions so that pure rank comparisons are not the sole monitor.

### 5.7 Statistical discipline

Keep a fixed analysis plan before inspecting the new outcomes. Interpret effect sizes and uncertainty rather than relying on a single p-value. Report all models and populations, any failed runs, missingness and computational exclusions. Compare across population shifts descriptively; this observational design does not identify mechanisms of deterioration or prove that explanation stability predicts performance decline. Use the phrase 'global attribution-ranking stability' rather than claiming every instance-level explanation is stable.

## 6. Quality assurance and stopping rules

**Gate A — data validity:** source definitions and target availability confirmed; duplicates/overlap assessed; no known target or post-outcome leakage. **Gate B — preprocessing parity:** test schemas align with Train-fitted transformations; for any frozen model, reconstructed predictions reproduce saved predictions within numerical tolerance; otherwise rebuild and clearly label the new model. **Gate C — performance integrity:** no OOS tuning; confidence intervals and baselines valid; metric outputs rechecked. **Gate D — explanation integrity:** fitted model and SHAP representation match; ranking ties and active-feature filtering explicit; repeated sampling quantified. Failure at Gates A or B requires correction and selective retraining. A null or contradictory SHAP finding is not grounds for tuning the experiment to obtain a preferred narrative.

## 7. Planned manuscript outputs

**Tables:** (1) cohorts, prevalence and eligibility; (2) model performance and OOS-referenced changes; (3) SHAP ranking metrics for all vs active features with sampling ranges. **Figures:** (1) design/split timeline; (2) discrimination with intervals; (3) SHAP stability, within-OOS reference variability and top-feature changes. Optional compact descriptive shift table. All figures should include accessible explanatory captions or alt text as required by the conference.

The paper will be framed as an empirical evaluation of explanation-ranking measures under dataset shift—not as a new monitoring algorithm and not as proof of a paradox. Explicitly discuss geographical sparsity, only one credit dataset, unknown broader generalisation, the fixed-model scope, retrospective outcomes and lack of evidence for causal explanations of deterioration.

## 8. Data stewardship and reproducibility

Use deterministic random seeds, a frozen environment specification, configuration logs and saved machine-readable intermediate outputs. Do not commit restricted or large raw mortgage files, loan identifiers or sensitive records to the public repository. Check the data licence for permitted derivatives and redistribution. Include a data-access statement, code availability, provenance and a limitations section. Ensure Git tracking excludes raw data, models, generated figures containing sensitive information and cache folders as appropriate.

## 9. Publication target and research ethics

AfricaTEK 2027's official CFP lists a **full paper of 12–20 pages** and a **short paper of 6–11 pages**, excluding specified back matter, in Springer LNICST format, anonymised PDF. This protocol targets a **short paper of 8–10 pages**; a full paper is possible if the results warrant it. The main conference site and `/call-for-papers/` currently report **18 January 2027** as the submission deadline; a second similarly named organiser page reports **18 December 2026**, so confirm the operative date in Confy+ or with organisers before relying on it. Conference dates are **3–4 June 2027**, Abidjan and hybrid. The study uses previously collected, de-identified financial data; determine whether institutional ethics review/exemption or a data-use agreement applies and document the determination rather than assuming none is necessary. Revise the formerly rejected manuscript only after replacing its tables, figures, statistical claims and experimental details with the new results.

## 10. Decision rules for manuscript revision

- If performance deteriorates and active-feature rankings stay stable beyond the within-OOS variation, conclude that this global ranking diagnostic alone did not capture discrimination deterioration in the observed populations.
- If the apparent stability disappears after inactive-feature filtering or tie handling, report that the previous all-feature metric was sensitive to high-dimensional structural zeros.
- If rankings also change materially, describe the change and avoid a 'stable explanation' headline.
- If a corrected preprocessing pipeline materially changes discrimination, prioritise the corrected outcome even if it overturns the original narrative.
- No result is predetermined. The revised manuscript must clearly distinguish the new protocol and analysis from the earlier rejected submission.

## 11. Notebook execution order

1. `01_Data_Audit.ipynb` — source/cohort checks, leakage and schema, Train-fitted processing; save cleaned aligned datasets and audit tables.
2. `02_Model_Development.ipynb` — three frozen models, Train-only fitting and reproducible model/prediction artefacts.
3. `03_Performance_and_Drift.ipynb` — OOS/OOT/OOU AUROC, AP, confidence intervals; small, consistent predictor-shift diagnostics.
4. `04_SHAP_Stability.ipynb` — matched preprocessing, active features, all-vs-active ranks, top-k and repeat-sampling.
5. `05_Results_and_Figures.ipynb` — validate saved artefacts and produce only final paper tables and figures, without model fitting.

**Execution rule:** Every notebook reads saved upstream artefacts and writes its own versioned outputs. It should not silently recompute expensive upstream steps.
