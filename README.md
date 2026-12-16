# retail-forecasting-accuracy-explainability-tradeoff
Master's thesis code: accuracy vs. SHAP explainability in retail sales forecasting 
Evaluating the Trade-off between Prediction Accuracy and Explainability in Retail Sales Forecasting Models

Master's thesis code (analysis of SHAP explanation properties under temporal feature collinearity), Shehani Fernando, Transport and Telecommunication Institute (TSI), Riga. Supervisor: Prof. Boriss Mišņevs.

This repository contains the code used to produce the results in the thesis. It compares Ridge regression, Random Forest and LightGBM (plus a seasonal naïve benchmark) on weekly store–department sales, and evaluates SHAP explanations by temporal stability, perturbation fidelity and sparsity, followed by a Pareto analysis.

Feature conditions
Condition	            Description	Features
A,                       Full	All engineered features	17
B,                       Mitigated	Correlation filter (|r| > 0.85)	10
C	                     B + Lag_52	11
D	                     Domain-aware feature set	12


Data

The Walmart Store Sales data are not included in this repository. Download them yourself from Kaggle: https://www.kaggle.com/competitions/walmart-recruiting-store-sales-forecasting/overview

Read the competition Rules and Data tabs for the licence terms. Do not redistribute the raw files. Place train.csv, features.csv and stores.csv in data/.

Installation
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

How to run (in this order)
1. First notebook (notebooks/), cells 1–5:
Cell 1 loads and merges the data and builds features. Lags are built by calendar date with calendar_features() (the series is reindexed to a complete weekly grid before shifting), not by row position.
Cell 2 does the chronological split, the correlation filter and VIF.
Cell 3 trains the models (accuracy).
Cell 4 computes the SHAP metrics and defines window_chunks and bg_sample.
Cell 5 does the Pareto analysis and Figure 4.1.

2. Second script: src/thesis_expansion_v2.py. Run it in the same session after the notebook, because it needs df, train_data, val_data, test_data, features_full, features_mitigated, target, SEED, bg_sample, window_chunks. This code also include in the first notebook right after the cell 5.

It saves progress to partial_results.pkl and can be resumed.
Set n_rep=2 for a quick test; the thesis run uses n_rep=10.
Expected run time is about 1 hour.


Outputs

Written to results/ and figures/:
audit_lags.csv: audit of all five lags
correlation_pooled_vs_within.csv: pooled vs within-series correlation
results_12_configs.csv: accuracy and explanation metrics for 3 models × 4 conditions
pareto_12_configs.csv: accuracy–stability Pareto analysis
bootstrap_mae_differences.csv: week-level block bootstrap of MAE differences
Figure_Pareto_12_configs.png


Method summary
Split: chronological (train 4 Feb 2011 – 13 Apr 2012, 69.2%; validation 20 Apr – 15 Jun 2012, 9.9%; test 22 Jun – 26 Oct 2012, 20.8%, 19 weekly dates).
SHAP: TreeExplainer (tree_path_dependent) for Random Forest and LightGBM; LinearExplainer for Ridge.
Temporal stability: mean Spearman correlation of mean-|SHAP| rankings across adjacent windows (4 windows, 500 sampled rows each).
Fidelity: masking of the top-3 features, with random-3 and bottom-3 controls.
Sparsity: k80/p, reported with the absolute number of features.

limitations
The test period (22 Jun – 26 Oct 2012) excludes the Nov–Dec peak.
The stability SD reflects SHAP sampling variation, not model refit variation.
Conditions C and D were specified after seeing the A/B results, so they are exploratory.
One dataset, one correlation threshold (0.85) and one SHAP explainer setting were tested.
