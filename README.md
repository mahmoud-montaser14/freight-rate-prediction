# Freight Rate Prediction

Predicts the posted rate (`posted_rate`) of freight loads. Final model "v4": one tuned LightGBM on log(rate) with lane and market features, validated by time (never random splits). Built for the Spotter freight-rate take-home.

## Structure
freight-rate-prediction/
├── run_pipeline.py run this: explore, validate, train, predict, December chart, official scorer
├── requirements.txt
├── src/freight_rate/ the code
│ ├── data_prep.py cleaning, base features, metrics
│ ├── lane_features.py lane and market features (use only earlier labelled loads)
│ └── models.py model wrapper (LightGBM and others)
├── config/
│ └── v4_final_choice.json tuned parameters, trim limits and feature list of the final model
├── scorer/score.py the official scorer from the company (unchanged)
├── data/ put the 4 company CSV files here (not included)
│ ├── train_test.csv
│ ├── validation.csv
│ ├── validation_predictions_template.csv
│ └── december_chart_inputs.csv
└── submission/ the files to hand in
├── validation_predictions.csv
├── december_predictions.csv
├── candidate_december.png
└── Freight_Rate_Report.pdf
```
`outputs/` is created when you run the pipeline (backtest tables, figures, metrics, fresh copies of the predictions).

## Run
Python 3.10 to 3.12 (64-bit). Put these files in `data/`: `train_test.csv`, `validation.csv`, `validation_predictions_template.csv`, `december_chart_inputs.csv`.

Windows (Command Prompt):
```bat
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python run_pipeline.py
```
macOS / Linux: `python3 -m venv .venv && source .venv/bin/activate`, then the same `pip` and `python` lines.

It takes under 3 minutes. It writes to `outputs/` (not committed):
- `validation_predictions.csv` (the file to submit)
- `december_predictions.csv` and `scorer_results/candidate_december.png`
- `metrics.json`, `backtest_*.csv`, `feature_importance.csv`, `figures/`

The official scorer runs at the end and validates both prediction files. Results are reproducible (fixed seed).

## Method in short
1. Clean: negative weights are sign errors (abs), missing weight gets the equipment median, missing `market_index` gets that date's average.
2. Drop about 1.4% unusual training rows (rate per mile below 1.2 or above 4.0 dollars, the limits chosen in tuning, `"trim"` in `config/v4_final_choice.json`). Only training rows are dropped. (The data-quality count in the report, 583 rows or 1.2%, uses the wider 0.8 to 5 dollar range.)
3. Validate by time: four expanding-window backtests plus a Sep-Oct hold-out.
4. Model: tuned LightGBM on log(rate). Hold-out MAE about 106 dollars (about 156 for the median rate-per-mile baseline).
5. December: the file has no `market_index`, `quote_signal` or coordinates. Coordinates come from training data, the two signals use each date's average from `validation.csv` (no labels).

About 1.4% of rates are random outliers (2 to 5 times too high or low) that cannot be predicted. See `submission/Freight_Rate_Report.pdf` for the validation, split approach and results.
