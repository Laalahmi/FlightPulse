# FlightPulse — Flight Disruption Prediction

[![Live Demo](https://img.shields.io/badge/Live%20Demo-FlightPulse-FF4B4B?logo=streamlit&logoColor=white)](https://flightpulse.streamlit.app/)
[![Dataset](https://img.shields.io/badge/Dataset-Kaggle-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/mohammedlaalahmi/us-domestic-flight-performance-1987-2025)
![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)

An end-to-end data science and machine learning research project for estimating the probability of U.S. domestic flight disruption three hours before scheduled departure.

**Author:** Mohammed Laalahmi — Master of Data Science, Memorial University of Newfoundland.

## 1. Project overview

FlightPulse combines large-scale historical data acquisition, validation, feature engineering, chronological machine learning experiments, independent evaluation and interactive deployment. It is an academic research prototype, not an operational airline warning system.

| Key figure | Value |
|---|---:|
| Raw historical records | 230,890,013 |
| Historical coverage | October 1987–December 2025 |
| Monthly source files | 459 |
| Original columns | 109 |
| Final predictors | 19 |
| Independent test flights | 7,001,618 |
| Final model | Random Forest |

## 2. Key results

On the independent 2025 test population, the final model achieved Average Precision of 0.359298, ROC-AUC of 0.647390 and Brier Score of 0.171924. It outperformed both the constant-probability and historical-route baselines on all three metrics. Its frozen decision policy reduced hypothetical classification penalties by 17.57% relative to never issuing a warning.

## 3. Live application

**[Launch FlightPulse](https://flightpulse.streamlit.app/)**

The Streamlit application provides a project overview, an interactive prediction form and a model performance dashboard. Users enter the flight date, operating carrier, origin, destination, scheduled departure and arrival times, distance (miles) and scheduled elapsed time (minutes). The application constructs the model features, applies the saved preprocessing and historical mappings, and displays the estimated disruption probability and warning decision.

No raw historical dataset is required to run the application with the published model. The application does not access real-time flight or weather information.

## 4. Problem formulation

The task is binary classification with a prediction horizon of three hours before scheduled departure. The target `IS_DISRUPTED` is 1 when a flight has an arrival delay of at least 15 minutes, is cancelled, or is diverted. It is 0 when all three outcome indicators are known to be negative. Unresolved outcomes are excluded.

Only scheduled information and historical information intended to be available before the prediction cutoff are used as predictors. Actual departure and arrival times, realized delay indicators, cancellation reasons and other post-outcome information are excluded from the model inputs.

## 5. Dataset

The original provider is the U.S. Department of Transportation, Bureau of Transportation Statistics (BTS), Reporting Carrier On-Time Performance dataset.

- [Official BTS TranStats platform](https://www.transtats.bts.gov/)
- [FlightPulse historical dataset on Kaggle](https://www.kaggle.com/datasets/mohammedlaalahmi/us-domestic-flight-performance-1987-2025)

The source snapshot contains 459 monthly CSV files (`YYYY_MM.csv`) spanning October 1987 through December 2025. Kaggle exposes individual monthly CSV files rather than the original local RAR upload. Users can obtain individual months or download the complete dataset. The full published inventory and byte-for-byte equivalence to the local source snapshot have not yet been independently verified.

| Population | Records |
|---|---:|
| Full raw dataset | 230,890,013 |
| Raw development data, through December 2024 | 223,888,394 |
| Cleaned development data | 223,888,039 |
| Raw 2025 test data | 7,001,619 |
| Eligible 2025 test data | 7,001,618 |

The raw snapshot retains missing values and historical anomalies. Public availability does not by itself establish a dataset-specific redistribution license; consult the original provider's terms.

## 6. Architecture

```mermaid
flowchart TD
    A[BTS monthly CSV files] --> B[Structural validation and cleaning]
    B --> C[Partitioned Parquet]
    C --> D[Exploratory data analysis]
    C --> E[Deterministic feature engineering]
    D --> E
    E --> F[Chronological development experiments]
    F --> G[Model and decision policy selection]
    G --> H[Final refit and artifact freeze]
    H --> I[Independent 2025 evaluation]
    H --> J[Inference pipeline]
    J --> K[Streamlit application]
```

## 7. Data engineering

Python and Playwright automate monthly BTS exports. The acquisition pipeline organizes files by monthly period and preserves unique filenames. Structural validation checks inventory completeness, duplicate periods, headers, row structure and parsing. Cleaning removes redundant and structurally empty columns, constructs the composite target and excludes unresolved outcomes. The cleaned data retains 83 columns and is stored in year/month-partitioned Parquet for efficient analytical processing.

Chunked processing, DuckDB and PyArrow allow the project to work beyond available memory. The development dataset is separated from the reserved 2025 evaluation period; initial structural inventory checks included the reserved year, but substantive test analysis was deferred until after freezing the model.

## 8. Exploratory data analysis

The focused EDA covers 2022–2024 (20,656,103 flights). It examines disruption prevalence, temporal patterns, airline and airport differences, scheduled flight characteristics and data quality. Exploratory associations are descriptive rather than causal. The feature-engineering population covers 2018–2024 (45,967,734 flights).

## 9. Feature engineering

The final representation contains 11 numerical variables, four historical-rate features and four season indicators.

| Group | Features |
|---|---|
| Scheduled flight characteristics | `DISTANCE`, `CRS_ELAPSED_TIME` |
| Scheduled timing | `departure_hour`, `arrival_hour`, `departure_time_sin`, `departure_time_cos`, `arrival_time_sin`, `arrival_time_cos` |
| Calendar | `day_of_week`, `month_of_year`, `is_weekend` |
| Historical rates | `carrier_disruption_rate`, `origin_disruption_rate`, `destination_disruption_rate`, `route_disruption_rate` |
| Season one-hot indicators | `season_winter`, `season_spring`, `season_summer`, `season_fall` |

Cyclic sine/cosine features represent time of day continuously around midnight. The route is directional (origin to destination). Historical-rate encoding handles high-cardinality categories without creating thousands of binary indicators. Unseen categories use the historical global rate. The smoothing rule is:

`rate = (disruptions + alpha * global_rate) / (flights + alpha)`

with `alpha = 100`. Historical snapshots use an expanding history beginning in 2018 and a conservative two-calendar-month availability buffer. This buffer is an assumption, not a verification of actual BTS publication timestamps.

Scheduled durations outside 10–720 minutes or missing are imputed with the eligible training median. The final median is 130 minutes. Logistic Regression uses scaling for continuous predictors; tree-based models do not require scaling. Final model inputs use float32.

## 10. Experimental design

All substantive model selection respects chronology. Random train/test splitting is avoided to reduce temporal leakage. Four quarterly validation folds in 2023 support hyperparameter selection, while 2024 is used for development comparisons and decision-policy selection. The 2025 population remains reserved for final independent evaluation.

Historical mappings are constructed from eligible past data, with monthly snapshots during training and fixed mappings for validation and test. Fitted preprocessing is derived from eligible training data only. A two-month buffer also restricts eligible training outcomes.

## 11. Candidate models and baselines

- Constant probability: eligible training disruption prevalence.
- Historical route: smoothed historical route disruption probability, with a global fallback.
- Logistic Regression: interpretable linear probabilistic benchmark.
- Random Forest: nonlinear ensemble capturing interactions.
- LightGBM: gradient-boosted trees for efficient nonlinear modeling.

Average Precision is the primary comparison metric because disruptions are the minority class and the project emphasizes ranking disrupted flights. ROC-AUC and Brier Score complement it; classification metrics are evaluated after a decision threshold is selected. Average Precision is not trapezoidal PR-AUC.

## 12. Model selection and optimization

A nominal 12-month training window was compared with a nominal 24-month window. The selected nominal 12-month window contains 10 eligible months after the availability buffer. A total of 64 hyperparameter-validation fits were completed across the three candidate models.

| Model (selected configuration) | 2024 AP | ROC-AUC | Brier Score |
|---|---:|---:|---:|
| Logistic Regression | 0.326866 | 0.630096 | 0.166602 |
| Random Forest | 0.347618 | 0.655102 | 0.162806 |
| LightGBM | 0.340645 | 0.648000 | 0.163823 |

Random Forest was selected based on development performance, particularly the primary metric, Average Precision. These are development results rather than independent test estimates.

## 13. Final model configuration

| Parameter | Value |
|---|---|
| Configuration | RF-01 |
| n_estimators | 100 |
| max_depth | 15 |
| min_samples_leaf | 20 |
| max_features | sqrt |
| bootstrap | True |
| class_weight | None |
| random_state | 42 |
| n_jobs | 2 |

The model was refitted on 5,913,096 eligible flights from January through October 2024. The final historical mapping uses 44,801,749 flights from January 2018 through October 2024, with a global disruption rate of approximately 20.74%. The refit uses the selected configuration without further tuning on 2025.

The combined model and preprocessing artifact is approximately 205 MiB and is distributed through Git LFS.

## 14. Cost-sensitive decision policy

A warning is issued when the predicted probability is at least the frozen threshold of approximately 0.2517319457. Threshold selection minimizes the validation penalty `FP + 3 * FN`, assigning a hypothetical false-negative cost three times the false-positive cost. The ratio is an illustrative decision preference rather than a measured economic cost.

The threshold is selected on 2024 validation predictions and transferred unchanged to the refitted model and independent test population. The exact threshold is stored in the artifact; the value shown here is rounded.

## 15. Independent 2025 evaluation

The final artifact and decision policy were frozen before substantive evaluation of 2025. The test population contains 7,001,618 flights, including 1,656,772 disruptions (23.66%). No test outcomes are used to select models, fit preprocessing, calibrate probabilities or adjust the threshold.

| Model | Average Precision ↑ | ROC-AUC ↑ | Brier Score ↓ |
|---|---:|---:|---:|
| Constant probability | 0.236627 | 0.500000 | 0.180713 |
| Historical route | 0.275449 | 0.565803 | 0.179622 |
| **Random Forest** | **0.359298** | **0.647390** | **0.171924** |

Random Forest achieves approximately 51.84% higher AP than the constant baseline and 30.44% higher AP than the route baseline. Both predefined AP success criteria are satisfied.

### Classification results at the frozen threshold

| Metric | Value |
|---|---:|
| Precision | 35.04% |
| Recall | 46.00% |
| Specificity | 73.56% |
| F1 | 0.397747 |
| Accuracy | 67.04% |
| Balanced accuracy | 59.78% |
| Warning rate | 31.07% |

| Actual / predicted | No warning | Warning |
|---|---:|---:|
| Not disrupted | 3,931,791 | 1,413,055 |
| Disrupted | 894,710 | 762,062 |

### Decision-policy comparison

| Policy | Total hypothetical penalty | Penalty per flight |
|---|---:|---:|
| Never warn | 4,970,316 | 0.709881 |
| Always warn | 5,344,846 | 0.763373 |
| Default threshold (0.5) | 4,877,837 | 0.696673 |
| Frozen threshold | 4,097,185 | 0.585177 |

The frozen policy reduces the penalty by 17.57% versus never warning, 23.34% versus always warning, and 16.00% versus the default threshold. These are hypothetical penalty reductions, not financial savings.

### Diagnostic figures

![Independent discrimination curves](artifacts/final_evaluation/figures/independent_discrimination_curves.png)

![Independent calibration](artifacts/final_evaluation/figures/independent_probability_calibration.png)

![Independent decision policy costs](artifacts/final_evaluation/figures/independent_decision_policy_costs.png)

The model displays modest discrimination and underestimates the aggregate disruption prevalence: mean predicted probability is approximately 21.57%, compared with an observed rate of 23.66%. No post-hoc recalibration was fitted on the test data.

## 16. Technology stack

Python 3.11, Playwright, NumPy, pandas, DuckDB, PyArrow, Polars, scikit-learn, LightGBM, SciPy, joblib, Matplotlib, Seaborn, Plotly, JupyterLab, Streamlit, Git and Git LFS. The shared `requirements.txt` records the project dependencies.

## 17. Repository structure

```text
FlightPulse/
├── app.py
├── inference.py
├── requirements.txt
├── README.md
├── .streamlit/
│   └── config.toml
├── notebooks/
│   ├── 01_data_ingestion_and_understanding.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_model_development.ipynb
│   └── 05_final_model_refitting_and_evaluation.ipynb
├── src/flightpulse/ingestion/
│   ├── download_bts_async.py
│   ├── extract_bts.py
│   └── inspect_transtats.py
└── artifacts/
    ├── final_model/
    │   ├── flightpulse_final_model.joblib
    │   └── model metadata and configuration files
    └── final_evaluation/
        ├── evaluation tables
        └── figures/
```

This is a simplified tree. Raw data, intermediate datasets, local reports, documentation and intermediate checkpoints are excluded from the public working tree. The final artifact and selected evaluation outputs are retained.

## 18. Installation and local application

Install Python 3.11, Git and Git LFS. In Windows CMD:

```cmd
git lfs install
git clone https://github.com/Laalahmi/FlightPulse.git
cd FlightPulse
git lfs pull
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
streamlit run app.py
```

On macOS/Linux, use `python3.11 -m venv .venv` and `source .venv/bin/activate` instead of the Windows virtual-environment commands. The local application typically opens at http://localhost:8501. A complete clean-environment reproduction across platforms has not been verified. Only load serialized model artifacts from trusted sources.

## 19. Reproducing the research

### Step 1 — Obtain the data

**Option A: Kaggle (recommended).** Visit the [published dataset](https://www.kaggle.com/datasets/mohammedlaalahmi/us-domestic-flight-performance-1987-2025), download the complete dataset and extract any download ZIP into `data/raw/`. The individual CSVs must be directly inside that directory, not nested in a second folder.

Alternatively, install the Kaggle CLI and configure authentication following [Kaggle account settings](https://www.kaggle.com/settings). From the repository root:

```cmd
python -m pip install -U kaggle
kaggle datasets download -d mohammedlaalahmi/us-domestic-flight-performance-1987-2025 -p data/raw --unzip
```

Keep credentials outside the repository. Ensure substantial free disk space for downloaded, extracted and processed datasets. The complete download has not yet been verified.

**Option B: Original BTS source.** Use the ingestion scripts in `src/flightpulse/ingestion/` to acquire and extract monthly exports. Install the Playwright Chromium browser using `python -m playwright install chromium`. Review script paths and configuration before execution. BTS data may be revised after the original snapshot was collected.

### Step 2 — Verify the monthly inventory

Expected local layout:

```text
data/raw/
├── 1987_10.csv
├── 1987_11.csv
├── ...
└── 2025_12.csv
```

From the repository root, run:

```python
from pathlib import Path
expected = {f"{y}_{m:02d}.csv" for y in range(1987, 2026)
            for m in range(1, 13) if (y, m) >= (1987, 10)}
actual = {p.name for p in Path("data/raw").glob("*.csv")}
assert actual == expected, (sorted(expected - actual), sorted(actual - expected))
print(f"Verified monthly inventory: {len(actual)} files")
```

Inventory validation alone does not establish data integrity. The first notebook performs more extensive checks.

### Step 3 — Run the notebooks

Launch `jupyter lab` in the activated environment. Review local path settings and execute the five notebooks in numbered order. Notebook 01 acquires/validates and cleans data; 02 explores the development population; 03 constructs deterministic features; 04 conducts model and decision-policy selection; 05 refits, freezes and evaluates the final artifact. Preserve the 2025 holdout during development. Full reproduction is computationally expensive and may require additional local configuration and regeneration of excluded intermediate artifacts. A fresh-clone end-to-end research run has not been completed.

## 20. Limitations and future work

- Static schedule and historical predictors omit live weather, aircraft rotations, congestion and operational updates.
- The three-hour cutoff and two-month historical availability buffer are design assumptions; exact historical feature availability is not established.
- The composite target combines different disruption mechanisms. Already-known cancellations may complicate the intended prospective prediction interpretation.
- The selected model misses approximately 54% of test disruptions, and approximately 65% of warnings are false alarms.
- The penalty ratio is hypothetical; operational costs and user preferences require real-world validation.
- Historical mappings are frozen rather than updated in real time, and probability calibration remains imperfect.
- Planned independent monthly/subgroup diagnostics were not completed; the reported independent evaluation is aggregate.
- Future work includes timestamped weather and operational features, additional temporal validation, calibration using separate development data, subgroup diagnostics and prospective deployment monitoring.

## 21. Author

**Mohammed Laalahmi** — Master of Data Science student at Memorial University of Newfoundland, Canada, with interests in data engineering, applied machine learning and large-scale data processing.

- [GitHub profile](https://github.com/Laalahmi)
- [Kaggle dataset](https://www.kaggle.com/datasets/mohammedlaalahmi/us-domestic-flight-performance-1987-2025)
- [Live application](https://flightpulse.streamlit.app/)

## 22. Acknowledgments

Developed as part of graduate-level Practical Machine Learning coursework at Memorial University of Newfoundland. Original flight records are provided by the U.S. Department of Transportation, Bureau of Transportation Statistics. ChatGPT was used as a research, explanation, coding and documentation assistance tool during project development. The reported results are based on executed project experiments rather than generated example metrics.
