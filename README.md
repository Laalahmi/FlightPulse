# FlightPulse — Flight Disruption Prediction

**An end-to-end machine learning system for predicting U.S. domestic flight disruptions three hours before scheduled departure.**

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange)
![DuckDB](https://img.shields.io/badge/DuckDB-Data%20Processing-yellow)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20Application-red)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-green)

## 1. Project Overview

Flight disruptions represent a significant challenge for passengers, airlines, and airport operators. Delays, cancellations, and diversions can result in missed connections, increased operational costs, and uncertainty in travel planning.

FlightPulse investigates whether historical flight performance and scheduled flight characteristics can be used to estimate the probability of disruption before a flight departs.

The project implements a complete machine learning workflow, from large-scale historical data acquisition and validation to model development, independent temporal evaluation, and an interactive prediction application.

### Project Highlights

| Indicator | Value |
|---|---:|
| Historical flight records collected | 230,890,013 |
| Historical data coverage | October 1987 – December 2025 |
| Monthly source files | 459 |
| Original dataset variables | 109 |
| Final model features | 19 |
| Hyperparameter optimization fits | 64 |
| Final training observations | 5,913,096 |
| Independent test observations | 7,001,618 |
| Prediction horizon | 3 hours before departure |
| Selected model | Random Forest |

## 2. Key Results

The final Random Forest model was evaluated on an independent test population covering the entire year of 2025.

All model selection, preprocessing estimation, hyperparameter optimization, and classification threshold selection were completed before the independent evaluation.

| Model | Average Precision ↑ | ROC-AUC ↑ | Brier Score ↓ |
|---|---:|---:|---:|
| Constant Probability | 0.2366 | 0.5000 | 0.1807 |
| Historical Route Baseline | 0.2754 | 0.5658 | 0.1796 |
| **Random Forest** | **0.3593** | **0.6474** | **0.1719** |

The final model achieved:

- **51.84% relative improvement in Average Precision** over the constant probability baseline.
- **30.44% relative improvement in Average Precision** over the historical route baseline.
- **4.86% reduction in Brier Score** compared with the constant probability baseline.
- **17.57% reduction in hypothetical decision penalties** compared with a policy that never issues disruption warnings.

Both predefined predictive success criteria were satisfied on the independent test population.

![Independent Baseline Performance](artifacts/final_evaluation/figures/independent_baseline_performance.png)

These results demonstrate that scheduled flight characteristics and historical disruption patterns contain useful predictive information, although substantial uncertainty remains.

## 3. Interactive Application

FlightPulse includes an interactive Streamlit application that allows users to estimate the disruption probability of a scheduled flight.

The application provides:

- Flight-specific disruption probability estimates.
- Cost-sensitive disruption warnings.
- Historical carrier, airport, and route disruption rates.
- Model performance visualizations.
- Independent evaluation results.
- Information about the model's methodology and limitations.

The application uses the frozen, pretrained Random Forest model and its associated preprocessing components. Retraining is not required to generate predictions.

**Live application:** Deployment link to be added.

## 4. Problem Formulation

FlightPulse formulates flight disruption prediction as a binary classification problem.

A flight is considered disrupted if at least one of the following conditions is satisfied:

- Arrival delay of 15 minutes or more.
- Flight cancellation.
- Flight diversion.

The target variable is defined as:

```text
IS_DISRUPTED = 1 if the flight is delayed, cancelled, or diverted
IS_DISRUPTED = 0 otherwise
```

Records with unresolved outcome information are excluded when their disruption status cannot be determined reliably.

The model estimates the conditional probability of disruption given the available flight characteristics:

```text
P(IS_DISRUPTED = 1 | X)
```

The intended prediction horizon is three hours before scheduled departure.

Only scheduled flight information and historical statistics are used as predictors. Actual departure times, realized delays, cancellation outcomes, and other post-departure information are excluded from the model inputs.

## 5. Dataset

### Data Source

FlightPulse uses the Reporting Carrier On-Time Performance dataset published by the U.S. Department of Transportation's Bureau of Transportation Statistics (BTS).

**Official source:** [BTS TranStats](https://www.transtats.bts.gov/)

**Kaggle dataset:** Publication link to be added.

The dataset contains historical records of reported U.S. domestic nonstop flight operations, including:

- Scheduled and actual flight times.
- Airline and airport identifiers.
- Flight distances.
- Arrival and departure delays.
- Cancellations and diversions.
- Operational characteristics.

### Data Coverage

| Dataset population | Period | Records |
|---|---|---:|
| Original collected dataset | Oct 1987 – Dec 2025 | 230,890,013 |
| Cleaned development archive | Oct 1987 – Dec 2024 | 223,888,039 |
| Feature engineering population | Jan 2018 – Dec 2024 | 45,967,734 |
| Final training population | Jan 2024 – Oct 2024 | 5,913,096 |
| Independent test population | Jan 2025 – Dec 2025 | 7,001,618 |

Different historical periods serve different purposes throughout the project. The complete historical archive supports data understanding and validation, while more recent observations are used for feature engineering and model development.

## 6. Project Architecture

```mermaid
flowchart TD
    A[BTS Historical Flight Data] --> B[Automated Data Acquisition]
    B --> C[Raw Monthly CSV Files]
    C --> D[Data Validation and Cleaning]
    D --> E[Partitioned Parquet Storage]
    E --> F[Exploratory Data Analysis]
    F --> G[Feature Engineering]
    G --> H[Temporal Preprocessing]
    H --> I[Baseline Models]
    H --> J[Candidate ML Models]
    J --> K[Training Window Selection]
    K --> L[Hyperparameter Optimization]
    I --> M[Model Comparison]
    L --> M
    M --> N[Classification Threshold Selection]
    N --> O[Final Model Refitting]
    O --> P[Frozen Model Artifact]
    P --> Q[Independent 2025 Evaluation]
    P --> R[Inference Pipeline]
    R --> S[Streamlit Application]
```

The workflow separates data acquisition, deterministic feature engineering, fitted preprocessing, model development, independent evaluation, and application inference.

## 7. Data Engineering

Processing more than 230 million flight records required a memory-conscious data engineering approach.

### Data Acquisition

An automated Playwright-based acquisition pipeline was developed to retrieve monthly historical flight records from BTS TranStats.

The acquisition workflow supports:

- Concurrent monthly downloads.
- Retry handling.
- Historical file organization.
- Unique monthly filenames.
- Automated extraction.

### Data Validation

The collected data underwent extensive validation, including:

- Monthly file completeness.
- Schema consistency.
- Duplicate period detection.
- Malformed record detection.
- Data type compatibility.
- Missing value analysis.
- Domain and temporal consistency.
- Target variable consistency.
- Row-count reconciliation.

### Storage and Processing

The validated data was converted into partitioned Parquet files to improve storage efficiency and analytical performance.

DuckDB, PyArrow, and chunk-based processing were used to manage large historical populations without requiring the complete dataset to be loaded into memory.

```text
data/
├── raw/
├── interim/
└── processed/
    ├── eda/
    │   └── year=YYYY/month=MM/
    └── features/
        └── year=YYYY/month=MM/
```

## 8. Feature Engineering

The final model uses 19 features derived from scheduled flight information and historical disruption statistics.

| Feature group | Number of features |
|---|---:|
| Flight distance and scheduled duration | 2 |
| Scheduled departure and arrival timing | 6 |
| Calendar characteristics | 3 |
| Historical disruption rates | 4 |
| Seasonal indicators | 4 |
| **Total** | **19** |

### Historical Disruption Encoding

Historical disruption rates are constructed for four high-cardinality categorical variables:

- Operating airline.
- Origin airport.
- Destination airport.
- Origin–destination route.

Smoothed historical rates are calculated using:

```text
Smoothed rate = (D + α × p_global) / (N + α)
```

Where:

- D is the historical number of disruptions for a category.
- N is the historical number of flights for that category.
- p_global is the overall historical disruption rate.
- α is the smoothing parameter, set to 100.

Smoothing reduces the instability of estimates for categories with limited historical observations.

Previously unseen categories are assigned the global historical disruption rate.

### Temporal Features

Scheduled departure and arrival times are represented using both hour-based and cyclical features.

```text
time_sin = sin(2π × hour / 24)
time_cos = cos(2π × hour / 24)
```

This representation preserves the cyclical relationship between times near midnight.

Additional calendar features capture weekday, month, weekend status, and season.

## 9. Experimental Design

A chronological experimental design was adopted to reflect the temporal nature of flight operations and reduce the risk of data leakage.

| Period | Purpose |
|---|---|
| 2018–2022 | Historical information and training development |
| 2023 | Temporal cross-validation and hyperparameter optimization |
| 2024 | Development validation, model comparison, and threshold selection |
| 2025 | Independent final evaluation |

The project uses several safeguards against information leakage:

- Chronological training and evaluation periods.
- Historical encodings constructed from earlier observations.
- A conservative two-month historical data availability buffer.
- Preprocessing parameters estimated from eligible training data.
- Exclusion of post-departure predictors.
- Final model and threshold freezing before independent evaluation.

The two-month buffer is a conservative modeling assumption intended to account for potential reporting delays. It does not represent a verified guarantee of actual BTS publication timing.

## 10. Model Development

Three machine learning algorithms were evaluated.

| Algorithm | Motivation |
|---|---|
| Logistic Regression | Interpretable linear probabilistic benchmark |
| Random Forest | Nonlinear relationships and feature interactions |
| LightGBM | Efficient gradient-boosted decision trees |

Two additional reference models were implemented:

1. Constant probability baseline.
2. Historical route disruption-rate baseline.

### Training Window Selection

Alternative historical training windows of 12 and 24 nominal months were compared to investigate the trade-off between historical sample size and relevance to more recent flight operations.

A nominal 12-month training window was selected. After applying the two-month availability buffer, the final model used ten eligible months of training observations.

### Hyperparameter Optimization

Hyperparameter optimization was performed using four chronological validation folds covering 2023.

A total of 64 model fits were completed.

Average Precision was used as the primary model selection metric because the disruption outcome is imbalanced and the project focuses on identifying flights with elevated disruption risk.

### Final Development Comparison

| Model | Average Precision | ROC-AUC | Brier Score |
|---|---:|---:|---:|
| Logistic Regression | 0.3269 | 0.6301 | 0.1666 |
| LightGBM | 0.3406 | 0.6480 | 0.1638 |
| **Random Forest** | **0.3476** | **0.6551** | **0.1628** |

Random Forest was selected because it achieved the strongest overall predictive performance on the development validation population.

## 11. Final Model Configuration

| Hyperparameter | Selected value |
|---|---|
| Number of estimators | 100 |
| Maximum tree depth | 15 |
| Minimum samples per leaf | 20 |
| Maximum features | sqrt |
| Bootstrap | True |
| Class weighting | None |
| Random state | 42 |

The final model was refitted using 5,913,096 eligible observations from January through October 2024.

The fitted model, preprocessing components, historical mappings, feature configuration, decision threshold, and training metadata were packaged into a single serialized artifact.

The final artifact was reloaded and verified before independent evaluation. A SHA-256 checksum was generated to support artifact integrity verification.

## 12. Cost-Sensitive Decision Policy

A predicted probability does not automatically determine whether a disruption warning should be issued.

FlightPulse uses a cost-sensitive decision policy that assigns different hypothetical penalties to classification errors.

| Error | Relative penalty |
|---|---:|
| False positive | 1 |
| False negative | 3 |

Missing a disrupted flight is therefore assumed to be three times more costly than issuing an unnecessary warning.

The decision threshold was selected using the 2024 development validation population.

```text
Selected threshold ≈ 0.251732

Issue warning if:
P(disruption) ≥ selected threshold
```

The threshold was frozen before the independent evaluation and was not adjusted using 2025 outcomes.

The penalty configuration represents an illustrative decision scenario rather than empirically measured financial or operational costs.

## 13. Independent Evaluation

The final model was evaluated on 7,001,618 flights from January through December 2025.

The independent population contained:

| Outcome | Flights |
|---|---:|
| Disrupted | 1,656,772 |
| Non-disrupted | 5,344,846 |
| Total | 7,001,618 |
| Disruption prevalence | 23.66% |

### Discrimination Performance

![Discrimination Curves](artifacts/final_evaluation/figures/independent_discrimination_curves.png)

The final model outperformed both reference models in Average Precision and ROC-AUC.

Its Average Precision was approximately 1.52 times the independent disruption prevalence.

### Classification Performance

At the frozen decision threshold:

| Metric | Result |
|---|---:|
| Precision | 35.04% |
| Recall | 46.00% |
| Specificity | 73.56% |
| F1-score | 39.77% |
| Accuracy | 67.04% |
| Balanced accuracy | 59.78% |
| Warning rate | 31.07% |

![Confusion Matrix](artifacts/final_evaluation/figures/independent_confusion_matrix.png)

### Probability Calibration

![Probability Calibration](artifacts/final_evaluation/figures/independent_probability_calibration.png)

The model achieved a Brier Score of 0.1719 and demonstrated improved probabilistic accuracy relative to both baselines.

However, calibration analysis identified some systematic underestimation of disruption probabilities, highlighting an opportunity for future improvement.

### Decision Policy Evaluation

| Decision policy | Total hypothetical penalty |
|---|---:|
| Never issue warnings | 4,970,316 |
| Always issue warnings | 5,344,846 |
| Default threshold of 0.50 | 4,877,837 |
| **Frozen optimized threshold** | **4,097,185** |

![Decision Policy Evaluation](artifacts/final_evaluation/figures/independent_decision_policy_costs.png)

The frozen threshold achieved the lowest penalty among the evaluated policies.

These improvements represent reductions in hypothetical relative penalties, not measured financial savings.

## 14. Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data acquisition | Playwright |
| Data processing | Pandas, NumPy, DuckDB, PyArrow, Polars |
| Machine learning | Scikit-learn, LightGBM |
| Statistical analysis | SciPy, Statsmodels |
| Visualization | Matplotlib, Seaborn, Plotly |
| Application development | Streamlit |
| Model serialization | Joblib |
| Research environment | JupyterLab |
| Version control | Git, GitHub, Git LFS |

## 15. Repository Structure

```text
FlightPulse/
├── .streamlit/
│   └── config.toml
├── artifacts/
│   ├── final_model/
│   └── final_evaluation/
│       └── figures/
├── docs/
├── notebooks/
│   ├── 01_data_ingestion_and_understanding.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_model_development.ipynb
│   └── 05_final_model_refitting_and_evaluation.ipynb
├── src/
│   └── flightpulse/
│       └── ingestion/
│           ├── download_bts_async.py
│           ├── extract_bts.py
│           └── inspect_transtats.py
├── app.py
├── inference.py
├── requirements.txt
├── .gitattributes
├── .gitignore
└── README.md
```

Large datasets, intermediate models, individual flight predictions, and temporary research artifacts are excluded from the repository.

The final model is distributed using Git Large File Storage.

## 16. Installation

### Prerequisites

- Python 3.11
- Git
- Git LFS

### Clone the Repository

```bash
git lfs install
git clone https://github.com/Laalahmi/FlightPulse.git
cd FlightPulse
git lfs pull
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

On Windows:

```cmd
.venv\Scripts\activate
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 17. Run the Application

Launch the Streamlit application from the project root:

```bash
streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

The application uses the pretrained model included in the repository. Historical raw datasets are not required to run the application.

## 18. Reproducing the Research

The research workflow is organized into five sequential Jupyter notebooks.

| Notebook | Purpose |
|---|---|
| 01 | Data ingestion, validation, understanding, and cleaning |
| 02 | Exploratory data analysis |
| 03 | Deterministic feature engineering |
| 04 | Experimental design, preprocessing, model development, optimization, and selection |
| 05 | Final model refitting, artifact freezing, and independent evaluation |

### Step 1 — Obtain the Dataset

The historical dataset can be obtained through either:

- The original BTS data acquisition scripts included in the repository.
- The FlightPulse historical dataset on Kaggle, once published.

For automated BTS acquisition, install the Playwright browser:

```bash
python -m playwright install chromium
```

The ingestion scripts are located in:

```text
src/flightpulse/ingestion/
```

Place the extracted monthly CSV files in the expected raw data directory, preserving the unique monthly filenames.

### Step 2 — Launch JupyterLab

```bash
jupyter lab
```

### Step 3 — Execute the Notebooks

Execute notebooks 01 through 05 in their specified order.

The notebooks generate the required processed datasets, fitted preprocessing components, intermediate models, experimental results, and final evaluation artifacts.

The complete workflow requires substantial storage, computational resources, and execution time. The pretrained model and retained notebook outputs provide a more convenient alternative for users interested in inspecting the results or running the application.

A complete reproduction from a fresh environment has not yet been independently verified.

## 19. Limitations

FlightPulse is a research prototype rather than a production-ready operational forecasting system.

Its principal limitations include:

- The absence of real-time weather, aircraft rotation, air traffic, and airport congestion information.
- Limited discrimination despite improvements over historical baselines.
- Remaining probability calibration errors.
- A composite target that combines different types of flight disruptions.
- A fixed historical mapping during independent evaluation.
- Hypothetical rather than empirically measured classification penalties.
- Unverified historical data publication timing assumptions.
- Independent evaluation focused primarily on aggregate annual performance, without completing the originally planned temporal and subgroup performance diagnostics.

At the selected operating threshold, the model misses approximately 54% of disrupted flights. Approximately 65% of issued warnings correspond to flights that are not ultimately disrupted.

Predictions should therefore be interpreted as probabilistic risk estimates rather than definitive forecasts.

## 20. Future Improvements

Potential extensions include:

- Integration of historical and forecast weather data.
- Aircraft rotation and inbound flight information.
- Dynamic airport congestion indicators.
- Rolling historical disruption features.
- Separate models for delays, cancellations, and diversions.
- Probability calibration using dedicated validation data.
- Periodic model retraining and monitoring.
- More comprehensive temporal and subgroup evaluation.
- Integration with real-time flight information services.
- Deployment through a dedicated prediction API.

## 21. Author

**Mohammed Laalahmi**

Master of Data Science — Memorial University of Newfoundland

Interests: Data Engineering, Machine Learning, Business Intelligence, and Applied Data Science.

[GitHub Profile](https://github.com/Laalahmi)

## 22. Acknowledgments

This project was developed as part of graduate-level coursework in Practical Machine Learning at Memorial University of Newfoundland.

The historical flight data was provided by the U.S. Department of Transportation's Bureau of Transportation Statistics.

The project also benefited from open-source Python libraries, technical documentation, and AI-assisted research, problem understanding, debugging, and code development.

---

**FlightPulse — From historical flight data to actionable probabilistic insights.**