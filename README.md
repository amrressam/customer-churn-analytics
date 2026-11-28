# Customer Churn Analytics & Prediction

An end-to-end **data engineering + machine learning** project on the Telco Customer Churn dataset:
an ETL pipeline loads cleaned data into **SQL Server**, SQL queries power a business analytics dashboard,
and a **scikit-learn** model predicts which customers are likely to leave — with a per-customer
**SHAP** explanation — all served in a **Streamlit** app.

---

## 1. Business problem

A telecom company loses about **1 in 4 customers** (26.54% churn). Winning a new customer typically
costs more than keeping an existing one, so the business wants to:

1. **Understand** which customer segments churn the most, and
2. **Identify individual at-risk customers early** so the retention team can contact them
   (discounts, contract upgrades, support) before they leave.

## 2. Objectives

- Build a reproducible ETL pipeline from the raw CSV into a relational database.
- Answer the key business questions with SQL.
- Train and compare churn models, and choose a decision threshold that fits the retention use case.
- Explain each prediction so it can be trusted and acted on.
- Deliver everything in one interactive application, with automated tests.

## 3. Technologies

| Area | Tools |
|---|---|
| Language | Python 3.14 |
| Data processing | pandas, NumPy |
| Database | Microsoft SQL Server, SQLAlchemy, pyodbc |
| Machine learning | scikit-learn (Pipeline, ColumnTransformer, Logistic Regression, Random Forest) |
| Explainability | SHAP (`LinearExplainer`) |
| Application | Streamlit, Plotly |
| Testing | pytest, Streamlit `AppTest` |

## 4. Architecture

```mermaid
flowchart LR
    CSV[(Telco CSV)] --> E[extract.py] --> T[transform.py] --> L[load.py] --> DB[(SQL Server<br/>dbo.TelcoChurn)]
    DB --> Q[dashboard_data.py<br/>SQL analytics] --> APP[Streamlit app.py]
    DB --> R[read_from_sql.py] --> TR[train_model.py] --> ART[[models/churn_model.joblib<br/>model + threshold + metadata]]
    ART --> APP
    APP --> V[validation.py]
    APP --> X[explainability.py<br/>SHAP]
```

```text
customer-churn-analytics/
├── app.py                    # Streamlit entry point (Analytics + Prediction pages)
├── explore_data.py           # Initial exploratory analysis of the raw CSV
├── sql/
│   └── create_database.sql   # Creates CustomerChurnDB and dbo.TelcoChurn
├── src/
│   ├── extract.py            # E: read raw CSV
│   ├── transform.py          # T: clean + data-quality checks
│   ├── load.py               # L: idempotent load into SQL Server
│   ├── pipeline.py           # Runs Extract -> Transform -> Load
│   ├── database.py           # SQL Server connection (configured by environment variables)
│   ├── read_from_sql.py      # Reads training data from SQL Server
│   ├── dashboard_data.py     # SQL queries behind the analytics page
│   ├── train_model.py        # Model comparison, threshold analysis, final training
│   ├── model_artifact.py     # Saves/loads/validates the model artifact; applies threshold
│   ├── validation.py         # Input validation (errors vs. warnings)
│   ├── explainability.py     # SHAP explanations for single predictions
│   └── ui.py                 # Styling, charts and UI components
├── models/churn_model.joblib # Trained model artifact used by the app
├── tests/                    # pytest suite
├── data/                     # Place the raw CSV here (not committed)
├── requirements.txt
└── requirements-dev.txt
```

## 5. Dataset

[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) — an IBM sample
dataset of a fictional telecom provider.

- **7,043 customers**, 21 columns: `customerID`, **19 input features**, and the target `Churn` (Yes/No)
- Features cover demographics (gender, senior citizen, partner, dependents), services
  (phone, internet, add-ons such as online security and tech support, streaming), and account
  information (tenure, contract, billing, payment method, monthly and total charges)
- **Churn rate: 26.54%** (1,869 churned customers) — moderately imbalanced

> The dataset is **not redistributed** in this repository (`data/*.csv` is git-ignored).
> Download it from the source above and review its terms of use.

## 6. Data cleaning

Exploration (`explore_data.py`) found one data-quality issue: `TotalCharges` is stored as text, and
**11 values are blank**. All 11 belong to customers with **tenure = 0**, i.e. new customers who have
not been billed yet, so the blanks are replaced with **0** rather than dropped or imputed.

`transform.py` enforces this rule safely — it **fails loudly** instead of guessing if:
- a blank `TotalCharges` belongs to a customer with tenure > 0,
- a non-blank value cannot be converted to a number,
- customer IDs are duplicated, `Churn` is not Yes/No, or any numeric value is negative,
- any missing values remain after cleaning.

## 7. ETL pipeline

```bash
python -m src.pipeline
```

| Step | Module | What it does |
|---|---|---|
| Extract | `extract.py` | Reads the CSV; checks the file exists and is not empty |
| Transform | `transform.py` | Cleans `TotalCharges` and validates business rules (above) |
| Load | `load.py` | Loads into `dbo.TelcoChurn` and verifies the row count |

The load step is **idempotent**: if the table is empty it inserts the data; if it already contains
exactly the same customer IDs it skips the insert (re-running never creates duplicates); if it contains
*different* IDs it stops rather than mixing datasets. The table itself enforces a primary key on
`customerID` and CHECK constraints on tenure, charges and churn values (`sql/create_database.sql`).

## 8. SQL analysis and business insights

All dashboard figures are computed **in SQL Server** (`src/dashboard_data.py`), not in pandas.

**Contract type** — the strongest churn signal

| Contract | Customers | Churn rate |
|---|---:|---:|
| Month-to-month | 3,875 | **42.71%** |
| One year | 1,473 | 11.27% |
| Two year | 1,695 | 2.83% |

**Tenure** — risk is concentrated in the first months

| Tenure | Customers | Churn rate |
|---|---:|---:|
| 0–6 months | 1,481 | **52.94%** |
| 7–12 months | 705 | 35.89% |
| 13–24 months | 1,024 | 28.71% |
| 25–48 months | 1,594 | 20.39% |
| 49–72 months | 2,239 | 9.51% |

**Payment method**

| Payment method | Customers | Churn rate |
|---|---:|---:|
| Electronic check | 2,365 | **45.29%** |
| Mailed check | 1,612 | 19.11% |
| Bank transfer (automatic) | 1,544 | 16.71% |
| Credit card (automatic) | 1,522 | 15.24% |

**What this means for the business**
- Month-to-month customers churn **15× more** than two-year customers → incentives to move customers
  onto longer contracts are the most promising retention lever.
- Over half of customers in their **first six months** leave → onboarding and early check-ins matter most.
- Electronic-check payers churn about 3× more than automatic-payment customers. This is a correlation:
  78% of electronic-check customers are on month-to-month contracts (vs. 43% of other customers), so the
  effect should be tested (e.g. promoting auto-pay) rather than assumed to be causal.

## 9. Machine learning methodology

Training data is read **from SQL Server**, so the model learns from the same cleaned, validated data
the dashboard reports on.

```bash
python -m src.train_model
```

1. **Split** (stratified, `random_state=42`): 60% train (4,225) / 20% validation (1,409) / 20% test (1,409).
2. **Preprocessing** inside a scikit-learn `Pipeline`, so exactly the same transformations are applied
   during training and in the app:
   - 15 categorical features → `OneHotEncoder(handle_unknown="ignore")`
   - 4 numerical features → `StandardScaler` (Logistic Regression) / unscaled (Random Forest)
3. **Model comparison** and **threshold selection** on the validation set only.
4. **Final model** refit on train + validation and evaluated **once** on the untouched test set.
5. **One artifact** (`models/churn_model.joblib`) is saved containing the fitted pipeline, decision
   threshold, feature columns, model name, test metrics, training timestamp, scikit-learn version and a
   SHAP background sample. The app loads only this file, validates its contents, and reloads it
   automatically when it changes — so retraining can never leave the app on a stale model.

## 10. Model comparison (validation set, threshold 0.50)

| Model | ROC-AUC | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| **Logistic Regression** | **0.8225** | 0.7842 | 0.6087 | 0.5241 | 0.5632 |
| Random Forest (300 trees, balanced) | 0.8001 | 0.7502 | 0.5250 | 0.6176 | 0.5676 |

**Logistic Regression was selected**: it ranks customers better (higher ROC-AUC), and it is simpler,
faster and directly interpretable. Random Forest's higher recall at 0.50 does not reflect better
ranking (its ROC-AUC is lower); Logistic Regression reaches higher recall by lowering the decision
threshold (next section).

## 11. Threshold optimization (Logistic Regression, validation set)

By default a model labels a customer "churn" when the probability is ≥ 0.50. For retention, **missing
a churner** (lost customer) is usually more costly than **a false alarm** (an unnecessary retention
offer), so lower thresholds were compared:

| Threshold | Precision | Recall | F1 | False positives | False negatives |
|---:|---:|---:|---:|---:|---:|
| **0.30** | 0.518 | **0.738** | 0.609 | 257 | **98** |
| 0.40 | 0.569 | 0.660 | 0.611 | 187 | 127 |
| 0.50 | 0.609 | 0.524 | 0.563 | 126 | 178 |
| 0.60 | 0.658 | 0.385 | 0.486 | 75 | 230 |

**0.30 was selected**: it catches the most churners while still keeping roughly one in two flagged
customers a true churner. F1 is nearly identical at 0.30 and 0.40; 0.30 was preferred because recall
is the business priority.

## 12. Final evaluation (held-out test set, 1,409 customers)

**ROC-AUC: 0.8431**

| Metric | Threshold 0.50 | **Threshold 0.30 (selected)** |
|---|---:|---:|
| Accuracy | 79.21% | 76.44% |
| Precision | 63.19% | **53.93%** |
| Recall | 51.87% | **77.01%** |
| F1-score | 56.98% | 63.44% |
| Churners caught (TP) | 194 | **288** |
| Churners missed (FN) | 180 | **86** |
| False alarms (FP) | 113 | 246 |

**What the metrics mean in business terms**
- **ROC-AUC 0.84** — if you pick one customer who churned and one who stayed, the model gives the
  churner the higher risk score 84% of the time. It measures how well the model *ranks* risk,
  independent of the threshold.
- **Recall 77%** — of the 374 test customers who actually left, the model flags **288**. At the default
  0.50 threshold it would flag only 194; the lower threshold finds **94 more churners**.
- **Precision 54%** — of the customers flagged for retention, a little more than **half really were
  about to leave**. The price of the extra 94 churners is 133 additional false alarms — acceptable when
  a retention contact is cheap compared with a lost customer.
- **Accuracy** drops slightly (79% → 76%) — expected and acceptable: with 26.5% churn, accuracy rewards
  predicting "stays" and is not the right metric for this problem.

If retention offers become expensive, the threshold can be raised (e.g. 0.40) to trade recall for
precision; the table in section 11 shows the trade-off.

## 13. SHAP explainability

Every prediction in the app includes a **"Why this prediction?"** section showing which customer
attributes push the risk **up** or **down**, using the original field names (e.g. *Contract type =
Month-to-month*, *Tenure (months) = 1*).

How it works (`src/explainability.py`):
- It explains **the same fitted pipeline** used for the prediction: the customer is transformed by the
  pipeline's own preprocessor and explained with `shap.LinearExplainer` on the pipeline's own
  Logistic Regression.
- One-hot columns are summed back to the original feature, so each of the 19 fields gets one value.
- Values are in **log-odds** relative to an average customer profile. For a linear model they are
  **exact**: baseline + contributions = the model's prediction. This is verified in the test suite
  (difference < 10⁻⁹).

Contributions describe how the *model* reasons, **not causes** of churn.

## 14. Application

```bash
streamlit run app.py
```

- **Customer Analytics** — KPIs (customers, churned, churn rate, average monthly charges) and churn by
  contract, tenure and payment method, queried live from SQL Server.
- **Churn Prediction** — enter a customer profile and get the churn probability, the classification at
  the 30% threshold, and the SHAP explanation. Inputs are validated first:
  - **Errors block the prediction** — values outside allowed ranges (tenure 0–72, monthly charges
    $1–$200, total charges $0–$20,000), invalid categories, or inconsistent services (e.g. internet
    add-ons without internet service).
  - **Warnings allow the prediction** — e.g. total charges that do not fit tenure × monthly charges,
    or monthly charges outside the range seen in training. (All 7,043 real customers pass validation
    with zero errors; only 2 trigger a warning.)

### Screenshots

<!-- Add screenshots to docs/screenshots/ and uncomment:
![Customer Analytics](docs/screenshots/analytics.png)
![Churn Prediction](docs/screenshots/prediction.png)
![SHAP explanation](docs/screenshots/explanation.png)
-->
_Screenshots to be added._

## 15. Installation

**Prerequisites**
- Python 3.14 (the pinned versions in `requirements.txt` were tested with 3.14)
- Microsoft SQL Server (any edition, e.g. Developer/Express) and
  [ODBC Driver 18 or 17 for SQL Server](https://learn.microsoft.com/sql/connect/odbc/download-odbc-driver-for-sql-server)

```bash
git clone https://github.com/<your-username>/customer-churn-analytics.git
cd customer-churn-analytics

python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements-dev.txt
```

**Database connection** — configured with environment variables (nothing is stored in the code):

| Variable | Default | Purpose |
|---|---|---|
| `CHURN_DB_SERVER` | `localhost` | SQL Server instance, e.g. `localhost\SQLEXPRESS` |
| `CHURN_DB_NAME` | `CustomerChurnDB` | Database name |
| `CHURN_DB_USER` / `CHURN_DB_PASSWORD` | *(unset)* | SQL login; if unset, Windows Authentication is used |

```powershell
$env:CHURN_DB_SERVER = "localhost\SQLEXPRESS"   # only if not the default instance
```

## 16. Running the project

```bash
# 1. Create the database and table (once)
sqlcmd -S localhost -E -i sql/create_database.sql

# 2. Download the dataset to data/Telco-Customer-Churn.csv, then run the ETL pipeline
python -m src.pipeline

# 3. (Optional) Retrain the model — overwrites models/churn_model.joblib
python -m src.train_model

# 4. Start the app
streamlit run app.py

# 5. Run the tests
pytest
```

The trained model is committed, so the **Prediction page works without SQL Server**; the Analytics page
and retraining require the database.

**Tests** (`tests/`, 71 tests) cover input validation, model artifact loading, prediction and threshold
logic, SHAP correctness, the ETL steps (loading is tested against a temporary SQLite database, including
duplicate handling), and both app pages via Streamlit's `AppTest`. Two `integration` tests run against
the real SQL Server and are skipped automatically when it is not reachable.

## 17. Limitations and future improvements

**Limitations**
- The dataset is a single static, fictional snapshot; real churn behaviour changes over time, so a
  production model would need periodic retraining and drift monitoring.
- `tenure` and `TotalCharges` are strongly correlated (TotalCharges ≈ tenure × MonthlyCharges). This does
  not hurt prediction, but their individual coefficients/SHAP values partly offset each other and
  should be read together.
- The threshold was chosen from the recall/precision trade-off, not from actual retention costs, which
  were not available.
- Model probabilities were not explicitly calibrated.
- SHAP values show associations learned by the model, not causal effects.
- The SQL Server setup targets Windows/ODBC; other platforms need the Microsoft ODBC driver and a SQL login.

**Future improvements**
- Choose the threshold from a cost model (cost of a retention offer vs. value of a retained customer).
- Hyperparameter tuning with cross-validation and probability calibration.
- Batch scoring of all customers into a SQL table so the retention team gets a ranked call list.
- Scheduled ETL/retraining and a CI pipeline running the test suite.
