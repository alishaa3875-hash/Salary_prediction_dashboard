# Employee Salary Intelligence

A dark, interactive Streamlit dashboard for exploring the employee salary dataset and estimating annual salary with a reproducible Linear Regression pipeline.

## Dataset

The notebook references `employee_salary_regression.csv`, but the CSV was not included in the supplied project folder. Add the original dataset in either location:

```text
employee_salary_regression.csv
```

or

```text
data/employee_salary_regression.csv
```

The app expects the notebook's target `annual_salary_usd` and these input columns: `age`, `years_experience`, `education_level`, `job_role`, `city_tier`, `performance_score`, `num_skills`, and `remote_work`. The optional `employee_id` field is ignored for modeling. The app does not generate substitute records.

## Install and run

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Dashboard pages

- **Overview:** dataset-derived KPIs, salary distribution, role/education/city comparisons, experience and performance scatter plots, role distribution donut, numerical correlation heatmap, and calculated business observations.
- **Salary Prediction:** profile form populated from observed categorical values and a USD estimate from the fitted model.
- **Model Performance:** held-out R², MAE, MSE, RMSE, actual vs predicted plot, and prediction error distribution.
- **Dataset Explorer:** search, role/education/city filters, column selection, data types, missing-value information, and an interactive table.

## Modeling details

The app trains a scikit-learn `Pipeline` with a `ColumnTransformer`. Numeric columns are median-imputed and standardized; categorical columns are most-frequent-imputed and one-hot encoded. It uses an 80/20 split with `random_state=42`. Preprocessing is fitted on training rows for evaluation, then a separate fit on all valid labeled records is used for the interactive prediction form. The saved `salary_model.joblib` artifact is generated beside `app.py` when the app runs.

Metrics shown are computed from the actual CSV on its held-out test rows; no scores or dashboard data are hardcoded. Every time the source file changes, Streamlit's data fingerprint refreshes model training and evaluation.
