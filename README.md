# WasteSignal – Expiry Waste Risk Estimator

**Public deployment URL:** 

## Group Members

| Student | University ID |
|---|---|
| ليان نايف الحربي | 4451495 |
| لمى عبدالفتاح بعطوط | 4452546 |
| جود نواف الجهني | 4451944 |
| اصايل مشاري الفريدي | 4450840 |

## Team Contribution

| Student | Main Part | Tasks Completed |
|---|---|---|
| ليان نايف الحربي | Flask Setup and Templates | Created the Flask app, moved the pages into templates and the CSS and image into static, added the page routes, wrote the README. |
| لمى عبدالفتاح بعطوط | Form and Server Validation | Changed the form to POST, wrote the server-side input checks and error messages, displayed the result on the Home page. |
| جود نواف الجهني | SQLite Database | Set up Flask-SQLAlchemy with SQLite, created the record model, saved valid records, built the Records page, tested persistence after restart. |
| اصايل مشاري الفريدي | ML Model, API and Deployment | Created the demonstration dataset, trained and evaluated the model, connected it to Flask, built /predict and /health, deployed on Render. |
| All Members | Testing and Evidence | Tested valid and invalid inputs and the API, prepared the evidence PDF. |

## Dataset and Model

- **Dataset:** demonstration dataset created in `train_model.py` (800 rows).
- **Input features:** product_type, remaining_quantity, days_until_expiry, usage_rate
- **Prediction target:** waste_risk (Low, Medium, High)
- **Model:** scikit-learn DecisionTreeClassifier
- **Evaluation:** test accuracy = 87.5%

## How to Run Locally

```
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000

## Deployment (Render)

- Build command: `pip install -r requirements.txt`
- Start command: `gunicorn app:app`
