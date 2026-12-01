"""
WasteSignal - app.py
Flask application for the DS432 Homework 2.
"""

import math
import os
from datetime import date, datetime

import joblib
import pandas as pd
from flask import Flask, jsonify, redirect, render_template, request, url_for
from flask_sqlalchemy import SQLAlchemy

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)

# ---------- Database (Flask-SQLAlchemy + SQLite) ----------
os.makedirs(app.instance_path, exist_ok=True)
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///" + os.path.join(app.instance_path, "waste_signal.db")
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
db = SQLAlchemy(app)


class ProductRecord(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    product_name = db.Column(db.String(50), nullable=False)
    product_type = db.Column(db.String(30), nullable=False)
    remaining_quantity = db.Column(db.Float, nullable=False)
    expiry_date = db.Column(db.Date, nullable=False)
    usage_rate = db.Column(db.String(10), nullable=False)
    predicted_risk = db.Column(db.String(10), nullable=False)


with app.app_context():
    db.create_all()

# ---------- ML model ----------
model = joblib.load(os.path.join(BASE_DIR, "model", "waste_model.joblib"))

PRODUCT_TYPES = ["Dairy", "Fruits and Vegetables", "Bakery", "Packaged Food", "Other"]
USAGE_RATES = ["High", "Medium", "Low"]

SUGGESTIONS = {
    "High": "You may not finish it in time. Use it today, share it, or freeze it if possible.",
    "Medium": "Plan to use this product in your next few meals before it expires.",
    "Low": "You are likely to use it before it expires. Keep your normal usage.",
}


def predict_risk(product_type, remaining_quantity, days_until_expiry, usage_rate):
    row = pd.DataFrame([{
        "product_type": product_type,
        "remaining_quantity": remaining_quantity,
        "days_until_expiry": days_until_expiry,
        "usage_rate": usage_rate,
    }])
    return str(model.predict(row)[0])


# ---------- Server-side validation ----------
def check_common(product_type, quantity_value, usage_rate, errors):
    if not product_type:
        errors.append("Product type is required.")
    elif product_type not in PRODUCT_TYPES:
        errors.append("Product type must be one of: " + ", ".join(PRODUCT_TYPES) + ".")

    quantity = None
    if quantity_value is None or str(quantity_value).strip() == "":
        errors.append("Remaining quantity is required.")
    else:
        try:
            quantity = float(quantity_value)
            if not math.isfinite(quantity) or quantity <= 0 or quantity > 1000:
                errors.append("Remaining quantity must be a number greater than 0 and at most 1000.")
        except (TypeError, ValueError):
            errors.append("Remaining quantity must be a number.")

    if not usage_rate:
        errors.append("Usage rate is required.")
    elif usage_rate not in USAGE_RATES:
        errors.append("Usage rate must be High, Medium or Low.")

    return quantity


def validate_form(form):
    errors = []
    product_name = form.get("productName", "").strip()
    product_type = form.get("productType", "")
    usage_rate = form.get("usageRate", "")

    if product_name == "":
        errors.append("Product name is required.")
    elif len(product_name) > 50:
        errors.append("Product name must be 50 characters or less.")

    quantity = check_common(product_type, form.get("remainingQuantity"), usage_rate, errors)

    expiry_text = form.get("expiryDate", "")
    expiry = None
    if expiry_text == "":
        errors.append("Expiry date is required.")
    else:
        try:
            expiry = datetime.strptime(expiry_text, "%Y-%m-%d").date()
            days_left = (expiry - date.today()).days
            if days_left < 0:
                errors.append("This product has already expired. Please enter a future expiry date.")
            elif days_left > 365:
                errors.append("Expiry date must be within one year from today.")
        except ValueError:
            errors.append("Expiry date is not a valid date.")

    data = {
        "product_name": product_name,
        "product_type": product_type,
        "remaining_quantity": quantity,
        "expiry_date": expiry,
        "usage_rate": usage_rate,
    }
    return errors, data


# ---------- Pages ----------
@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        errors, data = validate_form(request.form)
        if errors:
            return render_template(
                "index.html", errors=errors, form=request.form, record=None,
                product_types=PRODUCT_TYPES,
            ), 400

        days_left = (data["expiry_date"] - date.today()).days
        risk = predict_risk(data["product_type"], data["remaining_quantity"], days_left, data["usage_rate"])
        record = ProductRecord(predicted_risk=risk, **data)
        db.session.add(record)
        db.session.commit()
        return redirect(url_for("home", saved=record.id))

    record = None
    saved_id = request.args.get("saved", type=int)
    if saved_id:
        record = db.session.get(ProductRecord, saved_id)
    suggestion = SUGGESTIONS.get(record.predicted_risk) if record else None
    return render_template(
        "index.html", errors=[], form={}, record=record, suggestion=suggestion,
        product_types=PRODUCT_TYPES,
    )


@app.route("/records")
def records():
    all_records = ProductRecord.query.order_by(ProductRecord.id).all()
    return render_template("records.html", records=all_records)


@app.route("/about")
def about():
    return render_template("about.html")


# ---------- API ----------
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be JSON."}), 400

    errors = []
    product_type = payload.get("product_type")
    usage_rate = payload.get("usage_rate")
    quantity = check_common(product_type, payload.get("remaining_quantity"), usage_rate, errors)

    days_value = payload.get("days_until_expiry")
    days_left = None
    if days_value is None or isinstance(days_value, bool):
        errors.append("days_until_expiry is required.")
    else:
        try:
            days_left = int(days_value)
            if days_left < 0 or days_left > 365:
                errors.append("days_until_expiry must be between 0 and 365.")
        except (TypeError, ValueError):
            errors.append("days_until_expiry must be a whole number.")

    if errors:
        return jsonify({"error": "Invalid input.", "details": errors}), 400

    return jsonify({"prediction": predict_risk(product_type, quantity, days_left, usage_rate)})


if __name__ == "__main__":
    app.run(debug=True)
