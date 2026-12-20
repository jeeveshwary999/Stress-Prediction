import os
import json
import uuid
import ast
import re
from datetime import datetime

import pandas as pd
import joblib

from flask import Flask, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from pypdf import PdfReader


# --------------------------------------------------
# FLASK CONFIGURATION
# --------------------------------------------------

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")

MODEL_PATH = os.path.join(OUTPUT_DIR, "best_stress_model.pkl")
REPORT_PATH = os.path.join(OUTPUT_DIR, "biosignal_reports.json")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

ALLOWED_EXTENSIONS = {".csv", ".pdf", ".png", ".jpg", ".jpeg"}


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

model = None

if os.path.exists(MODEL_PATH):
    try:
        model = joblib.load(MODEL_PATH)
        print("Stress prediction model loaded.")
    except Exception as error:
        print("Model loading error:", error)


# --------------------------------------------------
# REPORT STORAGE
# --------------------------------------------------

def load_reports():

    if not os.path.exists(REPORT_PATH):
        return []

    try:
        with open(REPORT_PATH, "r", encoding="utf-8") as file:
            data = json.load(file)

        if isinstance(data, dict):
            return data.get("reports", [])

        return data if isinstance(data, list) else []

    except (json.JSONDecodeError, OSError):
        return []


def save_report(report):

    reports = load_reports()
    reports.insert(0, report)

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        json.dump(reports, file, indent=4)


# --------------------------------------------------
# SIGNAL SUMMARY
# --------------------------------------------------

def empty_summary():

    return {
        "average": None,
        "minimum": None,
        "maximum": None,
        "count": 0
    }


def summarize_signals(values):

    if not values:
        return empty_summary()

    series = pd.Series(values, dtype="float64")

    return {
        "average": round(float(series.mean()), 2),
        "minimum": round(float(series.min()), 2),
        "maximum": round(float(series.max()), 2),
        "count": int(series.count())
    }


# --------------------------------------------------
# EXTRACT NUMBERS
# --------------------------------------------------

def extract_numbers(value):

    if isinstance(value, (list, tuple)):
        items = value

    else:
        text = str(value)

        try:
            parsed = ast.literal_eval(text)
            items = parsed if isinstance(parsed, (list, tuple)) else []

        except (ValueError, SyntaxError):
            items = re.findall(r"-?\d+(?:\.\d+)?", text)

    numbers = []

    for item in items:

        try:
            number = float(item)

            if pd.notna(number):
                numbers.append(number)

        except (ValueError, TypeError):
            continue

    return numbers


# --------------------------------------------------
# FIND SIGNAL COLUMNS
# --------------------------------------------------

def find_signal_column(dataframe, keywords):

    for column in dataframe.columns:

        name = str(column).strip().lower().replace(" ", "_")

        if any(keyword in name for keyword in keywords):

            values = pd.to_numeric(
                dataframe[column],
                errors="coerce"
            ).dropna()

            if not values.empty:
                return values.tolist()

    return []


# --------------------------------------------------
# ANALYZE CSV
# --------------------------------------------------

def analyze_csv(file_path):

    dataframe = pd.read_csv(file_path)

    if dataframe.empty:
        raise ValueError("The CSV file is empty.")

    dataframe.columns = [
        str(column).strip()
        for column in dataframe.columns
    ]

    signals = {
        "ecg": [],
        "eda": [],
        "heart": [],
        "hrv": []
    }

    signals["ecg"] = find_signal_column(
        dataframe,
        ["ecg", "electrocardiogram"]
    )

    signals["eda"] = find_signal_column(
        dataframe,
        ["eda", "electrodermal", "scl_avg", "skin_conductance"]
    )

    signals["heart"] = find_signal_column(
        dataframe,
        ["heart_rate", "heartrate", "bpm", "pulse"]
    )

    signals["hrv"] = find_signal_column(
        dataframe,
        ["hrv", "sdnn", "rmssd"]
    )

    # Extract ECG waveform samples stored as lists in CSV cells.
    if not signals["ecg"]:

        for column in dataframe.columns:

            if "waveform_samples" in column.lower():

                for value in dataframe[column].dropna():
                    signals["ecg"].extend(extract_numbers(value))

                break

    for key in signals:
        signals[key] = signals[key][:2000]

    summary = {
        key: summarize_signals(values)
        for key, values in signals.items()
    }

    return signals, summary


# --------------------------------------------------
# COMBINE ECG AND EDA REPORTS
# --------------------------------------------------

def combine_latest_csv_reports():

    reports = load_reports()

    ecg_report = None
    eda_report = None

    for item in reports:

        if item.get("type") != "CSV Biosignal":
            continue

        summary = item.get("summary", {})

        ecg_count = summary.get("ecg", {}).get("count", 0) or 0
        eda_count = summary.get("eda", {}).get("count", 0) or 0

        if ecg_report is None and ecg_count > 0:
            ecg_report = item

        if eda_report is None and eda_count > 0:
            eda_report = item

        if ecg_report and eda_report:
            break

    if not ecg_report or not eda_report:
        return

    if ecg_report.get("id") == eda_report.get("id"):
        return

    source_ids = sorted([
        ecg_report.get("id", ""),
        eda_report.get("id", "")
    ])

    combined_key = "|".join(source_ids)

    if any(
        item.get("combined_key") == combined_key
        for item in reports
    ):
        return

    ecg_summary = ecg_report.get("summary", {})
    eda_summary = eda_report.get("summary", {})

    combined_summary = {
        "ecg": ecg_summary.get("ecg", empty_summary()),
        "eda": eda_summary.get("eda", empty_summary()),

        "heart": (
            ecg_summary.get("heart", empty_summary())
            if ecg_summary.get("heart", {}).get("count", 0) > 0
            else eda_summary.get("heart", empty_summary())
        ),

        "hrv": (
            ecg_summary.get("hrv", empty_summary())
            if ecg_summary.get("hrv", {}).get("count", 0) > 0
            else eda_summary.get("hrv", empty_summary())
        )
    }

    combined_report = {
        "id": uuid.uuid4().hex,

        "filename": "Combined ECG and EDA report",

        "stored_filename": "",

        "type": "Combined CSV Biosignal",

        "date": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),

        "message": (
            "ECG and EDA summaries combined successfully. "
            "No stress prediction was calculated."
        ),

        "summary": combined_summary,

        "extracted_text": "",

        "combined_key": combined_key,

        "combined_from": [
            ecg_report.get("filename", "ECG CSV"),
            eda_report.get("filename", "EDA CSV")
        ],

        "prediction": None
    }

    save_report(combined_report)

    print("Combined ECG and EDA report created.")


# --------------------------------------------------
# ANALYZE PDF
# --------------------------------------------------

def analyze_pdf(file_path):

    reader = PdfReader(file_path)

    extracted_pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        page_text = page.extract_text()

        if page_text:

            extracted_pages.append(
                f"Page {page_number}:\n{page_text}"
            )

    return "\n\n".join(extracted_pages)


# --------------------------------------------------
# FRONTEND ROUTES
# --------------------------------------------------

@app.route("/")
def home():

    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/<path:filename>")
def frontend_files(filename):

    return send_from_directory(FRONTEND_DIR, filename)


@app.route("/uploads/<path:filename>")
def uploaded_images(filename):

    return send_from_directory(UPLOAD_DIR, filename)


# --------------------------------------------------
# UPLOAD BIOSIGNAL FILE
# --------------------------------------------------

@app.route("/upload-biosignal", methods=["POST"])
def upload_biosignal():

    if "file" not in request.files:
        return jsonify({"error": "No file selected."}), 400

    uploaded_file = request.files["file"]

    if not uploaded_file.filename:
        return jsonify({"error": "Please select a file."}), 400

    original_filename = secure_filename(uploaded_file.filename)

    extension = os.path.splitext(original_filename)[1].lower()

    if extension not in ALLOWED_EXTENSIONS:
        return jsonify({"error": "Unsupported file format."}), 400

    unique_name = uuid.uuid4().hex + "_" + original_filename

    file_path = os.path.join(UPLOAD_DIR, unique_name)

    try:

        uploaded_file.save(file_path)

        signals = {
            "ecg": [],
            "eda": [],
            "heart": [],
            "hrv": []
        }

        summary = {
            key: empty_summary()
            for key in signals
        }

        extracted_text = ""
        report_type = ""
        message = ""

        if extension == ".csv":

            signals, summary = analyze_csv(file_path)

            report_type = "CSV Biosignal"

            message = "CSV uploaded and analyzed successfully."

        elif extension == ".pdf":

            extracted_text = analyze_pdf(file_path)

            report_type = "PDF Report"

            message = (
                "PDF uploaded. Readable text extracted successfully."
                if extracted_text.strip()
                else "PDF uploaded, but no readable text was found."
            )

        else:

            report_type = "ECG Image"

            message = (
                "Image uploaded successfully. "
                "Numerical waveform extraction is not available yet."
            )

        current_date = datetime.now().strftime("%d-%m-%Y %H:%M:%S")

        report = {
            "id": uuid.uuid4().hex,
            "filename": original_filename,
            "stored_filename": unique_name,
            "type": report_type,
            "date": current_date,
            "message": message,
            "summary": summary,
            "extracted_text": extracted_text
        }

        save_report(report)

        if extension == ".csv":
            combine_latest_csv_reports()

        return jsonify({

            "success": True,

            "filename": original_filename,

            "stored_filename": unique_name,

            "file_url": "/uploads/" + unique_name,

            "type": report_type,

            "date": current_date,

            "message": message,

            "signals": signals,

            "summary": summary,

            "extracted_text": extracted_text

        })

    except Exception as error:

        if os.path.exists(file_path):
            os.remove(file_path)

        print("Upload error:", error)

        return jsonify({"error": str(error)}), 500


# --------------------------------------------------
# BIOSIGNAL REPORTS
# --------------------------------------------------

@app.route("/biosignal-reports", methods=["GET"])
def biosignal_reports():

    return jsonify({
        "reports": load_reports()
    })
@app.route("/sample/<int:index>", methods=["GET"])
def get_sample(index):

    try:
        dataset_path = os.path.join(
            OUTPUT_DIR,
            "improved_features.csv"
        )

        df = pd.read_csv(dataset_path)

        if index < 0 or index >= len(df):
            return jsonify({
                "error": "Sample index not found."
            }), 404

        row = df.iloc[index]

        feature_names = [
            "ECG_Mean",
            "ECG_Std",
            "ECG_Min",
            "ECG_Max",
            "Heart_Rate",
            "HRV_SDNN",
            "HRV_RMSSD",
            "EDA_Mean",
            "EDA_Std",
            "EDA_Min",
            "EDA_Max",
            "EDA_Energy",
            "EDA_Changes"
        ]

        features = {
            name: float(row[name])
            for name in feature_names
        }

        return jsonify({
            "features": features,
            "subject": str(row["Subject_ID"]),
            "actual_label": int(row["Stress_Label"])
        })

    except Exception as error:
        print("Sample error:", error)

        return jsonify({
            "error": str(error)
        }), 500


# --------------------------------------------------
# STRESS PREDICTION
# --------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    if model is None:

        return jsonify({
            "error": "Stress prediction model is unavailable."
        }), 500

    try:

        data = request.get_json(silent=True)

        if not isinstance(data, dict):
            return jsonify({"error": "Invalid prediction input."}), 400

        features = data.get("features", data)

        if isinstance(features, dict):

            feature_names = [
                "ECG_Mean",
                "ECG_Std",
                "ECG_Min",
                "ECG_Max",
                "Heart_Rate",
                "HRV_SDNN",
                "HRV_RMSSD",
                "EDA_Mean",
                "EDA_Std",
                "EDA_Min",
                "EDA_Max",
                "EDA_Energy",
                "EDA_Changes"
            ]

            features = [
                features.get(name)
                for name in feature_names
            ]

        if not isinstance(features, list) or len(features) != 13:

            return jsonify({
                "error": "Please provide all 13 model features."
            }), 400

        values = [float(value) for value in features]

        if not all(pd.notna(value) for value in values):

            return jsonify({
                "error": "Feature values must be valid numbers."
            }), 400

        # Keep the feature names aligned with the trained model.
        feature_names = [
            "ECG_Mean",
            "ECG_Std",
            "ECG_Min",
            "ECG_Max",
            "Heart_Rate",
            "HRV_SDNN",
            "HRV_RMSSD",
            "EDA_Mean",
            "EDA_Std",
            "EDA_Min",
            "EDA_Max",
            "EDA_Energy",
            "EDA_Changes"
        ]

        input_data = pd.DataFrame([values], columns=feature_names)
        prediction_code = int(model.predict(input_data)[0])

        # prediction.html expects these exact text labels.
        prediction_label = (
            "Stress" if prediction_code == 1
            else "Baseline (No Stress)"
        )

        return jsonify({
            "success": True,
            "prediction": prediction_label,
            "prediction_code": prediction_code,
            "result": prediction_label,
            "notice": (
                "Experimental research estimate only. "
                "This result is not a medical diagnosis."
            )
        })

    except Exception as error:

        print("Prediction error:", error)

        return jsonify({"error": str(error)}), 400


# --------------------------------------------------
# ERROR HANDLERS
# --------------------------------------------------

@app.errorhandler(413)
def file_too_large(error):

    return jsonify({
        "error": "File is too large. Maximum size is 20 MB."
    }), 413


# --------------------------------------------------
# RUN FLASK
# --------------------------------------------------

if __name__ == "__main__":

    print("Starting Stress AI application...")

    print("Open http://127.0.0.1:5000")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
