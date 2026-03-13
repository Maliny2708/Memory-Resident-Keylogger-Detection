# evaluate_model.py

import os
import json
import cv2
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from preprocessing import convert_to_image, prepare_lstm_input

def load_image_data(features):
    features.columns = features.columns.astype(str)
    features = features.apply(pd.to_numeric, errors='coerce').fillna(0)
    convert_to_image(features)
    images = []
    for i in range(len(features)):
        img = cv2.imread(f"data/images/img_{i}.png", cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (128, 128))
        img = img_to_array(img) / 255.0
        images.append(img)
    return np.array(images)

def evaluate_model(model, X_test, y_test, model_name="Model"):
    preds = (model.predict(X_test) > 0.5).astype("int32")
    report = classification_report(y_test, preds, digits=4, output_dict=True, zero_division=0)
    matrix = confusion_matrix(y_test, preds).tolist()
    return {
        "model": model_name,
        "classification_report": report,
        "confusion_matrix": matrix
    }

def run_evaluation_pipeline(save_txt=True):
    df = pd.read_csv("data/csv/features.csv")
    df.columns = df.columns.astype(str)
    df = df.apply(pd.to_numeric, errors='coerce').fillna(0)
    labels = df['label'].astype(int).values
    features = df.drop(columns=["label"])

    X_img = load_image_data(features)
    X_train_cnn, X_test_cnn, y_train, y_test = train_test_split(X_img, labels, test_size=0.2)
    cnn = load_model("models/cnn_model.h5")
    cnn_results = evaluate_model(cnn, X_test_cnn, y_test, model_name="CNN")
    np.save("outputs/X_test_cnn.npy", X_test_cnn)
    np.save("outputs/y_test_cnn.npy", y_test)


    X_seq = prepare_lstm_input(features)
    X_train_seq, X_test_seq, y_train_seq, y_test_seq = train_test_split(X_seq, labels, test_size=0.2)
    lstm = load_model("models/lstm_model.h5")
    lstm_results = evaluate_model(lstm, X_test_seq, y_test_seq, model_name="LSTM")
    np.save("outputs/X_test_lstm.npy", X_test_seq)
    np.save("outputs/y_test_lstm.npy", y_test_seq)

    all_results = [cnn_results, lstm_results]
    if save_txt:
        save_reports(all_results)
    return format_results_for_console(all_results)

def save_reports(all_results):
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    txt_path = f"evaluation_report.txt"
    json_path = f"evaluation_report.json"

    with open(txt_path, "w") as f:
        for result in all_results:
            f.write(f"===== {result['model']} Evaluation =====\n")
            for cls, metrics in result["classification_report"].items():
                if isinstance(metrics, dict):
                    f.write(f"  {cls}:\n")
                    for metric, val in metrics.items():
                        f.write(f"    {metric}: {val:.4f}\n")
                else:
                    f.write(f"  {cls}: {metrics:.4f}\n")
            f.write("  Confusion Matrix:\n")
            for row in result["confusion_matrix"]:
                f.write(f"    {row}\n")
            f.write("\n")

    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=4)
    print(f"[✔] Saved evaluation to:\n - {txt_path}\n - {json_path}")

def format_results_for_console(results):
    output = ""
    for res in results:
        output += f"\n===== {res['model']} Evaluation =====\n"
        output += classification_report_from_dict(res['classification_report'])
    return output

def classification_report_from_dict(report_dict):
    output = ""
    for key, value in report_dict.items():
        if isinstance(value, dict):
            output += f"{key:>12}: "
            output += "  ".join([f"{metric}={val:.2f}" for metric, val in value.items()])
            output += "\n"
    return output
