# main.py
import os
import cv2
import subprocess
import pandas as pd
import numpy as np
from tkinter import *
from tkinter import filedialog, messagebox
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from preprocessing import preprocess_features, convert_to_image, chunk_and_prepare_lstm_input
from volatility_wrapper import run_volatility, detect_profile
from train_model import run_training_pipeline
from evaluate_model import run_evaluation_pipeline
import threading
import webbrowser

selected_file = None
cancel_analysis = False


# --- GUI SETUP ---
root = Tk()
root.title("Memory-Resident Keyloggers Hybrid Detector")
root.geometry("800x600")
root.minsize(650, 500)
root.rowconfigure(2, weight=1)
root.columnconfigure(0, weight=1)

label = Label(root, text="Upload any .csv or .raw file", font=("Arial", 12))
label.grid(row=0, column=0, columnspan=3, pady=10, sticky="nwe")

output = Text(root, wrap=WORD)
output.grid(row=2, column=0, columnspan=3, sticky="nsew", padx=10)

scrollbar = Scrollbar(root, command=output.yview)
scrollbar.grid(row=2, column=3, sticky='ns')
output.config(yscrollcommand=scrollbar.set)

status_label = Label(root, text="Idle", fg="blue")
status_label.grid(row=3, column=0, sticky="w", padx=10, pady=5)

progress = StringVar()
progress_bar = Label(root, textvariable=progress, font=("Arial", 10), fg="darkgreen")
progress_bar.grid(row=3, column=1, columnspan=2, sticky="e", padx=10, pady=5)

# --- BUTTON ACTIONS ---
def upload_file():
    global selected_file
    response = messagebox.askyesno("Live Memory", "Do you want to capture live memory?")
    if response:
        output.insert(END, " Acquiring live memory using winpmem...\n")
        try:
            subprocess.run("winpmem_mini_x64.exe -o live_capture.raw", shell=True, check=True)
            selected_file = "live_capture.raw"
            label.config(text="Selected: live_capture.raw (captured)")
            output.insert(END, " Live memory captured.\n")
        except Exception as e:
            output.insert(END, f" Memory acquisition failed: {e}\n")
            messagebox.showerror("Acquisition Failed", f"Memory acquisition failed:\n{e}")
    else:
        path = filedialog.askopenfilename()
        if path:
            selected_file = path
            label.config(text=f"Selected: {os.path.basename(path)}")
            output.insert(END, " File uploaded. Click 'Analyse' to begin detection.\n")


def analyse_file():
    if not selected_file:
        messagebox.showerror("No File", "Please upload a file first.")
        return
    output.delete(1.0, END)
    threading.Thread(target=run_analysis).start()

def cancel():
    global cancel_analysis
    cancel_analysis = True
    progress.set("❌ Cancelled by user.")
    status_label.config(text="Cancelled", fg="red")

def open_output_folder():
    path = os.path.abspath(".")
    webbrowser.open(f"file://{path}")

def train_models():
    output.insert(END, "🔁 Training CNN & LSTM models...\n")
    threading.Thread(target=background_training).start()

def background_training():
    try:
        run_training_pipeline()
        messagebox.showinfo("Training Complete", "✅ Models trained and saved.")
        output.insert(END, "✅ Training complete.\n")
    except Exception as e:
        messagebox.showerror("Training Failed", f"❌ Error: {e}")
        output.insert(END, f"❌ Training error: {e}\n")

def run_analysis():
    global cancel_analysis
    cancel_analysis = False
    try:
        progress.set("🔄 Reading file...")
        status_label.config(text="Reading file", fg="black")

        # === Load Data ===
        if selected_file.endswith(".csv"):
            df = pd.read_csv(selected_file, low_memory=False)
            df.columns = df.columns.astype(str)
            df = df.apply(pd.to_numeric, errors='coerce').fillna(0)
        elif selected_file.endswith(".raw"):
            progress.set("🔄 Detecting profile...")
            status_label.config(text="Detecting memory profile", fg="black")
            output.insert(END, "🔄 Detecting memory profile...\n")
            profile = detect_profile(selected_file)
            output.insert(END, f"✅ Detected profile: {profile}\n")

            progress.set("🔄 Running memory forensics...")
            status_label.config(text="Running Volatility", fg="black")
            output.insert(END, "🔄 Running memory forensics...\n")
            output.update()

            features = {}
            full_plugin_output = ""
            for plugin in ["pslist", "malfind", "dlllist"]:
                if cancel_analysis: return
                plugin_result, plugin_output = run_volatility(selected_file, plugin, profile)
                features[plugin] = plugin_result
                output.insert(END, f"--- {plugin} ---\n{plugin_output}\n")
                full_plugin_output += f"\n--- {plugin} ---\n{plugin_output}\n"

            df = preprocess_features(features)
        else:
            output.insert(END, "❌ Unsupported file type\n")
            return

        if 'label' in df.columns:
            df = df.drop(columns=['label'])

        # === Preprocessing ===
        if cancel_analysis: return
        progress.set("🔄 Preprocessing data...")
        status_label.config(text="Preprocessing", fg="black")
        convert_to_image(df, log_file="conversion_log.txt")

        img = cv2.imread("data/images/img_0.png", 0)
        img = cv2.resize(img, (128, 128))
        img = img_to_array(img) / 255.0
        img = np.expand_dims(img, axis=0)

        if not os.path.exists("models/cnn_model.h5") or not os.path.exists("models/lstm_model.h5"):
            output.insert(END, "⚠️ Please train models first.\n")
            return

        # === Prediction ===
        progress.set("🔄 Running deep learning analysis...")
        status_label.config(text="Analyzing with CNN & LSTM", fg="black")
        cnn = load_model("models/cnn_model.h5")
        lstm = load_model("models/lstm_model.h5")

        cnn_pred = cnn.predict(img)[0][0]
        result_cnn = "Malicious" if cnn_pred > 0.5 else "Benign"
        output.insert(END, f"\n[CNN] {result_cnn} ({cnn_pred:.2f})\n")

        chunks = chunk_and_prepare_lstm_input(df)
        lstm_preds = []
        for chunk in chunks:
            if chunk.shape[1:] == lstm.input_shape[1:]:
                pred = lstm.predict(chunk)
                lstm_preds.extend(pred.flatten().tolist())

        if lstm_preds:
            avg_pred = np.mean(lstm_preds)
            result_lstm = "Malicious" if avg_pred > 0.5 else "Benign"
            output.insert(END, f"[LSTM] {result_lstm} ({avg_pred:.2f})\n")
        else:
            output.insert(END, "[LSTM]  No compatible chunks found.\n")

        # === Evaluation ===
        if cancel_analysis: return
        progress.set(" Evaluating model performance...")
        output.insert(END, "\n--- Evaluation Summary ---\n")
        eval_text = run_evaluation_pipeline(save_txt=False)
        output.insert(END, eval_text + "\n")

        progress.set(" Analysis complete.")
        status_label.config(text="Done", fg="green")

    except Exception as e:
        output.insert(END, f" Error during analysis: {e}\n")
        progress.set(" Error")
        status_label.config(text="Failed", fg="red")

def live_and_analyse():
    global selected_file
    try:
        output.insert(END, " Capturing memory...\n")
        subprocess.run("winpmem_mini_x64.exe -o live_capture.raw", shell=True, check=True)
        selected_file = "live_capture.raw"
        output.insert(END, " Captured. Running analysis...\n")
        analyse_file()
    except Exception as e:
        output.insert(END, f" Capture failed: {e}\n")

# --- BUTTONS ---
btn_frame = Frame(root)
btn_frame.grid(row=1, column=0, columnspan=3, pady=10)

Button(btn_frame, text="Upload File", command=upload_file, width=15, bg="green", fg="white").grid(row=0, column=0, padx=5)
Button(btn_frame, text="Analyse", command=analyse_file, width=15, bg="orange", fg="white").grid(row=0, column=1, padx=5)
Button(btn_frame, text="Train Now", command=train_models, width=15, bg="#1e90ff", fg="white").grid(row=0, column=2, padx=5)
Button(btn_frame, text="Live Dump + Analyse", command=live_and_analyse, width=32, bg="#800080", fg="white").grid(row=2, column=0, columnspan=3, padx=5, pady=5)
Button(btn_frame, text="Cancel", command=cancel, width=15, bg="red", fg="white").grid(row=1, column=0, padx=5, pady=5)
Button(btn_frame, text="Open Output Folder", command=open_output_folder, width=32, bg="gray", fg="white").grid(row=1, column=1, columnspan=2, padx=5, pady=5)

root.mainloop()
