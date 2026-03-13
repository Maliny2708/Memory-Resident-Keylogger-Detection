#train_model.py
import os
import pandas as pd
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import img_to_array
from preprocessing import convert_to_image, prepare_lstm_input
from model_training import build_cnn_model, build_lstm_model
from evaluate_model import evaluate_model

def run_training_pipeline():
    # === Load Dataset ===
    df = pd.read_csv("data/csv/features.csv")  
    df.columns = df.columns.astype(str) 
    df = df.apply(pd.to_numeric, errors='coerce') 
    df.fillna(0, inplace=True)  # Fill missing values

    y = df['label'].astype(int).values
    X = df.drop(columns=['label'])

    # === CNN Data Prep ===
    print(" Converting features to CNN images...")
    convert_to_image(X, output_dir="data/images")
    X_img = []
    for i in range(len(X)):
        path = f"data/images/img_{i}.png"
        if os.path.exists(path):
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, (128, 128))
            img = img_to_array(img) / 255.0
            X_img.append(img)
    X_img = np.array(X_img)
    y_img = y[:len(X_img)]

    if len(X_img) < 2:
        print(" Not enough samples for CNN training.")
    else:
        X_train_img, X_val_img, y_train_img, y_val_img = train_test_split(X_img, y_img, test_size=0.2 if len(X_img) > 4 else 0.5)
        print(" Training CNN model...")
        cnn = build_cnn_model(input_shape=(128, 128, 1))
        cnn.fit(X_train_img, y_train_img, epochs=5, validation_data=(X_val_img, y_val_img))
        cnn.save("models/cnn_model.h5")
        evaluate_model(cnn, X_val_img, y_val_img)

    # === LSTM Data Prep ===
    print(" Preparing LSTM input data...")
    X_lstm = prepare_lstm_input(X)
    y_lstm = y[:len(X_lstm)]

    if len(X_lstm) < 2:
        print(" Not enough samples for LSTM training.")
    else:
        X_train_lstm, X_val_lstm, y_train_lstm, y_val_lstm = train_test_split(X_lstm, y_lstm, test_size=0.2 if len(X_lstm) > 4 else 0.5)
        input_shape = (X_lstm.shape[1], X_lstm.shape[2])
        print(f" Building LSTM with input shape: {input_shape}")
        lstm = build_lstm_model(input_shape=input_shape)
        lstm.fit(X_train_lstm, y_train_lstm, epochs=5, validation_data=(X_val_lstm, y_val_lstm))
        lstm.save("models/lstm_model.h5")
        evaluate_model(lstm, X_val_lstm, y_val_lstm)

    print(" All models trained and saved.")

if __name__ == "__main__":
    run_training_pipeline()
