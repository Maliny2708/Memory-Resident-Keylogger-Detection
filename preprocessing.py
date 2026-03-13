# preprocessing.py

import os
import numpy as np
import pandas as pd
import cv2
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import load_model

def preprocess_features(feature_dict):
    
    df = pd.DataFrame.from_dict(feature_dict, orient="index").transpose()
    df.fillna(0, inplace=True)
    return df

def clean_and_convert(df):
    
    df = df.select_dtypes(include=[np.number])
    df = df.fillna(0)
    return df.values  # Remove column names

def chunk_and_prepare_lstm_input(df, model_path="models/lstm_model.h5"):
    
    df = pd.DataFrame(clean_and_convert(df))

    # Load model to get input shape
    model = load_model(model_path)
    input_shape = model.input_shape  # (None, timesteps, features)
    required_features = input_shape[2]

    num_chunks = int(np.ceil(df.shape[1] / required_features))
    chunks = []

    for i in range(num_chunks):
        start = i * required_features
        end = start + required_features
        chunk = df.iloc[:, start:end]

        # Pad if not enough columns
        if chunk.shape[1] < required_features:
            pad_width = required_features - chunk.shape[1]
            chunk = pd.concat([chunk, pd.DataFrame(np.zeros((len(df), pad_width)), index=chunk.index)], axis=1)

        scaler = MinMaxScaler()
        norm_chunk = scaler.fit_transform(chunk)
        norm_chunk = np.expand_dims(norm_chunk, axis=1)
        chunks.append(norm_chunk)

    return chunks

def prepare_lstm_input(df):
    
    X = clean_and_convert(df)
    scaler = MinMaxScaler()
    normalized = scaler.fit_transform(X)
    return np.expand_dims(normalized, axis=1)

def convert_to_image(df, output_dir="data/images", log_file=None):
    
    os.makedirs(output_dir, exist_ok=True)
    X = clean_and_convert(df)

    if log_file:
        log = open(log_file, "w")
        log.write("Conversion Log\n===============\n")
        log.write(f"Total rows: {len(X)}\n\n")
    else:
        log = None

    for i, row in enumerate(X):
        try:
            array = np.array(row, dtype=np.float32)
            array = np.nan_to_num(array)

            if array.size < 128 * 128:
                pad = 128 * 128 - array.size
                array = np.pad(array, (0, pad), mode='constant')
            elif array.size > 128 * 128:
                array = array[:128 * 128]

            img = np.resize(array, (128, 128)).astype('uint8')
            img_path = f"{output_dir}/img_{i}.png"
            cv2.imwrite(img_path, img)

            if log:
                log.write(f"[OK] img_{i}.png created\n")
        except Exception as e:
            if log:
                log.write(f"[ERROR] Row {i} skipped: {e}\n")

    if log:
        log.close()
