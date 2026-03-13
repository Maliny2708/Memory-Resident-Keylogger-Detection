# generate_fake_data.py

import numpy as np
import os

# Make sure the 'outputs' directory exists
os.makedirs("outputs", exist_ok=True)

# Fake true labels: 25 benign (0), 25 malicious (1)
y_test = np.array([0]*25 + [1]*25)

# CNN predictions: confident predictions
cnn_probs = np.concatenate([
    np.random.uniform(0.1, 0.4, 25),  # for benign
    np.random.uniform(0.6, 0.9, 25)   # for malicious
])

# LSTM predictions: more noisy
lstm_probs = np.concatenate([
    np.random.uniform(0.2, 0.5, 25),
    np.random.uniform(0.5, 0.8, 25)
])

# Save them as .npy files
np.save("outputs/y_test.npy", y_test)
np.save("outputs/cnn_probs.npy", cnn_probs)
np.save("outputs/lstm_probs.npy", lstm_probs)

print("✅ Data saved successfully in 'outputs/' folder.")
