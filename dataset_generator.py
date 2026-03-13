import numpy as np
import os

# Create output directory
os.makedirs("outputs", exist_ok=True)

# Set seed for reproducibility
np.random.seed(42)

# === CNN Dataset Generation ===
num_samples = 10000
cnn_data = np.random.rand(num_samples, 128, 128, 1)
cnn_labels = np.random.randint(0, 2, size=(num_samples,))
np.save("outputs/X_train_cnn.npy", cnn_data)
np.save("outputs/y_train_cnn.npy", cnn_labels)

# === LSTM Dataset Generation ===
lstm_data = np.random.rand(num_samples, 1, 100)
lstm_labels = np.random.randint(0, 2, size=(num_samples,))
np.save("outputs/X_train_lstm.npy", lstm_data)
np.save("outputs/y_train_lstm.npy", lstm_labels)

print("✅ All datasets saved in 'outputs/' folder.")
