# stock_1stm.py
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import matplotlib.pyplot as plt

# -----------------------------
# 1️⃣ Check available stock files
# -----------------------------
stocks_path = os.path.join("data", "Data", "Stocks")
print("Available stock files:")
print(os.listdir(stocks_path))

# Choose one stock file
file_name = "aa.us.txt"   #  change if needed
csv_path = os.path.join(stocks_path, file_name)

# -----------------------------
# 2️⃣ Load dataset
# -----------------------------
df = pd.read_csv(csv_path)
print("Dataset loaded:")
print(df.head())

# -----------------------------
# 3️⃣ Preprocess data
# -----------------------------
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)

data = df[['Close']].values

scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data)

def create_dataset(dataset, time_step=60):
    X, Y = [], []
    for i in range(time_step, len(dataset)):
        X.append(dataset[i-time_step:i, 0])
        Y.append(dataset[i, 0])
    return np.array(X), np.array(Y)

time_step = 60
X, y = create_dataset(scaled_data, time_step)
X = X.reshape(X.shape[0], X.shape[1], 1)

print(f"Shapes → X: {X.shape}, y: {y.shape}")

# -----------------------------
# 4️⃣ Build LSTM model
# -----------------------------
model = Sequential()
model.add(LSTM(50, return_sequences=True, input_shape=(X.shape[1], 1)))
model.add(LSTM(50))
model.add(Dense(25))
model.add(Dense(1))

model.compile(optimizer="adam", loss="mean_squared_error")
model.summary()

# -----------------------------
# 5️⃣ Train model
# -----------------------------
model.fit(X, y, epochs=20, batch_size=32, validation_split=0.1)

# -----------------------------
# 6️⃣ Save model
# -----------------------------
os.makedirs("models", exist_ok=True)
model.save("models/AAPL_final_model.h5")
print("Model saved.")

# -----------------------------
# 7️⃣ Predict & plot
# -----------------------------
predicted = model.predict(X)
predicted_prices = scaler.inverse_transform(predicted)

os.makedirs("results", exist_ok=True)
plt.figure(figsize=(12, 6))
plt.plot(data, label="Actual Price")
plt.plot(predicted_prices, label="Predicted Price")
plt.title("Stock Price Prediction using LSTM")
plt.xlabel("Time")
plt.ylabel("Price")
plt.legend()
plt.savefig("results/AAPL_actual_vs_predicted.png")
plt.show()

print("Plot saved.")
