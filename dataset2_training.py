import pandas as pd
import numpy as np
import joblib

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# loading the dataset
# path = r"C:\Users\Dell\OneDrive\Desktop\ev_project_final\cleaned_dataset"
# db = pd.read_csv(path + "\\metadata.csv")
db = pd.read_csv(r"D:\Sem 7\Btech Project 1\EV Battery Health Prediction And Analysis\Streamlit Application\metadata.csv")

# keeping 5, 6, 7 for training and 18 for testing
train_list = ["B0005", "B0006", "B0007"]
test_bat = "B0018"
window = 10

# function to get soh values for a battery
def get_soh(bat_id):
    data = db[(db["battery_id"] == bat_id) & (db["type"] == "discharge")].copy()
    data["Capacity"] = pd.to_numeric(data["Capacity"], errors="coerce")
    data = data.dropna(subset=["Capacity"])
    data = data.reset_index(drop=True)
    
    first_cap = data["Capacity"].iloc[0]
    data["soh"] = data["Capacity"] / first_cap
    return data[["soh"]].values

# making 10-cycle windows for lstm
def create_windows(values, win_size):
    X = []
    y = []
    for i in range(len(values) - win_size):
        X.append(values[i : i + win_size])
        y.append(values[i + win_size])
    return np.array(X), np.array(y)

# collecting training battery soh values
all_train_soh = []
for bat in train_list:
    soh_vals = get_soh(bat)
    all_train_soh.append(soh_vals)

# fitting scaler on training data only
scaler = MinMaxScaler()
scaler.fit(np.vstack(all_train_soh))

# building X_train and y_train separately for each battery
X_train_parts = []
y_train_parts = []

for soh_vals in all_train_soh:
    scaled = scaler.transform(soh_vals)
    xb, yb = create_windows(scaled, window)
    X_train_parts.append(xb)
    y_train_parts.append(yb)

X_train = np.concatenate(X_train_parts, axis=0)
y_train = np.concatenate(y_train_parts, axis=0)

# preparing test data (B0018)
test_soh = get_soh(test_bat)
test_scaled = scaler.transform(test_soh)
X_test, y_test = create_windows(test_scaled, window)

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)

# building the lstm model
model = Sequential()
model.add(LSTM(50, activation="tanh", input_shape=(window, 1)))
model.add(Dense(1))

model.compile(optimizer="adam", loss="mse")

# training
model.fit(X_train, y_train, epochs=60, batch_size=8, verbose=2)

# predicting on B0018
pred_scaled = model.predict(X_test)
pred = scaler.inverse_transform(pred_scaled)
actual = scaler.inverse_transform(y_test)

# checking results
mae = mean_absolute_error(actual, pred)
rmse = np.sqrt(mean_squared_error(actual, pred))
r2 = r2_score(actual, pred)

print("Results on unseen battery B0018:")
print("MAE:", round(mae, 4))
print("RMSE:", round(rmse, 4))
print("R2:", round(r2, 4))

# saving model and scaler for streamlit app
model.save("lstm_model.keras")
joblib.dump(scaler, "lstm_scaler.pkl")
print("Model and scaler saved.")