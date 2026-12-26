import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

#dataset loading
df = pd.read_csv(r"D:\Sem 7\Btech Project 1\EV Battery Health Prediction And Analysis\Streamlit Application\battery_cycle_level_dataset_CLEAN_FINAL - Copy.csv")

#we drop these columns as these will give direct answer
cols_to_drop = ['battery_id', 'capacity', 'soh', 'rul']
X = df.drop(columns=cols_to_drop)

#models
models = {
    "Linear Regression": (LinearRegression(), True),
    "Random Forest":     (RandomForestRegressor(n_estimators=100, random_state=42), False),
    "Gradient Boosting": (GradientBoostingRegressor(n_estimators=100, random_state=42), False),
}

def target_variable_function(target_col):
    y = df[target_col]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"\n=== Target: {target_col.upper()} ===")
    print(f"{'Model':<20} | {'MAE':<8} | {'RMSE':<8} | {'R2':<8}")
    print("-" * 52)
    for name, (model, use_scaling) in models.items():
        if use_scaling:
            model.fit(X_train_scaled, y_train)
            preds = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
        mae  = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2   = r2_score(y_test, preds)
        print(f"{name:<20} | {mae:<8.4f} | {rmse:<8.4f} | {r2:<8.4f}")

target_variable_function('soh')
target_variable_function('rul')
