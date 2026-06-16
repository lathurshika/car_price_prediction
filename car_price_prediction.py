# ==============================
# 1. IMPORT LIBRARIES
# ==============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score


# ==============================
# 2. LOAD DATASET
# ==============================
df = pd.read_csv("car_data.csv")  # change file name if needed

print("\nFirst 5 rows:")
print(df.head())


# ==============================
# 3. DATA CLEANING
# ==============================

# Drop ID column (not useful)
df = df.drop("car_ID", axis=1)

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())


# ==============================
# 4. FEATURE ENGINEERING
# ==============================

# Convert categorical variables into numeric
df = pd.get_dummies(df, drop_first=True)

print("\nDataset after encoding:")
print(df.head())


# ==============================
# 5. SPLIT FEATURES & TARGET
# ==============================

X = df.drop("price", axis=1)
y = df["price"]

print("\nFeatures shape:", X.shape)
print("Target shape:", y.shape)


# ==============================
# 6. TRAIN TEST SPLIT
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ==============================
# 7. MODEL TRAINING
# ==============================

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

print("\nModel training completed.")


# ==============================
# 8. PREDICTIONS
# ==============================

y_pred = model.predict(X_test)


# ==============================
# 9. MODEL EVALUATION
# ==============================

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n====================")
print("MODEL PERFORMANCE")
print("====================")
print("Mean Absolute Error (MAE):", mae)
print("R2 Score:", r2)


# ==============================
# 10. SINGLE PREDICTION
# ==============================

sample = X_test.iloc[0].values.reshape(1, -1)
predicted_price = model.predict(sample)

print("\n====================")
print("SINGLE PREDICTION")
print("====================")
print("Predicted Car Price:", predicted_price[0])
print("Actual Price:", y_test.iloc[0])


# ==============================
# 11. VISUALIZATION
# ==============================

plt.figure(figsize=(8,5))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Car Prices")
plt.show()


# ==============================
# 12. FEATURE IMPORTANCE (BONUS)
# ==============================

importances = model.feature_importances_
features = X.columns

feat_df = pd.DataFrame({
    "Feature": features,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)

print("\nTop Important Features:")
print(feat_df.head(10))