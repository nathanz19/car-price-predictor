import pandas as pd
import numpy as np
import os 
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import OneHotEncoder 
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
import tensorflow.keras as keras
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import time
from sklearn.model_selection import GridSearchCV
import datetime
import joblib

# Load data
X_path = os.path.join(os.getcwd(), "ml", "data", "X_processed.csv")
y_path = os.path.join(os.getcwd(), "ml", "data", "y_processed.csv")


X = pd.read_csv(X_path)
y = pd.read_csv(y_path)

X.columns = X.columns.str.replace(r'[\[\]<]', '_', regex=True)

# Split Data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training on {len(X_train)} cars...")
print(f"Testing on {len(X_test)} hidden cars...\n")

# Set up Models
models = {
    "1. Linear Regression": LinearRegression(),
    "2. Decision Tree": DecisionTreeRegressor(random_state=42),
    "3. Random Forest": RandomForestRegressor(n_estimators=100, random_state=42)
}

# Train
# for name, model in models.items():
#     model.fit(X_train, y_train.values.ravel())
#     predictions = model.predict(X_test)
    
#     error = mean_absolute_error(y_test, predictions)
#     accuracy = r2_score(y_test, predictions)
    
#     print(f"{name}:")
#     print(f"   -> Average Error: ${error:,.2f} off per car")
#     print(f"   -> R-Squared Score: {accuracy:.3f}")

# Random Forest (It has the best accuracy)

rf = RandomForestRegressor(random_state=42)

param_grid = {
    'n_estimators': [100, 200, 300],      
    'max_depth': [10, 20, None]      
}

# Tuning the Model
# grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=3, n_jobs=-1, scoring='r2')
# grid_search.fit(X_train, y_train.values.ravel())

# best_rf = grid_search.best_estimator_
# predictions = best_rf.predict(X_test)
# error = mean_absolute_error(y_test, predictions)
# accuracy = r2_score(y_test, predictions)

# print("\nBEST MODEL FOUND")
# print(f"Winning Settings: {grid_search.best_params_}")
# print(f"New Average Error: ${error:,.2f} off per car")
# print(f"New Accuracy Score: {accuracy * 100:.1f}%\n")

# Most Impactful Features
# print("--- The Tuned AI's Brain ---")
# importances = best_rf.feature_importances_
# importance_df = pd.DataFrame({
#     "Feature": X.columns, 
#     "Importance": importances
# })
# importance_df = importance_df.sort_values(by="Importance", ascending=False)
# print("The Top 10 Most Important Rules for Pricing a Car:")
# print(importance_df.head(10).to_string(index=False))

# Model Training 
best_rf = RandomForestRegressor(n_estimators=300, max_depth=None, random_state=42)
best_rf.fit(X_train, y_train.values.ravel())

predictions = best_rf.predict(X_test)
error = mean_absolute_error(y_test, predictions)
accuracy = r2_score(y_test, predictions)

print("\nModel Predictions")
print(f"Average Error: ${error:,.2f} off per car")
print(f"Accuracy Score: {accuracy * 100:.1f}%\n")

# Save Model
models_dir = os.path.join(os.getcwd(), "ml", "models")
os.makedirs(models_dir, exist_ok=True)

joblib.dump(best_rf, os.path.join(models_dir, "car_model.pkl"))
joblib.dump(X.columns.tolist(), os.path.join(models_dir, "model_features.pkl"))