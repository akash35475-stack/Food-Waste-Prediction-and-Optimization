
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyRegressor

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Define project directories
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
CHARTS_DIR = RESULTS_DIR / "charts"

MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)
CHARTS_DIR.mkdir(exist_ok=True)

# Load cleaned dataset
df = pd.read_csv(
    DATA_DIR / "cleaned_dataset.csv"
)

df["Date"] = pd.to_datetime(df["Date"])

df = df.sort_values(
    ["Date", "Food_Item"]
).reset_index(drop=True)

print("=" * 50)
print("MACHINE LEARNING TRAINING STARTED")
print("=" * 50)

# Select input features
categorical_features = [
    "Food_Item",
    "Weather"
]

numerical_features = [
    "Attendance",
    "Special_Event",
    "Exam_Day",
    "Day_Number",
    "Month",
    "Is_Weekend"
]

features = (
    categorical_features + numerical_features
)

target = "Actual_Demand"

# Split data chronologically by date
dates = sorted(df["Date"].unique())

train_end = int(len(dates) * 0.60)
validation_end = int(len(dates) * 0.80)

train_dates = dates[:train_end]

validation_dates = dates[
    train_end:validation_end
]

test_dates = dates[validation_end:]

train = df[
    df["Date"].isin(train_dates)
].copy()

validation = df[
    df["Date"].isin(validation_dates)
].copy()

test = df[
    df["Date"].isin(test_dates)
].copy()

X_train = train[features]
y_train = train[target]

X_validation = validation[features]
y_validation = validation[target]

X_test = test[features]
y_test = test[target]

print("Total records:", len(df))
print("Training records:", len(train))
print("Validation records:", len(validation))
print("Testing records:", len(test))

# Define machine learning algorithms
algorithms = {
    "Historical Average": DummyRegressor(
        strategy="mean"
    ),

    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=8,
        min_samples_leaf=5,
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
}

model_results = []
trained_models = {}

# Train and evaluate each algorithm
for name, algorithm in algorithms.items():

    print("\nTraining:", name)

    # Convert categorical data into numbers
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                categorical_features
            ),
            (
                "numerical",
                "passthrough",
                numerical_features
            )
        ]
    )

    # Combine preprocessing and ML model
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", algorithm)
        ]
    )

    # Train model
    model.fit(X_train, y_train)

    # Predict validation demand
    predictions = model.predict(X_validation)

    predictions = np.maximum(
        predictions, 0
    )

    # Evaluate model performance
    mae = mean_absolute_error(
        y_validation, predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_validation, predictions
        )
    )

    r2 = r2_score(
        y_validation, predictions
    )

    model_results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2_Score": r2
    })

    trained_models[name] = model

    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 4))

# Create model comparison report
comparison = pd.DataFrame(model_results)

comparison = comparison.sort_values(
    "MAE"
).reset_index(drop=True)

comparison.to_csv(
    RESULTS_DIR / "model_comparison.csv",
    index=False
)

# Select best model using validation MAE
best_model_name = comparison.iloc[0]["Model"]

best_model = trained_models[best_model_name]

print("\n" + "=" * 50)
print("MODEL COMPARISON")
print("=" * 50)

print(comparison.round(4).to_string(index=False))

print("\nBest Model:", best_model_name)

# Save validation predictions
# Used later to calibrate the optimization algorithm
validation_output = validation.copy()

validation_output["Predicted_Demand"] = (
    np.maximum(
        best_model.predict(X_validation), 0
    )
)

validation_output.to_csv(
    RESULTS_DIR / "validation_predictions.csv",
    index=False
)

# Evaluate selected model on unseen test data
test_predictions = np.maximum(
    best_model.predict(X_test), 0
)

test_mae = mean_absolute_error(
    y_test, test_predictions
)

test_rmse = np.sqrt(
    mean_squared_error(
        y_test, test_predictions
    )
)

test_r2 = r2_score(
    y_test, test_predictions
)

# Save selected model
joblib.dump(
    best_model,
    MODELS_DIR / "demand_model.pkl"
)

# Save test performance metrics
test_metrics = pd.DataFrame([{
    "Model": best_model_name,
    "MAE": test_mae,
    "RMSE": test_rmse,
    "R2_Score": test_r2
}])

test_metrics.to_csv(
    RESULTS_DIR / "test_metrics.csv",
    index=False
)

# Save actual vs predicted demand
test_output = test.copy()

test_output["Predicted_Demand"] = (
    test_predictions
)

test_output["Absolute_Error"] = abs(
    test_output["Actual_Demand"] -
    test_output["Predicted_Demand"]
)

test_output.to_csv(
    RESULTS_DIR / "test_predictions.csv",
    index=False
)

# Chart 7: Model performance comparison
plt.figure(figsize=(10, 6))

plt.bar(
    comparison["Model"],
    comparison["MAE"]
)

plt.title("Model Comparison - Validation MAE")
plt.xlabel("Machine Learning Model")
plt.ylabel("Mean Absolute Error (Servings)")
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    CHARTS_DIR / "07_model_comparison.png",
    dpi=200
)

plt.close()

# Chart 8: Actual vs predicted demand
plt.figure(figsize=(8, 7))

plt.scatter(
    y_test,
    test_predictions,
    alpha=0.6
)

minimum = min(
    y_test.min(),
    test_predictions.min()
)

maximum = max(
    y_test.max(),
    test_predictions.max()
)

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--",
    label="Perfect Prediction"
)

plt.title("Actual vs Predicted Food Demand")
plt.xlabel("Actual Demand (Servings)")
plt.ylabel("Predicted Demand (Servings)")
plt.legend()
plt.tight_layout()

plt.savefig(
    CHARTS_DIR / "08_actual_vs_predicted.png",
    dpi=200
)

plt.close()

# Display final test results
print("\n" + "=" * 50)
print("FINAL TEST PERFORMANCE")
print("=" * 50)

print("Selected Model:", best_model_name)
print("Test MAE:", round(test_mae, 2))
print("Test RMSE:", round(test_rmse, 2))
print("Test R2 Score:", round(test_r2, 4))

print("\nModel saved at:")
print(MODELS_DIR / "demand_model.pkl")

print("\n" + "=" * 50)
print("MODEL TRAINING COMPLETED SUCCESSFULLY!")
print("=" * 50)
