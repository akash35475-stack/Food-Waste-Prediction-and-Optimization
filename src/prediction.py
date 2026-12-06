
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from datetime import datetime

# Define project directories
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

# Load trained machine learning model
model = joblib.load(
    MODELS_DIR / "demand_model.pkl"
)

# Load optimization settings
settings = pd.read_csv(
    RESULTS_DIR / "optimization_settings.csv"
)

safety_buffer = float(
    settings.iloc[0]["Safety_Buffer"]
)

# Load historical food information
historical_data = pd.read_csv(
    DATA_DIR / "cleaned_dataset.csv"
)

food_details = historical_data.groupby(
    "Food_Item"
).agg(
    Usual_Preparation=("Prepared", "median"),
    Cost_Per_Unit=("Cost_Per_Unit", "median")
).reset_index()

print("=" * 60)
print("FOOD DEMAND PREDICTION AND OPTIMIZATION")
print("=" * 60)

print("\nEnter the expected conditions for the day.")


# Validate date input
while True:

    date_input = input(
        "\nEnter date (DD-MM-YYYY): "
    )

    try:
        prediction_date = datetime.strptime(
            date_input, "%d-%m-%Y"
        )

        if prediction_date.weekday() == 6:
            print("Canteen is closed on Sundays.")
            continue

        break

    except ValueError:
        print("Invalid date. Please try again.")


# Validate attendance input
while True:

    try:
        attendance = int(input(
            "Expected student attendance: "
        ))

        if 100 <= attendance <= 600:
            break

        print("Enter attendance between 100 and 600.")

    except ValueError:
        print("Please enter a valid number.")


# Validate weather input
while True:

    weather = input(
        "Weather (Sunny/Rainy/Cloudy): "
    ).strip().title()

    if weather in ["Sunny", "Rainy", "Cloudy"]:
        break

    print("Please enter a valid weather condition.")


# Function to validate yes/no inputs
def get_binary_input(message):

    while True:

        answer = input(
            message
        ).strip().lower()

        if answer in ["yes", "y"]:
            return 1

        if answer in ["no", "n"]:
            return 0

        print("Please enter Yes or No.")


special_event = get_binary_input(
    "Special event (Yes/No): "
)

exam_day = get_binary_input(
    "Exam day (Yes/No): "
)

# Generate prediction input records
records = []

for food in food_details["Food_Item"]:

    records.append({
        "Food_Item": food,
        "Weather": weather,
        "Attendance": attendance,
        "Special_Event": special_event,
        "Exam_Day": exam_day,
        "Day_Number": prediction_date.weekday(),
        "Month": prediction_date.month,
        "Is_Weekend": int(
            prediction_date.weekday() >= 5
        )
    })

prediction_data = pd.DataFrame(records)

# Predict food demand
predictions = model.predict(
    prediction_data
)

predictions = np.maximum(
    predictions, 0
)

# Calculate recommended preparation
recommended = np.ceil(
    predictions * (1 + safety_buffer)
).astype(int)

# Create prediction report
report = food_details.copy()

report["Predicted_Demand"] = np.round(
    predictions
).astype(int)

report["Recommended_Preparation"] = recommended

report["Usual_Preparation"] = report[
    "Usual_Preparation"
].astype(int)

report["Estimated_Waste_Before"] = np.maximum(
    report["Usual_Preparation"] -
    report["Predicted_Demand"], 0
)

report["Estimated_Waste_After"] = np.maximum(
    report["Recommended_Preparation"] -
    report["Predicted_Demand"], 0
)

report["Estimated_Preparation_Cost"] = (
    report["Recommended_Preparation"] *
    report["Cost_Per_Unit"]
)

report["Estimated_Cost_Savings"] = (
    (
        report["Usual_Preparation"] -
        report["Recommended_Preparation"]
    ) * report["Cost_Per_Unit"]
)

report.insert(
    0,
    "Date",
    prediction_date.strftime("%Y-%m-%d")
)

# Save input conditions for reproducibility
input_conditions = pd.DataFrame([{
    "Date": prediction_date.strftime("%Y-%m-%d"),
    "Attendance": attendance,
    "Weather": weather,
    "Special_Event": special_event,
    "Exam_Day": exam_day,
    "Safety_Buffer": safety_buffer
}])

input_conditions.to_csv(
    RESULTS_DIR / "prediction_inputs.csv",
    index=False
)

# Save prediction report
report.to_csv(
    RESULTS_DIR / "daily_prediction_report.csv",
    index=False
)

# Display prediction results
print("\n" + "=" * 60)
print("DAILY FOOD PREPARATION RECOMMENDATION")
print("=" * 60)

print("Date:", date_input)

print(
    "Day:",
    prediction_date.strftime("%A")
)

print("Expected attendance:", attendance)
print("Weather:", weather)

print(
    "Safety buffer:",
    round(safety_buffer * 100, 2), "%"
)

display_columns = [
    "Food_Item",
    "Usual_Preparation",
    "Predicted_Demand",
    "Recommended_Preparation"
]

print("\n")

print(
    report[display_columns].to_string(
        index=False
    )
)

print("\n" + "=" * 60)
print("ESTIMATED DAILY RESULTS")
print("=" * 60)

print(
    "Usual preparation:",
    report["Usual_Preparation"].sum()
)

print(
    "Predicted total demand:",
    report["Predicted_Demand"].sum()
)

print(
    "Recommended total preparation:",
    report["Recommended_Preparation"].sum()
)

print(
    "Estimated preparation cost: Rs.",
    report["Estimated_Preparation_Cost"].sum()
)

print(
    "Estimated cost savings: Rs.",
    report["Estimated_Cost_Savings"].sum()
)

print(
    "\nNote: These are estimates based on "
    "a model trained using synthetic data."
)

print("\n" + "=" * 60)
print("FOOD DEMAND PREDICTION COMPLETED!")
print("=" * 60)

print("\nReport saved at:")
print(
    RESULTS_DIR / "daily_prediction_report.csv"
)
