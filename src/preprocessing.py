
import pandas as pd
from pathlib import Path

# Define project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Load the original dataset
df = pd.read_csv(DATA_DIR / "food_waste_dataset.csv")

print("=" * 50)
print("DATA PREPROCESSING STARTED")
print("=" * 50)

print("Original records:", len(df))

# Check missing values
missing_values = df.isnull().sum().sum()
print("Missing values:", missing_values)

# Remove records containing missing values
df = df.dropna()

# Check and remove duplicate records
duplicates = df.duplicated().sum()
print("Duplicate records:", duplicates)

df = df.drop_duplicates()

# Convert Date column to datetime
df["Date"] = pd.to_datetime(
    df["Date"], errors="coerce"
)

df = df.dropna(subset=["Date"])

# Validate numerical values
numeric_columns = [
    "Attendance",
    "Prepared",
    "Actual_Demand",
    "Sold",
    "Wasted",
    "Unmet_Demand",
    "Cost_Per_Unit",
    "Waste_Cost"
]

valid_rows = (df[numeric_columns] >= 0).all(axis=1)

# Validate food quantity calculations
valid_rows &= (
    df["Prepared"] == df["Sold"] + df["Wasted"]
)

valid_rows &= (
    df["Actual_Demand"] ==
    df["Sold"] + df["Unmet_Demand"]
)

valid_rows &= (
    df["Sold"] ==
    df[["Prepared", "Actual_Demand"]].min(axis=1)
)

valid_rows &= (
    df["Waste_Cost"] ==
    df["Wasted"] * df["Cost_Per_Unit"]
)

valid_rows &= df["Prepared"] > 0

invalid_records = (~valid_rows).sum()

print("Invalid records:", invalid_records)

df = df.loc[valid_rows].copy()

# Feature engineering
df["Day_Number"] = df["Date"].dt.dayofweek
df["Month"] = df["Date"].dt.month
df["Is_Weekend"] = (
    df["Day_Number"] >= 5
).astype(int)

# Calculate food waste percentage
df["Waste_Percentage"] = (
    df["Wasted"] / df["Prepared"] * 100
).round(2)

# Calculate food utilization percentage
df["Utilization_Percentage"] = (
    df["Sold"] / df["Prepared"] * 100
).round(2)

# Sort records chronologically
df = df.sort_values(
    by=["Date", "Food_Item"]
).reset_index(drop=True)

# Save the cleaned dataset
output_path = DATA_DIR / "cleaned_dataset.csv"

df.to_csv(output_path, index=False)

# Display final results
print("\n" + "=" * 50)
print("DATA PREPROCESSING COMPLETED!")
print("=" * 50)

print("Cleaned records:", len(df))
print("Total columns:", len(df.columns))
print("Remaining missing values:", df.isnull().sum().sum())

overall_waste = (
    df["Wasted"].sum() / df["Prepared"].sum() * 100
)

print("Overall waste percentage:",
      round(overall_waste, 2), "%")

print("\nCleaned dataset saved at:")
print(output_path)
