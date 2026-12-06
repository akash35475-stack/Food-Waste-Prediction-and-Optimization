
import pandas as pd
import numpy as np
from pathlib import Path

# Set random seed for reproducible results
rng = np.random.default_rng(42)

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

# Generate six months of dates
dates = pd.date_range(
    start="2026-06-01",
    end="2026-11-30"
)

# Food items and their characteristics
food_items = {
    "Idli": {"demand": 180, "prepared": 220, "cost": 10},
    "Dosa": {"demand": 150, "prepared": 180, "cost": 20},
    "Poori": {"demand": 120, "prepared": 150, "cost": 15},
    "Pongal": {"demand": 100, "prepared": 130, "cost": 18},
    "Rice": {"demand": 210, "prepared": 250, "cost": 30}
}

records = []

# Generate daily food consumption records
for date in dates:

    day = date.day_name()

    # Canteen is closed on Sundays
    if day == "Sunday":
        continue

    # Generate daily conditions
    weather = rng.choice(
        ["Sunny", "Rainy", "Cloudy"],
        p=[0.5, 0.25, 0.25]
    )

    special_event = int(rng.random() < 0.08)
    exam_day = int(rng.random() < 0.12)

    # Student attendance
    attendance = int(rng.normal(450, 50))

    if day == "Saturday":
        attendance = int(attendance * 0.60)

    if weather == "Rainy":
        attendance = int(attendance * 0.85)

    if exam_day:
        attendance = int(attendance * 0.80)

    if special_event:
        attendance = int(attendance * 1.20)

    attendance = max(100, min(600, attendance))

    # Generate records for each food item
    for food, details in food_items.items():

        base_demand = details["demand"]

        # Calculate simulated actual demand
        demand = base_demand * (attendance / 450)

        if special_event:
            demand *= 1.10

        # Add random demand variation
        demand += rng.normal(0, base_demand * 0.08)

        actual_demand = max(0, int(round(demand)))

        # Traditional fixed preparation method
        prepared = details["prepared"]

        # Calculate sales, waste and shortage
        sold = min(prepared, actual_demand)
        wasted = max(0, prepared - actual_demand)
        unmet_demand = max(0, actual_demand - prepared)

        cost_per_unit = details["cost"]
        waste_cost = wasted * cost_per_unit

        records.append({
            "Date": date.strftime("%Y-%m-%d"),
            "Day": day,
            "Food_Item": food,
            "Attendance": attendance,
            "Weather": weather,
            "Special_Event": special_event,
            "Exam_Day": exam_day,
            "Prepared": prepared,
            "Actual_Demand": actual_demand,
            "Sold": sold,
            "Wasted": wasted,
            "Unmet_Demand": unmet_demand,
            "Cost_Per_Unit": cost_per_unit,
            "Waste_Cost": waste_cost
        })

# Convert records into a DataFrame
df = pd.DataFrame(records)

# Save dataset as a CSV file
file_path = DATA_DIR / "food_waste_dataset.csv"
df.to_csv(file_path, index=False)

# Display dataset summary
print("=" * 50)
print("DATASET GENERATED SUCCESSFULLY!")
print("=" * 50)

print("Total records:", len(df))
print("Total columns:", len(df.columns))
print("Total food items:", df["Food_Item"].nunique())
print("Total prepared:", df["Prepared"].sum())
print("Total sold:", df["Sold"].sum())
print("Total wasted:", df["Wasted"].sum())
print("Total unmet demand:", df["Unmet_Demand"].sum())
print("Total waste cost: Rs.", df["Waste_Cost"].sum())

print("\nFirst 5 records:")
print(df.head().to_string(index=False))

print("\nDataset saved at:")
print(file_path)
