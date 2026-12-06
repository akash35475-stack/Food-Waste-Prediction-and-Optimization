
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Define project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
CHARTS_DIR = RESULTS_DIR / "charts"

CHARTS_DIR.mkdir(parents=True, exist_ok=True)

# Load cleaned dataset
df = pd.read_csv(
    DATA_DIR / "cleaned_dataset.csv"
)

df["Date"] = pd.to_datetime(df["Date"])

# Set chart appearance
sns.set_theme(style="whitegrid")

print("=" * 50)
print("EXPLORATORY DATA ANALYSIS STARTED")
print("=" * 50)

# Function to save charts
def save_chart(filename):
    plt.tight_layout()
    plt.savefig(
        CHARTS_DIR / filename,
        dpi=200,
        bbox_inches="tight"
    )
    plt.close()
    print("Chart generated:", filename)


# CHART 1: Food wastage by food item
food_waste = df.groupby("Food_Item")["Wasted"].sum()
food_waste = food_waste.sort_values(ascending=False)

plt.figure(figsize=(10, 6))
food_waste.plot(kind="bar")
plt.title("Total Food Wastage by Food Item")
plt.xlabel("Food Item")
plt.ylabel("Wasted Servings")
plt.xticks(rotation=0)

save_chart("01_food_wastage.png")


# CHART 2: Average daily wastage by weekday
day_order = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday"
]

daily_waste = df.groupby(
    ["Date", "Day"]
)["Wasted"].sum().reset_index()

day_waste = daily_waste.groupby(
    "Day"
)["Wasted"].mean().reindex(day_order)

plt.figure(figsize=(10, 6))
day_waste.plot(kind="bar")
plt.title("Average Daily Food Wastage by Weekday")
plt.xlabel("Day of the Week")
plt.ylabel("Average Wasted Servings")
plt.xticks(rotation=25)

save_chart("02_weekday_wastage.png")


# CHART 3: Financial loss due to wastage
waste_cost = df.groupby(
    "Food_Item"
)["Waste_Cost"].sum()

plt.figure(figsize=(10, 6))
waste_cost.sort_values(
    ascending=False
).plot(kind="bar")

plt.title("Preparation Cost of Wasted Food")
plt.xlabel("Food Item")
plt.ylabel("Waste Cost (INR)")
plt.xticks(rotation=0)

save_chart("03_financial_loss.png")


# CHART 4: Attendance vs actual demand
plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="Attendance",
    y="Actual_Demand",
    hue="Food_Item",
    alpha=0.6
)

plt.title("Student Attendance vs Food Demand")
plt.xlabel("Student Attendance")
plt.ylabel("Actual Demand (Servings)")

save_chart("04_attendance_vs_demand.png")


# CHART 5: Preparation vs actual demand
comparison = df.groupby("Food_Item")[
    ["Prepared", "Actual_Demand"]
].mean()

comparison.plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title("Average Preparation vs Actual Demand")
plt.xlabel("Food Item")
plt.ylabel("Average Daily Servings")
plt.xticks(rotation=0)

save_chart("05_preparation_vs_demand.png")


# CHART 6: Monthly food wastage trend
monthly_waste = df.groupby(
    df["Date"].dt.to_period("M")
)["Wasted"].sum()

monthly_waste.index = monthly_waste.index.astype(str)

plt.figure(figsize=(10, 6))

monthly_waste.plot(
    kind="line",
    marker="o",
    linewidth=2
)

plt.title("Monthly Food Wastage Trend")
plt.xlabel("Month")
plt.ylabel("Wasted Servings")
plt.xticks(rotation=25)

save_chart("06_monthly_wastage.png")


# Generate statistical summary
summary = df.groupby("Food_Item").agg(
    Total_Prepared=("Prepared", "sum"),
    Total_Demand=("Actual_Demand", "sum"),
    Total_Sold=("Sold", "sum"),
    Total_Wasted=("Wasted", "sum"),
    Total_Unmet_Demand=("Unmet_Demand", "sum"),
    Total_Waste_Cost=("Waste_Cost", "sum")
)

summary["Waste_Percentage"] = (
    summary["Total_Wasted"] /
    summary["Total_Prepared"] * 100
).round(2)

summary = summary.sort_values(
    "Total_Wasted",
    ascending=False
)

summary.to_csv(
    RESULTS_DIR / "food_waste_summary.csv"
)

# Calculate overall statistics
total_prepared = df["Prepared"].sum()
total_sold = df["Sold"].sum()
total_wasted = df["Wasted"].sum()
total_cost = df["Waste_Cost"].sum()
total_shortage = df["Unmet_Demand"].sum()

waste_percentage = (
    total_wasted / total_prepared * 100
)

# Display analysis results
print("\n" + "=" * 50)
print("FOOD WASTE ANALYSIS SUMMARY")
print("=" * 50)

print("Total prepared:", total_prepared)
print("Total sold:", total_sold)
print("Total wasted:", total_wasted)
print("Total unmet demand:", total_shortage)

print(
    "Overall waste percentage:",
    round(waste_percentage, 2), "%"
)

print("Total waste cost: Rs.", total_cost)

print(
    "Highest wasted food:",
    food_waste.idxmax()
)

print(
    "Weekday with highest average waste:",
    day_waste.idxmax()
)

print("\nFood-wise summary:")
print(summary.to_string())

print("\n" + "=" * 50)
print("DATA ANALYSIS COMPLETED SUCCESSFULLY!")
print("=" * 50)

print("\nCharts saved at:")
print(CHARTS_DIR)

print("\nSummary saved at:")
print(RESULTS_DIR / "food_waste_summary.csv")
