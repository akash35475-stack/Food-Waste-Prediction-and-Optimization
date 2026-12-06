
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from pathlib import Path

# Define project directories
BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
CHARTS_DIR = RESULTS_DIR / "charts"

CHARTS_DIR.mkdir(parents=True, exist_ok=True)

# Load validation and test predictions
validation = pd.read_csv(
    RESULTS_DIR / "validation_predictions.csv"
)

test = pd.read_csv(
    RESULTS_DIR / "test_predictions.csv"
)

# Assumed shortage penalty multiplier
SHORTAGE_PENALTY = 3

print("=" * 50)
print("FOOD WASTE OPTIMIZATION STARTED")
print("=" * 50)


# Function to calculate optimized quantities
def calculate_optimization(data, buffer):

    df = data.copy()

    df["Recommended_Preparation"] = np.ceil(
        df["Predicted_Demand"] * (1 + buffer)
    ).clip(lower=0).astype(int)

    df["Optimized_Sold"] = np.minimum(
        df["Recommended_Preparation"],
        df["Actual_Demand"]
    )

    df["Optimized_Waste"] = np.maximum(
        df["Recommended_Preparation"] -
        df["Actual_Demand"], 0
    )

    df["Optimized_Shortage"] = np.maximum(
        df["Actual_Demand"] -
        df["Recommended_Preparation"], 0
    )

    df["Optimized_Waste_Cost"] = (
        df["Optimized_Waste"] *
        df["Cost_Per_Unit"]
    )

    df["Shortage_Penalty"] = (
        df["Optimized_Shortage"] *
        df["Cost_Per_Unit"] *
        SHORTAGE_PENALTY
    )

    df["Total_Optimization_Cost"] = (
        df["Optimized_Waste_Cost"] +
        df["Shortage_Penalty"]
    )

    return df


# Test safety buffers using validation data
buffer_results = []

for percentage in range(0, 31):

    buffer = percentage / 100

    optimized = calculate_optimization(
        validation, buffer
    )

    buffer_results.append({
        "Buffer_Percentage": percentage,
        "Total_Waste": optimized[
            "Optimized_Waste"
        ].sum(),
        "Total_Shortage": optimized[
            "Optimized_Shortage"
        ].sum(),
        "Waste_Cost": optimized[
            "Optimized_Waste_Cost"
        ].sum(),
        "Combined_Cost": optimized[
            "Total_Optimization_Cost"
        ].sum()
    })

buffer_comparison = pd.DataFrame(
    buffer_results
)

# Select buffer with lowest combined cost
best_index = buffer_comparison[
    "Combined_Cost"
].idxmin()

best_percentage = int(
    buffer_comparison.loc[
        best_index, "Buffer_Percentage"
    ]
)

best_buffer = best_percentage / 100

print("\nBest Safety Buffer:",
      best_percentage, "%")

# Save buffer comparison
buffer_comparison.to_csv(
    RESULTS_DIR / "buffer_comparison.csv",
    index=False
)

# Save optimization settings
pd.DataFrame([{
    "Safety_Buffer": best_buffer,
    "Shortage_Penalty_Multiplier":
        SHORTAGE_PENALTY
}]).to_csv(
    RESULTS_DIR / "optimization_settings.csv",
    index=False
)

# Apply selected buffer to unseen test data
optimized_test = calculate_optimization(
    test, best_buffer
)

# Calculate preparation cost savings
optimized_test["Original_Preparation_Cost"] = (
    optimized_test["Prepared"] *
    optimized_test["Cost_Per_Unit"]
)

optimized_test["Optimized_Preparation_Cost"] = (
    optimized_test["Recommended_Preparation"] *
    optimized_test["Cost_Per_Unit"]
)

optimized_test["Preparation_Cost_Savings"] = (
    optimized_test["Original_Preparation_Cost"] -
    optimized_test["Optimized_Preparation_Cost"]
)

# Calculate waste reduction
optimized_test["Waste_Reduction"] = (
    optimized_test["Wasted"] -
    optimized_test["Optimized_Waste"]
)

# Calculate overall results
original_prepared = optimized_test[
    "Prepared"
].sum()

optimized_prepared = optimized_test[
    "Recommended_Preparation"
].sum()

original_waste = optimized_test[
    "Wasted"
].sum()

optimized_waste = optimized_test[
    "Optimized_Waste"
].sum()

original_shortage = optimized_test[
    "Unmet_Demand"
].sum()

optimized_shortage = optimized_test[
    "Optimized_Shortage"
].sum()

original_waste_cost = optimized_test[
    "Waste_Cost"
].sum()

optimized_waste_cost = optimized_test[
    "Optimized_Waste_Cost"
].sum()

total_demand = optimized_test[
    "Actual_Demand"
].sum()

total_savings = optimized_test[
    "Preparation_Cost_Savings"
].sum()

# Calculate combined costs
original_combined_cost = (
    original_waste_cost +
    (
        optimized_test["Unmet_Demand"] *
        optimized_test["Cost_Per_Unit"] *
        SHORTAGE_PENALTY
    ).sum()
)

optimized_combined_cost = optimized_test[
    "Total_Optimization_Cost"
].sum()

# Calculate performance percentages
waste_reduction = (
    (original_waste - optimized_waste) /
    original_waste * 100
    if original_waste > 0 else np.nan
)

original_service_rate = (
    1 - original_shortage / total_demand
) * 100

optimized_service_rate = (
    1 - optimized_shortage / total_demand
) * 100

# Create overall comparison report
summary = pd.DataFrame({
    "Metric": [
        "Total Prepared",
        "Total Wasted",
        "Total Shortage",
        "Waste Cost (INR)",
        "Combined Cost (INR)",
        "Demand Fulfillment (%)"
    ],
    "Before_Optimization": [
        original_prepared,
        original_waste,
        original_shortage,
        original_waste_cost,
        original_combined_cost,
        original_service_rate
    ],
    "After_Optimization": [
        optimized_prepared,
        optimized_waste,
        optimized_shortage,
        optimized_waste_cost,
        optimized_combined_cost,
        optimized_service_rate
    ]
})

# Create food-wise comparison
food_summary = optimized_test.groupby(
    "Food_Item"
).agg(
    Original_Preparation=("Prepared", "sum"),
    Recommended_Preparation=(
        "Recommended_Preparation", "sum"
    ),
    Original_Waste=("Wasted", "sum"),
    Optimized_Waste=("Optimized_Waste", "sum"),
    Original_Shortage=("Unmet_Demand", "sum"),
    Optimized_Shortage=(
        "Optimized_Shortage", "sum"
    ),
    Cost_Savings=(
        "Preparation_Cost_Savings", "sum"
    )
)

# Save results
optimized_test.to_csv(
    RESULTS_DIR / "optimization_results.csv",
    index=False
)

summary.to_csv(
    RESULTS_DIR / "optimization_summary.csv",
    index=False
)

food_summary.to_csv(
    RESULTS_DIR / "food_optimization_summary.csv"
)

# CHART 9: Buffer optimization
plt.figure(figsize=(10, 6))

plt.plot(
    buffer_comparison["Buffer_Percentage"],
    buffer_comparison["Combined_Cost"],
    marker="o"
)

plt.axvline(
    best_percentage,
    linestyle="--",
    label=f"Best Buffer: {best_percentage}%"
)

plt.title("Safety Buffer Optimization")
plt.xlabel("Safety Buffer (%)")
plt.ylabel("Combined Cost (INR)")
plt.legend()
plt.tight_layout()

plt.savefig(
    CHARTS_DIR / "09_buffer_optimization.png",
    dpi=200
)

plt.close()

# CHART 10: Food waste comparison
food_summary[
    ["Original_Waste", "Optimized_Waste"]
].plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title("Food Waste Before vs After Optimization")
plt.xlabel("Food Item")
plt.ylabel("Wasted Servings")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    CHARTS_DIR / "10_waste_reduction.png",
    dpi=200
)

plt.close()

# CHART 11: Waste cost comparison
plt.figure(figsize=(8, 6))

plt.bar(
    ["Before Optimization", "After Optimization"],
    [original_waste_cost, optimized_waste_cost]
)

plt.title("Food Waste Cost Comparison")
plt.ylabel("Waste Cost (INR)")
plt.tight_layout()

plt.savefig(
    CHARTS_DIR / "11_cost_comparison.png",
    dpi=200
)

plt.close()

# CHART 12: Shortage comparison
food_summary[
    ["Original_Shortage", "Optimized_Shortage"]
].plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title("Food Shortage Before vs After Optimization")
plt.xlabel("Food Item")
plt.ylabel("Unfulfilled Servings")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    CHARTS_DIR / "12_shortage_comparison.png",
    dpi=200
)

plt.close()

# Display final results
print("\n" + "=" * 50)
print("FINAL OPTIMIZATION RESULTS")
print("=" * 50)

print("Test records:", len(optimized_test))

print("Best safety buffer:",
      best_percentage, "%")

print("\nOriginal wasted servings:",
      original_waste)

print("Optimized wasted servings:",
      optimized_waste)

print("Waste reduction:",
      round(waste_reduction, 2), "%")

print("\nOriginal waste cost: Rs.",
      original_waste_cost)

print("Optimized waste cost: Rs.",
      optimized_waste_cost)

print("Preparation cost savings: Rs.",
      total_savings)

print("\nOriginal shortage:",
      original_shortage)

print("Optimized shortage:",
      optimized_shortage)

print("Original demand fulfillment:",
      round(original_service_rate, 2), "%")

print("Optimized demand fulfillment:",
      round(optimized_service_rate, 2), "%")

print("\nOriginal combined cost: Rs.",
      original_combined_cost)

print("Optimized combined cost: Rs.",
      optimized_combined_cost)

print("\n" + "=" * 50)
print("FOOD WASTE OPTIMIZATION COMPLETED!")
print("=" * 50)

print("\nResults saved at:")
print(RESULTS_DIR)
