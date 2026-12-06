
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"

# Load actual project results
dataset = pd.read_csv(
    DATA_DIR / "cleaned_dataset.csv"
)

metrics = pd.read_csv(
    RESULTS_DIR / "test_metrics.csv"
).iloc[0]

optimization = pd.read_csv(
    RESULTS_DIR / "optimization_results.csv"
)

settings = pd.read_csv(
    RESULTS_DIR / "optimization_settings.csv"
).iloc[0]

testing = pd.read_csv(
    RESULTS_DIR / "testing_report.csv"
).iloc[0]

# Calculate performance
original_waste = optimization["Wasted"].sum()

optimized_waste = optimization[
    "Optimized_Waste"
].sum()

waste_reduction = (
    (original_waste - optimized_waste)
    / original_waste * 100
    if original_waste > 0 else 0
)

cost_savings = optimization[
    "Preparation_Cost_Savings"
].sum()

total_demand = optimization[
    "Actual_Demand"
].sum()

original_shortage = optimization[
    "Unmet_Demand"
].sum()

optimized_shortage = optimization[
    "Optimized_Shortage"
].sum()

original_fulfillment = (
    1 - original_shortage / total_demand
) * 100

optimized_fulfillment = (
    1 - optimized_shortage / total_demand
) * 100

# Generate README content
readme = f"""# Food Waste Prediction and Optimization Using Python

## Project Overview

A Python-based machine learning project designed
to predict food demand and optimize food preparation
quantities in a college canteen.

The system analyzes historical consumption patterns,
student attendance, weather conditions, examination
schedules and special events to recommend daily
food preparation quantities.

## Problem Statement

College canteens often prepare fixed quantities of
food without considering variations in daily demand.
This can lead to excessive food wastage, unnecessary
preparation costs and occasional food shortages.

## Proposed Solution

Develop a data-driven demand forecasting and
optimization system that recommends preparation
quantities based on predicted demand and a
validation-selected safety buffer.

## Project Results

The following results were obtained using held-out
synthetic test data.

| Performance Metric | Result |
|---|---:|
| Dataset records | {len(dataset)} |
| Operating days | {dataset["Date"].nunique()} |
| Food categories | {dataset["Food_Item"].nunique()} |
| Selected ML model | {metrics["Model"]} |
| Test MAE | {metrics["MAE"]:.2f} |
| Test RMSE | {metrics["RMSE"]:.2f} |
| Test R2 score | {metrics["R2_Score"]:.4f} |
| Optimal safety buffer | {settings["Safety_Buffer"] * 100:.0f}% |
| Original wasted servings | {original_waste:,} |
| Optimized wasted servings | {optimized_waste:,} |
| Simulated waste reduction | {waste_reduction:.2f}% |
| Estimated preparation cost savings | INR {cost_savings:,.2f} |
| Original unmet demand | {original_shortage:,} |
| Optimized unmet demand | {optimized_shortage:,} |
| Original demand fulfillment | {original_fulfillment:.2f}% |
| Optimized demand fulfillment | {optimized_fulfillment:.2f}% |
| Automated tests passed | {testing["Passed"]}/{testing["Total_Tests"]} |

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- OpenPyXL
- Unittest

## Project Workflow

1. Synthetic dataset generation
2. Data preprocessing and validation
3. Feature engineering
4. Exploratory data analysis
5. Machine learning model training
6. Model performance evaluation
7. Safety buffer optimization
8. Future demand prediction
9. Automated Excel report generation
10. Automated project testing

## Dataset Description

The dataset contains six months of simulated college
canteen operations from June to November 2026.

Food categories:

- Idli
- Dosa
- Poori
- Pongal
- Rice

The dataset includes attendance, weather, special
events, examination schedules, preparation quantities,
actual demand, sales, wastage and preparation costs.

## Machine Learning Models

The following prediction methods were compared:

- Historical Average (Baseline)
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

The dataset was divided chronologically into
approximately 60% training, 20% validation and
20% testing data.

The best-performing model was selected using
validation Mean Absolute Error (MAE).

## Optimization Method

The optimization algorithm evaluates safety buffers
from 0% to 30% using grid search.

The objective is to minimize the combined cost of
food wastage and unmet demand.

Recommended Preparation =
Ceiling(Predicted Demand x (1 + Safety Buffer))

The shortage penalty is assumed to be three times
the preparation cost per serving.

The selected buffer is evaluated on held-out
test data.

## Data Visualizations

### Food Wastage Analysis

![Food Wastage](results/charts/01_food_wastage.png)

### Attendance vs Food Demand

![Attendance](results/charts/04_attendance_vs_demand.png)

### Machine Learning Model Comparison

![Model Comparison](results/charts/07_model_comparison.png)

### Actual vs Predicted Demand

![Predictions](results/charts/08_actual_vs_predicted.png)

### Safety Buffer Optimization

![Buffer](results/charts/09_buffer_optimization.png)

### Food Waste Before and After Optimization

![Waste Reduction](results/charts/10_waste_reduction.png)

### Food Shortage Comparison

![Shortage](results/charts/12_shortage_comparison.png)

## Project Structure

```
Food-Waste-Optimization/
|
|-- data/
|   |-- food_waste_dataset.csv
|   |-- cleaned_dataset.csv
|
|-- models/
|   |-- demand_model.pkl
|
|-- results/
|   |-- charts/
|   |-- Food_Waste_Final_Report.xlsx
|   |-- CSV analysis and prediction reports
|
|-- src/
|   |-- generate_dataset.py
|   |-- preprocessing.py
|   |-- data_analysis.py
|   |-- train_model.py
|   |-- optimization.py
|   |-- prediction.py
|   |-- generate_report.py
|   |-- generate_readme.py
|
|-- tests/
|   |-- test_project.py
|
|-- requirements.txt
|-- .gitignore
|-- README.md
```

## Installation

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\\Scripts\\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## How to Run

Execute the following commands in order
from the project root:

```bash
python src/generate_dataset.py
python src/preprocessing.py
python src/data_analysis.py
python src/train_model.py
python src/optimization.py
python src/prediction.py
python src/generate_report.py
python tests/test_project.py
python src/generate_readme.py
```

The prediction script accepts interactive inputs
through the terminal.

## Final Deliverables

- Synthetic historical dataset
- Cleaned dataset
- Trained machine learning model
- Model performance reports
- Food preparation recommendations
- Optimization reports
- 12 analytical visualizations
- Automated Excel workbook with 9 worksheets
- Automated testing report

[Download Final Excel Report](results/Food_Waste_Final_Report.xlsx)

## Limitations

- The dataset is synthetic and does not represent
  actual college canteen transactions.
- Reported savings and waste reductions are
  simulation results, not verified business outcomes.
- Future attendance and weather must be estimated
  before making predictions.
- The shortage penalty is an assumed cost.
- Real-world validation is required before deployment.

## Future Enhancements

- Train using real canteen transaction data.
- Integrate historical weather and attendance records.
- Incorporate seasonal and festival demand patterns.
- Develop food-specific safety buffers.
- Explore time-series forecasting techniques.
- Include inventory and ingredient-level optimization.

## Author

Akash

Master of Computer Applications (MCA)

Python | Data Analysis | Machine Learning
"""

# Save README file
output_path = BASE_DIR / "README.md"

output_path.write_text(
    readme,
    encoding="utf-8"
)

print("=" * 60)
print("README GENERATED SUCCESSFULLY!")
print("=" * 60)

print("Selected Model:", metrics["Model"])
print("Test MAE:", round(metrics["MAE"], 2))
print("Test R2 Score:", round(metrics["R2_Score"], 4))
print("Waste Reduction:", round(waste_reduction, 2), "%")
print("Preparation Cost Savings: Rs.", cost_savings)
print("Original Shortage:", original_shortage)
print("Optimized Shortage:", optimized_shortage)
print("Demand Fulfillment:", round(optimized_fulfillment, 2), "%")
print("Tests Passed:", testing["Passed"])

print("\nREADME saved at:")
print(output_path)
