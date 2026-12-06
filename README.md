# Food Waste Prediction and Optimization Using Python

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
| Dataset records | 785 |
| Operating days | 157 |
| Food categories | 5 |
| Selected ML model | Random Forest |
| Test MAE | 11.61 |
| Test RMSE | 15.38 |
| Test R2 score | 0.9132 |
| Optimal safety buffer | 7% |
| Original wasted servings | 8,764 |
| Optimized wasted servings | 1,736 |
| Simulated waste reduction | 80.19% |
| Estimated preparation cost savings | INR 136,859.00 |
| Original unmet demand | 231 |
| Optimized unmet demand | 444 |
| Original demand fulfillment | 98.91% |
| Optimized demand fulfillment | 97.91% |
| Automated tests passed | 12/12 |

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
.venv\Scripts\Activate.ps1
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
