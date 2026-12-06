
import pandas as pd
from pathlib import Path

from openpyxl.styles import (
    Font,
    PatternFill,
    Alignment,
    Border,
    Side
)

from openpyxl.drawing.image import Image
from openpyxl.utils import get_column_letter

# Define project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
CHARTS_DIR = RESULTS_DIR / "charts"

print("=" * 60)
print("FINAL REPORT GENERATION STARTED")
print("=" * 60)

# Load project results
dataset = pd.read_csv(
    DATA_DIR / "cleaned_dataset.csv"
)

food_analysis = pd.read_csv(
    RESULTS_DIR / "food_waste_summary.csv"
)

model_comparison = pd.read_csv(
    RESULTS_DIR / "model_comparison.csv"
)

test_metrics = pd.read_csv(
    RESULTS_DIR / "test_metrics.csv"
)

optimization_summary = pd.read_csv(
    RESULTS_DIR / "optimization_summary.csv"
)

food_optimization = pd.read_csv(
    RESULTS_DIR / "food_optimization_summary.csv"
)

optimization_results = pd.read_csv(
    RESULTS_DIR / "optimization_results.csv"
)

settings = pd.read_csv(
    RESULTS_DIR / "optimization_settings.csv"
)

daily_prediction = pd.read_csv(
    RESULTS_DIR / "daily_prediction_report.csv"
)

prediction_inputs = pd.read_csv(
    RESULTS_DIR / "prediction_inputs.csv"
)

# Calculate key performance indicators
original_waste = optimization_results[
    "Wasted"
].sum()

optimized_waste = optimization_results[
    "Optimized_Waste"
].sum()

waste_reduction = (
    (original_waste - optimized_waste)
    / original_waste * 100
    if original_waste > 0 else None
)

cost_savings = optimization_results[
    "Preparation_Cost_Savings"
].sum()

total_demand = optimization_results[
    "Actual_Demand"
].sum()

original_shortage = optimization_results[
    "Unmet_Demand"
].sum()

optimized_shortage = optimization_results[
    "Optimized_Shortage"
].sum()

original_fulfillment = (
    1 - original_shortage / total_demand
) * 100

optimized_fulfillment = (
    1 - optimized_shortage / total_demand
) * 100

best_model = test_metrics.iloc[0]["Model"]

test_mae = test_metrics.iloc[0]["MAE"]

test_rmse = test_metrics.iloc[0]["RMSE"]

test_r2 = test_metrics.iloc[0]["R2_Score"]

safety_buffer = (
    settings.iloc[0]["Safety_Buffer"] * 100
)

# Create executive summary
executive_summary = pd.DataFrame({
    "Metric": [
        "Project Name",
        "Industry",
        "Dataset Type",
        "Total Dataset Records",
        "Operating Days",
        "Food Items",
        "Selected ML Model",
        "Test Records",
        "Test MAE",
        "Test RMSE",
        "Test R2 Score",
        "Optimal Safety Buffer (%)",
        "Original Wasted Servings",
        "Optimized Wasted Servings",
        "Waste Reduction (%)",
        "Preparation Cost Savings (INR)",
        "Original Unmet Demand",
        "Optimized Unmet Demand",
        "Original Demand Fulfillment (%)",
        "Optimized Demand Fulfillment (%)",
        "Shortage Penalty Multiplier",
        "Project Limitation"
    ],
    "Result": [
        "Food Waste Prediction and Optimization",
        "College Canteen",
        "Synthetic / Simulated Data",
        len(dataset),
        dataset["Date"].nunique(),
        dataset["Food_Item"].nunique(),
        best_model,
        len(optimization_results),
        round(test_mae, 2),
        round(test_rmse, 2),
        round(test_r2, 4),
        round(safety_buffer, 2),
        original_waste,
        optimized_waste,
        round(waste_reduction, 2)
        if waste_reduction is not None
        else "Not applicable",
        cost_savings,
        original_shortage,
        optimized_shortage,
        round(original_fulfillment, 2),
        round(optimized_fulfillment, 2),
        settings.iloc[0][
            "Shortage_Penalty_Multiplier"
        ],
        "Simulation results; not real-world savings"
    ]
})

# Define Excel report path
output_path = (
    RESULTS_DIR / "Food_Waste_Final_Report.xlsx"
)

# Create Excel workbook
with pd.ExcelWriter(
    output_path,
    engine="openpyxl"
) as writer:

    sheets = {
        "Executive Summary": executive_summary,
        "Food Waste Analysis": food_analysis,
        "Model Comparison": model_comparison,
        "Test Performance": test_metrics,
        "Optimization Summary": optimization_summary,
        "Food-wise Optimization": food_optimization,
        "Daily Prediction": daily_prediction,
        "Prediction Inputs": prediction_inputs
    }

    # Write data into worksheets
    for sheet_name, dataframe in sheets.items():

        dataframe.to_excel(
            writer,
            sheet_name=sheet_name,
            index=False
        )

        print("Worksheet created:", sheet_name)

    workbook = writer.book

    # Define formatting styles
    header_fill = PatternFill(
        "solid",
        fgColor="17365D"
    )

    header_font = Font(
        color="FFFFFF",
        bold=True,
        size=11
    )

    alternate_fill = PatternFill(
        "solid",
        fgColor="EAF2F8"
    )

    white_fill = PatternFill(
        "solid",
        fgColor="FFFFFF"
    )

    thin_border = Border(
        bottom=Side(
            style="thin",
            color="D9E2F3"
        )
    )

    # Format all data worksheets
    for worksheet in workbook.worksheets:

        worksheet.freeze_panes = "A2"

        worksheet.sheet_view.showGridLines = False

        worksheet.auto_filter.ref = (
            worksheet.dimensions
        )

        worksheet.row_dimensions[1].height = 30

        # Format headers
        for cell in worksheet[1]:

            cell.fill = header_fill
            cell.font = header_font

            cell.alignment = Alignment(
                horizontal="center",
                vertical="center",
                wrap_text=True
            )

        # Format data rows
        for row in worksheet.iter_rows(
            min_row=2
        ):

            for cell in row:

                cell.fill = (
                    alternate_fill
                    if cell.row % 2 == 0
                    else white_fill
                )

                cell.font = Font(
                    size=11,
                    color="243447"
                )

                cell.border = thin_border

                cell.alignment = Alignment(
                    vertical="center",
                    wrap_text=True
                )

                if isinstance(cell.value, float):

                    cell.number_format = "0.00"

                if (
                    worksheet.title == "Executive Summary"
                    and cell.column == 2
                    and worksheet.cell(
                        cell.row, 1
                    ).value == "Test R2 Score"
                ):

                    cell.number_format = "0.0000"

            worksheet.row_dimensions[
                row[0].row
            ].height = 30

        # Adjust column widths
        for column in worksheet.columns:

            max_length = max(
                len(str(cell.value))
                if cell.value is not None
                else 0
                for cell in column
            )

            column_letter = get_column_letter(
                column[0].column
            )

            worksheet.column_dimensions[
                column_letter
            ].width = min(
                max(max_length + 4, 18),
                65
            )

        # Preserve precision of R2 scores
        for cell in worksheet[1]:

            if cell.value == "R2_Score":

                for row_number in range(
                    2, worksheet.max_row + 1
                ):

                    worksheet.cell(
                        row_number,
                        cell.column
                    ).number_format = "0.0000"

    # Create visual analysis worksheet
    visual_sheet = workbook.create_sheet(
        "Visual Analysis"
    )

    visual_sheet.sheet_view.showGridLines = False

    visual_sheet.merge_cells("A1:T2")

    visual_sheet["A1"] = (
        "FOOD WASTE - VISUAL ANALYSIS"
    )

    visual_sheet["A1"].font = Font(
        size=18,
        bold=True,
        color="FFFFFF"
    )

    visual_sheet["A1"].fill = header_fill

    visual_sheet["A1"].alignment = Alignment(
        horizontal="center",
        vertical="center"
    )

    # Embed all generated charts
    chart_files = sorted(
        CHARTS_DIR.glob("*.png")
    )

    for index, chart_file in enumerate(
        chart_files
    ):

        chart_image = Image(str(chart_file))

        scale = min(
            600 / chart_image.width,
            380 / chart_image.height
        )

        chart_image.width *= scale
        chart_image.height *= scale

        row_number = 4 + (index // 2) * 23

        column_letter = (
            "A" if index % 2 == 0 else "L"
        )

        visual_sheet.add_image(
            chart_image,
            f"{column_letter}{row_number}"
        )

        print("Chart embedded:", chart_file.name)

    print("Worksheet created: Visual Analysis")

# Display final project results
print("\n" + "=" * 60)
print("FINAL PROJECT PERFORMANCE")
print("=" * 60)

print("Dataset records:", len(dataset))
print("Selected model:", best_model)
print("Test MAE:", round(test_mae, 2))
print("Test RMSE:", round(test_rmse, 2))
print("Test R2 Score:", round(test_r2, 4))

print("Safety buffer:", safety_buffer, "%")

print("Original wasted servings:", original_waste)
print("Optimized wasted servings:", optimized_waste)

print(
    "Waste reduction:",
    round(waste_reduction, 2)
    if waste_reduction is not None
    else "Not applicable",
    "%"
)

print("Preparation cost savings: Rs.", cost_savings)

print("Original unmet demand:", original_shortage)
print("Optimized unmet demand:", optimized_shortage)

print(
    "Original demand fulfillment:",
    round(original_fulfillment, 2), "%"
)

print(
    "Optimized demand fulfillment:",
    round(optimized_fulfillment, 2), "%"
)

print("Total worksheets: 9")
print("Total charts embedded:", len(chart_files))

print("\n" + "=" * 60)
print("FINAL EXCEL REPORT GENERATED SUCCESSFULLY!")
print("=" * 60)

print("\nReport saved at:")
print(output_path)
