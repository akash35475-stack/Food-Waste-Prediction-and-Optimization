
import unittest
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from openpyxl import load_workbook

# Define project directories
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
CHARTS_DIR = RESULTS_DIR / "charts"


class TestFoodWasteProject(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.dataset = pd.read_csv(
            DATA_DIR / "cleaned_dataset.csv"
        )

        cls.validation = pd.read_csv(
            RESULTS_DIR / "validation_predictions.csv"
        )

        cls.test_data = pd.read_csv(
            RESULTS_DIR / "test_predictions.csv"
        )

        cls.optimization = pd.read_csv(
            RESULTS_DIR / "optimization_results.csv"
        )

        cls.settings = pd.read_csv(
            RESULTS_DIR / "optimization_settings.csv"
        )

        cls.prediction = pd.read_csv(
            RESULTS_DIR / "daily_prediction_report.csv"
        )

        cls.model = joblib.load(
            MODELS_DIR / "demand_model.pkl"
        )

    # TEST 1: Required files
    def test_01_required_files(self):

        required_files = [
            DATA_DIR / "food_waste_dataset.csv",
            DATA_DIR / "cleaned_dataset.csv",
            MODELS_DIR / "demand_model.pkl",
            RESULTS_DIR / "model_comparison.csv",
            RESULTS_DIR / "test_metrics.csv",
            RESULTS_DIR / "optimization_results.csv",
            RESULTS_DIR / "daily_prediction_report.csv",
            RESULTS_DIR / "Food_Waste_Final_Report.xlsx"
        ]

        for file in required_files:

            self.assertTrue(
                file.exists(),
                f"Missing file: {file.name}"
            )

    # TEST 2: Dataset quality
    def test_02_dataset_quality(self):

        self.assertGreater(len(self.dataset), 0)

        self.assertEqual(
            self.dataset.isnull().sum().sum(),
            0
        )

        self.assertEqual(
            self.dataset.duplicated().sum(),
            0
        )

        self.assertEqual(
            self.dataset.duplicated(
                subset=["Date", "Food_Item"]
            ).sum(),
            0
        )

    # TEST 3: Food quantity consistency
    def test_03_food_quantity_consistency(self):

        df = self.dataset

        self.assertTrue(
            (
                df["Prepared"] ==
                df["Sold"] + df["Wasted"]
            ).all()
        )

        self.assertTrue(
            (
                df["Actual_Demand"] ==
                df["Sold"] + df["Unmet_Demand"]
            ).all()
        )

        self.assertTrue(
            (
                df["Waste_Cost"] ==
                df["Wasted"] * df["Cost_Per_Unit"]
            ).all()
        )

    # TEST 4: Chronological data splitting
    def test_04_chronological_split(self):

        dates = sorted(
            self.dataset["Date"].unique()
        )

        train_end = int(len(dates) * 0.60)
        validation_end = int(len(dates) * 0.80)

        train_dates = set(dates[:train_end])

        validation_dates = set(
            self.validation["Date"]
        )

        test_dates = set(
            self.test_data["Date"]
        )

        self.assertEqual(
            validation_dates,
            set(dates[train_end:validation_end])
        )

        self.assertEqual(
            test_dates,
            set(dates[validation_end:])
        )

        self.assertLess(
            max(train_dates),
            min(validation_dates)
        )

        self.assertLess(
            max(validation_dates),
            min(test_dates)
        )

        self.assertTrue(
            validation_dates.isdisjoint(test_dates)
        )

    # TEST 5: Saved model
    def test_05_model_loading(self):

        self.assertIsNotNone(self.model)

        self.assertTrue(
            hasattr(self.model, "predict")
        )

    # TEST 6: Model predictions
    def test_06_model_prediction(self):

        features = [
            "Food_Item",
            "Weather",
            "Attendance",
            "Special_Event",
            "Exam_Day",
            "Day_Number",
            "Month",
            "Is_Weekend"
        ]

        inputs = self.test_data[features]

        predictions = np.maximum(
            self.model.predict(inputs), 0
        )

        self.assertEqual(
            len(predictions),
            len(inputs)
        )

        self.assertTrue(
            np.isfinite(predictions).all()
        )

        np.testing.assert_allclose(
            predictions,
            self.test_data["Predicted_Demand"],
            rtol=1e-6,
            atol=1e-6
        )

    # TEST 7: Safety buffer
    def test_07_safety_buffer(self):

        buffer = float(
            self.settings.iloc[0]["Safety_Buffer"]
        )

        self.assertGreaterEqual(buffer, 0)
        self.assertLessEqual(buffer, 0.30)

        comparison = pd.read_csv(
            RESULTS_DIR / "buffer_comparison.csv"
        )

        best_row = comparison.loc[
            comparison["Combined_Cost"].idxmin()
        ]

        self.assertAlmostEqual(
            buffer,
            best_row["Buffer_Percentage"] / 100
        )

    # TEST 8: Optimization calculations
    def test_08_optimization_calculations(self):

        df = self.optimization

        buffer = float(
            self.settings.iloc[0]["Safety_Buffer"]
        )

        expected = np.ceil(
            df["Predicted_Demand"] * (1 + buffer)
        ).astype(int)

        np.testing.assert_array_equal(
            df["Recommended_Preparation"],
            expected
        )

        np.testing.assert_array_equal(
            df["Optimized_Waste"],
            np.maximum(
                df["Recommended_Preparation"] -
                df["Actual_Demand"], 0
            )
        )

        np.testing.assert_array_equal(
            df["Optimized_Shortage"],
            np.maximum(
                df["Actual_Demand"] -
                df["Recommended_Preparation"], 0
            )
        )

    # TEST 9: Cost savings
    def test_09_cost_calculation(self):

        df = self.optimization

        expected_savings = (
            df["Prepared"] -
            df["Recommended_Preparation"]
        ) * df["Cost_Per_Unit"]

        np.testing.assert_allclose(
            df["Preparation_Cost_Savings"],
            expected_savings
        )

        np.testing.assert_allclose(
            df["Optimized_Waste_Cost"],
            df["Optimized_Waste"] *
            df["Cost_Per_Unit"]
        )

    # TEST 10: Daily prediction report
    def test_10_daily_prediction(self):

        df = self.prediction

        self.assertEqual(
            len(df),
            self.dataset["Food_Item"].nunique()
        )

        self.assertEqual(
            set(df["Food_Item"]),
            set(self.dataset["Food_Item"])
        )

        self.assertTrue(
            (df["Predicted_Demand"] >= 0).all()
        )

        self.assertTrue(
            (df["Recommended_Preparation"] >= 0).all()
        )

        self.assertTrue(
            (
                df["Recommended_Preparation"] >=
                df["Predicted_Demand"]
            ).all()
        )

    # TEST 11: Excel report
    def test_11_excel_report(self):

        workbook = load_workbook(
            RESULTS_DIR / "Food_Waste_Final_Report.xlsx",
            read_only=True
        )

        try:

            expected_sheets = [
                "Executive Summary",
                "Food Waste Analysis",
                "Model Comparison",
                "Test Performance",
                "Optimization Summary",
                "Food-wise Optimization",
                "Daily Prediction",
                "Prediction Inputs",
                "Visual Analysis"
            ]

            self.assertEqual(
                len(workbook.sheetnames), 9
            )

            for sheet in expected_sheets:

                self.assertIn(
                    sheet,
                    workbook.sheetnames
                )

        finally:

            workbook.close()

    # TEST 12: Generated graphs
    def test_12_generated_charts(self):

        charts = list(
            CHARTS_DIR.glob("*.png")
        )

        self.assertEqual(len(charts), 12)

        for chart in charts:

            self.assertGreater(
                chart.stat().st_size,
                0
            )


# Execute all tests
if __name__ == "__main__":

    print("=" * 60)
    print("FOOD WASTE PROJECT TESTING")
    print("=" * 60, flush=True)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        TestFoodWasteProject
    )

    runner = unittest.TextTestRunner(
        verbosity=2
    )

    result = runner.run(suite)

    # Save testing summary
    report = pd.DataFrame([{
        "Total_Tests": result.testsRun,
        "Passed": (
            result.testsRun -
            len(result.failures) -
            len(result.errors)
        ),
        "Failed": len(result.failures),
        "Errors": len(result.errors),
        "Status": (
            "PASSED"
            if result.wasSuccessful()
            else "FAILED"
        )
    }])

    report.to_csv(
        RESULTS_DIR / "testing_report.csv",
        index=False
    )

    print("\n" + "=" * 60)

    if result.wasSuccessful():

        print("ALL PROJECT TESTS PASSED SUCCESSFULLY!")

    else:

        print("SOME TESTS FAILED. REVIEW THE ERRORS.")

    print("=" * 60)

    print(report.to_string(index=False))

    print("\nTesting report saved at:")
    print(RESULTS_DIR / "testing_report.csv")

    raise SystemExit(
        0 if result.wasSuccessful() else 1
    )
