import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parents[2]

test_path = BASE_DIR / "data" / "features" / "forecast_test.csv"

prediction_files = {
    "Random Forest": BASE_DIR / "artifacts" / "model_metrics" / "forecast_predictions.csv",
    "Previous Gradient Boosting": BASE_DIR / "artifacts" / "model_metrics" / "gradient_boosting_predictions.csv",
    "Improved Gradient Boosting": BASE_DIR / "artifacts" / "model_metrics" / "improved_gradient_boosting_predictions.csv",
}

output_dir = BASE_DIR / "artifacts" / "model_metrics"


def main():
    print("=" * 60)
    print("RETAILSENSE - IMPROVED FORECASTING MODEL COMPARISON")
    print("=" * 60)

    test_df = pd.read_csv(test_path)
    test_df["sales_date"] = pd.to_datetime(test_df["sales_date"])

    # Prepare a common comparison dataset
    comparison = test_df[
        ["sales_date", "stockcode", "quantity_sold", "lag_1", "lag_7"]
    ].copy()
    comparison = comparison.rename(
        columns={
            "quantity_sold": "actual_quantity",
            "lag_1": "Lag-1 Baseline",
            "lag_7": "Lag-7 Baseline",
        }
    )

    # Load model predictions
    for model_name, file_path in prediction_files.items():
        predictions = pd.read_csv(file_path)
        predictions["sales_date"] = pd.to_datetime(predictions["sales_date"])
        predictions = predictions[
            ["sales_date", "stockcode", "predicted_quantity"]
        ].rename(columns={"predicted_quantity": model_name})
        comparison = comparison.merge(
            predictions,
            on=["sales_date", "stockcode"],
            how="inner",
            validate="one_to_one",
        )

    # Check that every model has predictions for the same observations
    print(f"\nMatched test observations: {len(comparison)}")
    if len(comparison) != len(test_df):
        raise ValueError("Prediction rows do not match the complete test dataset.")

    model_columns = [
        "Lag-1 Baseline",
        "Lag-7 Baseline",
        "Random Forest",
        "Previous Gradient Boosting",
        "Improved Gradient Boosting",
    ]

    # Overall pooled metrics (all 590 observations together)
    overall_results = []
    for model_name in model_columns:
        actual = comparison["actual_quantity"]
        predicted = comparison[model_name]

        mae = mean_absolute_error(actual, predicted)
        rmse = np.sqrt(mean_squared_error(actual, predicted))
        r2 = r2_score(actual, predicted)

        overall_results.append({
            "Model": model_name,
            "MAE": round(mae, 2),
            "RMSE": round(rmse, 2),
            "R2": round(r2, 4),
        })

    overall_df = pd.DataFrame(overall_results).sort_values(by="MAE")

    # Product-wise metrics
    product_results = []
    for stockcode, group in comparison.groupby("stockcode"):
        for model_name in model_columns:
            actual = group["actual_quantity"]
            predicted = group[model_name]

            mae = mean_absolute_error(actual, predicted)
            rmse = np.sqrt(mean_squared_error(actual, predicted))
            r2 = r2_score(actual, predicted)

            product_results.append({
                "stockcode": stockcode,
                "Model": model_name,
                "MAE": mae,
                "RMSE": rmse,
                "R2": r2,
            })

    product_df = pd.DataFrame(product_results)

    # Macro-average metrics (each of the 5 products weighted equally)
    macro_df = (
        product_df.groupby("Model")[["MAE", "RMSE", "R2"]]
        .mean()
        .reset_index()
        .sort_values(by="MAE")
    )
    macro_df["MAE"] = macro_df["MAE"].round(2)
    macro_df["RMSE"] = macro_df["RMSE"].round(2)
    macro_df["R2"] = macro_df["R2"].round(4)

    print("\nOverall Pooled Metrics (590 observations):")
    print(overall_df.to_string(index=False))

    print("\nMacro-Average Metrics (equal weight per product):")
    print(macro_df.to_string(index=False))

    print("\nProduct-Wise Winner (by lowest MAE):")
    winners = product_df.loc[product_df.groupby("stockcode")["MAE"].idxmin()].copy()
    winners["MAE"] = winners["MAE"].round(2)
    winners["RMSE"] = winners["RMSE"].round(2)
    winners["R2"] = winners["R2"].round(4)
    print(winners.to_string(index=False))

    output_dir.mkdir(parents=True, exist_ok=True)
    overall_df.to_csv(output_dir / "improved_model_comparison_overall.csv", index=False)
    macro_df.to_csv(output_dir / "improved_model_comparison_macro.csv", index=False)
    product_df.round(4).to_csv(output_dir / "improved_model_comparison_by_product.csv", index=False)

    print(f"\nComparison results saved to: {output_dir}")


if __name__ == "__main__":
    main()