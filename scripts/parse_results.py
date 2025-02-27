# %%
import pandas as pd
import os
from pathlib import Path
from typing import Dict, List


def parse_all_results(base_path: str) -> Dict[str, pd.DataFrame]:
    """Parse results for all explainer methods."""
    explainers = [
        "shapley",
        "lime",
        "kernelshap",
        "ig",
        "deeplift",
        "fo",
        "afo",
        "fit",
        "winit",
        "shapley_time",
        "ig_time",
    ]

    results = {}
    for explainer in explainers:
        file_path = f"{base_path}/vitalcare_{explainer}_init_vc_new_vc"
        try:
            if os.path.exists(file_path):
                df = pd.read_csv(file_path)
                # Just get the raw metrics
                metrics = df[
                    [
                        "elapsed_time",
                        "avg_masked_count",
                        "cum_pred_diff",
                        "cum_auc_drop",
                        "cum_auprc_drop",
                        "cum_f1_drop",
                        "cum_pred_preserve",
                        "cum_auc_preserve",
                        "cum_auprc_preserve",
                        "cum_f1_preserve",
                    ]
                ]
                results[explainer] = metrics
            else:
                print(f"Warning: No results file found for {explainer}")
        except Exception as e:
            print(f"Error reading {explainer} results: {str(e)}")

    return results


def analyze_explainer_results(df: pd.DataFrame) -> dict:
    """
    Analyze results for a single explainer.

    Args:
        df: DataFrame containing results

    Returns:
        Dictionary containing analyzed metrics
    """
    return {
        "timing": {"elapsed_time": df["elapsed_time"].mean()},
        "performance_metrics": {
            "avg_masked_count": df["avg_masked_count"].mean(),
        },
        "cumulative_metrics": {
            "pred_diff": df["cum_pred_diff"].mean(),
            "auc_drop": df["cum_auc_drop"].mean(),
            "auprc_drop": df["cum_auprc_drop"].mean(),
            "f1_drop": df["cum_f1_drop"].mean(),
        },
        "preservation_metrics": {
            "pred": df["cum_pred_preserve"].mean(),
            "auc": df["cum_auc_preserve"].mean(),
            "auprc": df["cum_auprc_preserve"].mean(),
            "f1": df["cum_f1_preserve"].mean(),
        },
    }


def compare_explainers(results: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Create a comparison DataFrame of all explainers.

    Args:
        results: Dictionary of explainer results

    Returns:
        DataFrame comparing all explainers
    """
    comparison = []

    for explainer, df in results.items():
        analysis = analyze_explainer_results(df)

        row = {
            "Method": explainer,
            "Wall-Clock Time (s)": analysis["timing"]["elapsed_time"],
            "Mask Count": analysis["performance_metrics"]["avg_masked_count"],
            "Cum AUC Drop": analysis["cumulative_metrics"]["auc_drop"],
            "Cum AUPRC Drop": analysis["cumulative_metrics"]["auprc_drop"],
            "Cum F1 Drop": analysis["cumulative_metrics"]["f1_drop"],
            "Cum Pred Diff": analysis["cumulative_metrics"]["pred_diff"],
            "Cum Pred Preserve": analysis["preservation_metrics"]["pred"],
            "Cum AUC Preserve": analysis["preservation_metrics"]["auc"],
            "Cum AUPRC Preserve": analysis["preservation_metrics"]["auprc"],
            "Cum F1 Preserve": analysis["preservation_metrics"]["f1"],
        }
        comparison.append(row)

    return pd.DataFrame(comparison)


if __name__ == "__main__":
    base_path = "../output/new_vc/LSTM_VC/VitalCare"

    try:
        # Parse all results
        all_results = parse_all_results(base_path)

        # Create comparison table
        comparison_df = compare_explainers(all_results)

        # Sort by Method name
        comparison_df = comparison_df.sort_values("Method")

        # Print in CSV format
        print(
            "Method,Wall-Clock Time (s),Mask Count,Cum AUC Drop,Cum AUPRC Drop,Cum F1 Drop,Cum Pred Diff,Cum Pred Preserve,Cum AUC Preserve,Cum AUPRC Preserve,Cum F1 Preserve"
        )

        for _, row in comparison_df.iterrows():
            values = [
                row["Method"],
                f"{row['Wall-Clock Time (s)']:.6f}",
                f"{row['Mask Count']:.6f}",
                f"{row['Cum AUC Drop']:.6f}",
                f"{row['Cum AUPRC Drop']:.6f}",
                f"{row['Cum F1 Drop']:.6f}",
                f"{row['Cum Pred Diff']:.6f}",
                f"{row['Cum Pred Preserve']:.6f}",
                f"{row['Cum AUC Preserve']:.6f}",
                f"{row['Cum AUPRC Preserve']:.6f}",
                f"{row['Cum F1 Preserve']:.6f}",
            ]
            print(",".join(values))

    except Exception as e:
        print(f"Error processing results: {str(e)}")
# %%
