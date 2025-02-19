# %%
import pandas as pd
import glob
import os

def get_result(csv_path):
    """Read and process the CSV result file"""
    # Print absolute path
    abs_path = os.path.abspath(csv_path)
    print(f"Trying to read CSV file: {abs_path}")
    
    if not os.path.exists(csv_path):
        raise ValueError(f"CSV file not found: {csv_path}")
    
    df = pd.read_csv(csv_path)
    
    # Group by level_0 and calculate means
    result_df = df.groupby('level_0').agg({
        'dataset': 'first',
        'explainer': 'first',
        'date': 'first',
        'elapsed_time': 'first',
        'cv': 'mean',
        'auc_drop': 'mean',
        'auprc_drop': 'mean',
        'f1_drop': 'mean',
        'avg_pred_diff': 'mean',
        'avg_masked_count': 'mean',
        'cum_pred_diff': 'mean',
        'cum_auc_drop': 'mean',
        'cum_auprc_drop': 'mean',
        'cum_f1_drop': 'mean',
        'cum_pred_preserve': 'mean',
        'cum_auc_preserve': 'mean',
        'cum_auprc_preserve': 'mean',
        'cum_f1_preserve': 'mean'
    }).reset_index()
    
    return result_df

def get_metrics_table(basedir, dataset, modeltype, explainer_list):
    """Creates a table with explainers as rows and metrics as columns"""
    results = []
    
    for explainer in explainer_list:
        # Construct CSV path with .csv extension
        csv_path = f"{basedir}/{modeltype}/{dataset}/{dataset.lower()}_{explainer}_init_vc_medium"
        result_df = get_result(csv_path)
        
        # Extract metrics
        metrics = {
            "explainer": explainer,
            "dataset": result_df["dataset"].iloc[0],
            "date": result_df["date"].iloc[0],
            "elapsed_time": result_df["elapsed_time"].iloc[0]
        }
        
        for _, row in result_df.iterrows():
            eval_type = row["level_0"].split("_mean")[0]  # Remove '_mean' suffix
            # Basic metrics
            metrics[f"{eval_type}_auc_drop"] = row["auc_drop"]
            metrics[f"{eval_type}_auprc_drop"] = row["auprc_drop"]
            metrics[f"{eval_type}_f1_drop"] = row["f1_drop"]
            metrics[f"{eval_type}_pred_diff"] = row["avg_pred_diff"]
            metrics[f"{eval_type}_masked_count"] = row["avg_masked_count"]
            
            # Cumulative metrics
            metrics[f"{eval_type}_cum_pred_diff"] = row["cum_pred_diff"]
            metrics[f"{eval_type}_cum_auc_drop"] = row["cum_auc_drop"]
            metrics[f"{eval_type}_cum_auprc_drop"] = row["cum_auprc_drop"]
            metrics[f"{eval_type}_cum_f1_drop"] = row["cum_f1_drop"]
            metrics[f"{eval_type}_cum_pred_preserve"] = row["cum_pred_preserve"]
            metrics[f"{eval_type}_cum_auc_preserve"] = row["cum_auc_preserve"]
            metrics[f"{eval_type}_cum_auprc_preserve"] = row["cum_auprc_preserve"]
            metrics[f"{eval_type}_cum_f1_preserve"] = row["cum_f1_preserve"]
            
        results.append(metrics)
    
    return pd.DataFrame(results)

if __name__ == "__main__":
    basedir = "../output"
    dataset = "VitalCare"
    modeltype = "LSTM_VC"
    explainer_list = [
        "fo", "afo", "deeplift", "gradientshap", "ig",
        "fitcf", "winitcf", "shapley", "shapley_time"
    ]

    # Create results table
    table = get_metrics_table(basedir, dataset, modeltype, explainer_list)
    
    # Save results
    table.to_csv(f"result_vitalcare_medium.csv")
    
    # Display results
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", None)
    pd.set_option("display.float_format", lambda x: "%.5f" % x)
    
    print("\nResults for VitalCare:")
    print("-" * 80)
    print(table)
    print("\n") 
# %%
