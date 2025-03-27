# %%
import pandas as pd
import os
import glob
import re
from typing import Dict, List, Tuple
import csv
from pathlib import Path

def find_result_files(base_path: str, data_list: List[str], modeltype_list: List[str], 
                     explainer_list: List[str], seed_list: List[str]) -> List[Tuple[str, str, str, str, str]]:
    """
    Find result files based on the specific pattern provided.
    """
    result_files = []
    
    for modeltype in modeltype_list:
        for dataset in data_list:
            for explainer in explainer_list:
                for seed in seed_list:
                    file_path = f"{base_path}/{modeltype}_{dataset}_{explainer}_{seed}/{dataset}/{modeltype}_{dataset}_{explainer}_{seed}"
                    paths_to_check = [file_path, f"{file_path}.csv"]
                    
                    for path in paths_to_check:
                        if os.path.exists(path):
                            result_files.append((path, modeltype, dataset, explainer, seed))
                            print(f"Found result file: {path}")
                            break
    
    return result_files

def parse_results(file_info_list: List[Tuple[str, str, str, str, str]]) -> pd.DataFrame:
    """
    Parse the result files and combine them into a single DataFrame.
    """
    all_results = []
    explainer_map = {
        'LIME': 'lime',
        'SHAP': 'shap',
        'KERNELSHAP': 'kernelshap',
        'IG': 'ig',
        'DEEPLIFT': 'deeplift',
        'FO': 'fo',
        'AFO': 'afo',
        'FIT': 'fit',
        'WINIT': 'winit',
        'DELTASHAP': 'deltashap'
    }
    
    for file_path, modeltype, dataset, explainer, seed in file_info_list:
        try:
            df = pd.read_csv(file_path)
            if "dataset" not in df.columns:
                df["dataset"] = dataset
            if "modeltype" not in df.columns:
                df["modeltype"] = modeltype
            if "explainer" not in df.columns:
                df["explainer"] = explainer.upper()
            else:
                # Map to lowercase
                df["explainer"] = df["explainer"].map(lambda x: explainer_map.get(x, x.lower()))
            if "seed" not in df.columns:
                df["seed"] = seed
            all_results.append(df)
            
        except Exception as e:
            print(f"Error processing {file_path}: {str(e)}")
            import traceback
            traceback.print_exc()
    
    if not all_results:
        return pd.DataFrame()
    
    try:
        combined_results = pd.concat(all_results, ignore_index=True)
        return combined_results
    except Exception as e:
        print(f"Error combining results: {str(e)}")
        import traceback
        traceback.print_exc()
        return pd.DataFrame()

def generate_model_data_summaries(results_df, modeltype_list, data_list, explainer_list):
    """
    Generate summary tables for each model and dataset combination.
    """
    if any(col not in results_df.columns for col in ["dataset", "modeltype", "explainer"]):
        print("Warning: Required columns 'dataset', 'modeltype', and 'explainer' not found in results.")
        return
    
    # Define the explainer order and names
    explainer_config = {
        "lime": "LIME",
        "shap": "SHAP",
        "kernelshap": "KernelSHAP",
        "ig": "IG",
        "deeplift": "DeepLIFT",
        "fo": "FO",
        "afo": "AFO",
        "fit": "FIT",
        "winit": "WinIT",
        "deltashap": "DeltaSHAP"
    }
    
    # Define metrics
    metrics_config = [
        # "avg_masked_count",
        "AUPD",
        "AUAUCD",
        "AUAPRD",
        "AUF1D",
        "APPP",
        "AUAUCP",
        "AUAPRP",
        "AUF1P",
        "elapsed_time",
    ]
    
    # Process each model-dataset combination
    for modeltype in modeltype_list:
        for dataset in data_list:
            print(f"\nProcessing model: {modeltype}, dataset: {dataset}")
            filtered_df = results_df[(results_df["modeltype"] == modeltype) & (results_df["dataset"] == dataset)]
            
            if filtered_df.empty:
                print(f"No data found for model: {modeltype}, dataset: {dataset}")
                continue
            
            # Create summary data with all explainers
            summary_data = []
            
            # Create a row for each explainer in the ordered list
            for explainer in explainer_list:
                row = {
                    "Name": explainer_config[explainer]
                }
                
                # Get data for this explainer
                explainer_data = filtered_df[filtered_df["explainer"] == explainer]
                
                # If we have data for this explainer, calculate statistics
                if not explainer_data.empty:
                    for metric in metrics_config:
                        if metric in explainer_data.columns and metric not in ["elapsed_time", "avg_masked_count"]:
                            mean_val = explainer_data[metric].mean()
                            se_val = explainer_data[metric].std(ddof=1) / (len(explainer_data) ** 0.5) if len(explainer_data) > 0 else 0
                            row[metric] = f"{mean_val * 10000:.2f}±{se_val * 10000:.2f}"
                        elif metric in explainer_data.columns and metric in ["elapsed_time", "avg_masked_count"]:
                            mean_val = explainer_data[metric].mean()
                            se_val = explainer_data[metric].std(ddof=1) / (len(explainer_data) ** 0.5) if len(explainer_data) > 0 else 0
                            row[metric] = f"{mean_val:.2f}±{se_val:.2f}"
                        else:
                            row[metric] = "N/A"
                else:
                    for metric in metrics_config:
                        row[metric] = "N/A"
                
                summary_data.append(row)
            
            # Create DataFrame
            summary_df = pd.DataFrame(summary_data)
            
            # Ensure all columns exist
            for col in ["Name"] + metrics_config:
                if col not in summary_df.columns:
                    summary_df[col] = "N/A"
            
            # Select and order columns
            summary_df = summary_df[["Name"] + metrics_config]
            
            # Save summary
            filename = f"{modeltype}_{dataset}_summary.csv"
            summary_df.to_csv(filename, index=False)
            print(f"Saved summary to {filename}")

def main():
    # Define parameters
    data_list = ["mimic3o", "physionet19"]
    modeltype_list = ["LSTM", "SEFT"]
    # explainer_list = ["deltashap", "ig", "deeplift", "fo", "afo", "fit", "winit", "lime", "kernelshap", "shap"]
    explainer_list = ["lime", "shap", "kernelshap","ig", "deeplift", "fo", "afo", "fit", "winit", "deltashap"]
    seed_list = ["0", "1", "2", "3", "4"]
    base_path = "../output"
    
    try:
        print(f"Finding result files in {base_path}...")
        file_info_list = find_result_files(base_path, data_list, modeltype_list, explainer_list, seed_list)
        
        if not file_info_list:
            print("No result files found. Check the paths and file naming pattern.")
            return
        
        print(f"Found {len(file_info_list)} result files")
        
        results_df = parse_results(file_info_list)
        
        if results_df.empty:
            print("No results could be parsed from the files.")
            return
        
        # Generate summaries for each model-dataset combination
        generate_model_data_summaries(results_df, modeltype_list, data_list, explainer_list)
    
    except Exception as e:
        print(f"Error in main execution: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
# %%
