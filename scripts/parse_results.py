# # %%
import pandas as pd
import os
import glob
import pdb
import re
from typing import Dict, List, Tuple
import csv
from pathlib import Path

def find_result_files(base_path: str, data_list: List[str], modeltype_list: List[str], 
                     explainer_list: List[str], seed_list: List[str],
                     sample_num: str, td: str,
                     top_points: str, top_ratio: str) -> List[Tuple[str, str, str, str, str]]:
    """
    Find result files based on the specific pattern provided.
    """
    result_files = []
    
    for modeltype in modeltype_list:
        for dataset in data_list:
            for explainer in explainer_list:
                for seed in seed_list:
                    file_path = f"{base_path}/{modeltype}_{dataset}_{explainer}_{seed}_samples_{sample_num}_td_{td}_top_points_{top_points}_top_ratio_{top_ratio}_use_top_points_True/{dataset}/results.csv"
                    # paths_to_check = [file_path, f"{file_path}.csv"]
                    paths_to_check = [file_path]
                    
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
        'GRADSHAP': 'gradshap',
        'TIMING': 'timing',
        'DYNAMASK': 'dynamask',
        'EXTRMASK': 'extrmask',
        'CONTRALSP': 'contralsp',
        'TIMEX': 'timex',
        'TIMEXPP': 'timexpp',
        'SWING': 'swing',
        'IG': 'ig',
        'DEEPLIFT': 'deeplift',
        'FO': 'fo',
        'AFO': 'afo',
        'FIT': 'fit',
        'WINIT': 'winit',
    }
    
    for file_path, modeltype, dataset, explainer, seed in file_info_list:
        try:
            df = pd.read_csv(file_path)
            if "dataset" not in df.columns:
                df["dataset"] = dataset
            if "modeltype" not in df.columns:
                df["modeltype"] = modeltype
            if "explainer" not in df.columns:
                df["explainer"] = explainer.lower()
            #else:
            #    Map to lowercase
            #    df["explainer"] = df["explainer"].map(lambda x: explainer_map.get(x, x.lower()))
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
    
    explainer_config = {
        "lime": "LIME",
        "ig": "IG",
        "deeplift": "DeepLIFT",
        "fo": "FO",
        "afo": "AFO",
        "fit": "FIT",
        "winit": "WinIT",
        "timex": "TimeX",
        "timexpp": "TimeXPP",
        "timing": "TIMING",
        "swing": "SWING",
        "gradshap": "GradSHAP",
        "dynamask": "Dynamsk",
        "extrmask": "Extrmask",
        "contralsp": "ContraLSP",
    }
    
    # Define metrics
    metrics_config = [
        "Prediction Difference",
        "Area Under Prediction Difference",
        "Macro Prediction Difference",
        "Area Under Macro Prediction Difference",
        "Prediction Preservation",
        "Area Under Prediction Preservation",
        "Macro Prediction Preservation",
        "Area Under Macro Prediction Preservation",
        "Correlation Coefficient in All Importances",
        "Correlation Coefficient in Top Importances",
        "Correlation Coefficient in Bottom Importances",
        "Avg. Mask Count",
        "Elapsed Real Time",
        "Peak Memory"]

    """
        "avg_masked_count",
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
    """
    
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
                    "Name": explainer_config[explainer.lower()]
                }
                
                # Get data for this explainer
                explainer_data = filtered_df[filtered_df["explainer"] == explainer.lower()]
                
                # If we have data for this explainer, calculate statistics
                if not explainer_data.empty:
                    for metric in metrics_config:
                        if metric in explainer_data.columns and metric not in ["Elapsed Real Time", "Avg. Mask Count", "Peak Memory"]:
                            mean_val = explainer_data[metric].mean()
                            se_val = explainer_data[metric].std(ddof=1) / (len(explainer_data) ** 0.5) if len(explainer_data) > 0 else 0
                            row[metric] = f"{mean_val*1000:.2f}±{se_val*1000:.2f}"
                        elif metric in explainer_data.columns and metric in ["Elapsed Real Time", "Avg. Mask Count", "Peak Memory"]:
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
            filename = f"{modeltype}_{dataset}_summary_timex.csv"
            summary_df.to_csv(filename, index=False)
            print(f"Saved summary to {filename}")

def main():
    # Define parameters
    #data_list = ["mimic3o", "physionet19"]
    data_list = ["mimic3o"]
    #modeltype_list = ["CNN", "Transformer"]
    modeltype_list = ["LSTM"]
    #explainer_list = ["deltashap", "ig", "deeplift", "fo", "afo", "fit", "winit", "lime", "kernelshap", "shap"]
    #explainer_list = ["lime", "shap", "kernelshap","ig", "deeplift", "fo", "afo", "fit", "winit", "deltashap"]
    #explainer_list = ['LIME', 'GradSHAP', 'IG', 'DeepLIFT', 'FO', 'AFO', 'FIT', 'WinIT', 'Dynamask', 'Extrmask', 'ContraLSP', 'TimeX', 'TimeXPP', 'TIMING', 'SWING']
    #explainer_list = ['IG', 'DeepLIFT', 'ContraLSP', 'TimeXPP', 'TIMING', 'SWING', 'AFO', 'WinIT']
    #explainer_list = ['IG', 'DeepLIFT', 'AFO', 'WinIT', 'TIMING', 'SWING']
    explainer_list = ['TimeX']
    seed_list = ["0", "1", "2", "3", "4"]
    base_path = "../output"
    
    try:
        print(f"Finding result files in {base_path}...")
        file_info_list = find_result_files(base_path, data_list, modeltype_list, explainer_list, seed_list, '5', '1', '50', '0.01')
        
        if not file_info_list:
            print("No result files found. Check the paths and file naming pattern.")
            return
        
        print(f"Found {len(file_info_list)} result files")
        
        results_df = parse_results(file_info_list)
        
        if results_df.empty:
            print("No results could be parsed from the files.")
            return
        
        generate_model_data_summaries(results_df, modeltype_list, data_list, explainer_list)
    
    except Exception as e:
        print(f"Error in main execution: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()


# # %%
# def find_ablation_result_files(base_path: str, data: str, modeltype: str, explainer: str, 
#                               seed_list: List[str], n_samples_list: List[str], 
#                               normalize_list: List[str], baseline_list: List[str]) -> List[Tuple[str, str, str, str, str, str, str]]:
#     """
#     Find ablation study result files based on the specific pattern.
#     """
#     result_files = []
    
#     for seed in seed_list:
#         for n_samples in n_samples_list:
#             for normalize in normalize_list:
#                 for baseline in baseline_list:
#                     file_path = f"{base_path}/{modeltype}_{data}_{explainer}_{seed}_{n_samples}_{normalize}_{baseline}/{data}/{modeltype}_{data}_{explainer}_{seed}_{n_samples}_{normalize}_{baseline}"
#                     paths_to_check = [file_path, f"{file_path}.csv"]
                    
#                     for path in paths_to_check:
#                         if os.path.exists(path):
#                             result_files.append((path, modeltype, data, explainer, seed, n_samples, normalize, baseline))
#                             print(f"Found ablation result file: {path}")
#                             break
    
#     return result_files

# def parse_ablation_results(file_info_list: List[Tuple[str, str, str, str, str, str, str, str]]) -> pd.DataFrame:
#     """
#     Parse the ablation study result files and combine them into a single DataFrame.
#     """
#     all_results = []
    
#     for file_path, modeltype, dataset, explainer, seed, n_samples, normalize, baseline in file_info_list:
#         try:
#             df = pd.read_csv(file_path)
#             if "dataset" not in df.columns:
#                 df["dataset"] = dataset
#             if "modeltype" not in df.columns:
#                 df["modeltype"] = modeltype
#             if "explainer" not in df.columns:
#                 df["explainer"] = explainer.upper()
#             if "seed" not in df.columns:
#                 df["seed"] = seed
#             df["n_samples"] = n_samples
#             df["normalize"] = normalize
#             df["baseline"] = baseline
#             all_results.append(df)
            
#         except Exception as e:
#             print(f"Error processing {file_path}: {str(e)}")
#             import traceback
#             traceback.print_exc()
    
#     if not all_results:
#         return pd.DataFrame()
    
#     try:
#         combined_results = pd.concat(all_results, ignore_index=True)
#         return combined_results
#     except Exception as e:
#         print(f"Error combining results: {str(e)}")
#         import traceback
#         traceback.print_exc()
#         return pd.DataFrame()

# def generate_ablation_summaries(results_df):
#     """
#     Generate summary tables for ablation study results.
#     """
#     if results_df.empty:
#         print("No ablation study results to summarize.")
#         return
    
#     # Define metrics
#     metrics_config = [
#         "AUPD",
#         "AUAUCD",
#         "AUAPRD",
#         "AUF1D",
#         "APPP",
#         "AUAUCP",
#         "AUAPRP",
#         "AUF1P",
#         "elapsed_time",
#     ]
    
#     # 1. Samples ablation
#     samples_df = results_df[
#         (results_df["normalize"] == "True") & 
#         (results_df["baseline"] == "carryforward")
#     ]
    
#     if not samples_df.empty:
#         samples_summary = []
#         for n_samples in samples_df["n_samples"].unique():
#             row = {"Parameter": f"Samples: {n_samples}"}
#             sample_data = samples_df[samples_df["n_samples"] == n_samples]
            
#             for metric in metrics_config:
#                 if metric in sample_data.columns and metric not in ["elapsed_time"]:
#                     mean_val = sample_data[metric].mean()
#                     se_val = sample_data[metric].std(ddof=1) / (len(sample_data) ** 0.5) if len(sample_data) > 0 else 0
#                     row[metric] = f"{mean_val * 10000:.2f}±{se_val * 10000:.2f}"
#                 elif metric in sample_data.columns and metric in ["elapsed_time"]:
#                     mean_val = sample_data[metric].mean()
#                     se_val = sample_data[metric].std(ddof=1) / (len(sample_data) ** 0.5) if len(sample_data) > 0 else 0
#                     row[metric] = f"{mean_val:.2f}±{se_val:.2f}"
#                 else:
#                     row[metric] = "N/A"
            
#             samples_summary.append(row)
        
#         samples_summary_df = pd.DataFrame(samples_summary)
#         samples_summary_df.to_csv("ablation_samples_summary.csv", index=False)
#         print("Saved samples ablation summary to ablation_samples_summary.csv")
    
#     # 2. Normalize ablation
#     normalize_df = results_df[
#         (results_df["n_samples"] == "25") & 
#         (results_df["baseline"] == "carryforward")
#     ]
    
#     if not normalize_df.empty:
#         normalize_summary = []
#         for normalize in normalize_df["normalize"].unique():
#             row = {"Parameter": f"Normalize: {normalize}"}
#             norm_data = normalize_df[normalize_df["normalize"] == normalize]
            
#             for metric in metrics_config:
#                 if metric in norm_data.columns and metric not in ["elapsed_time"]:
#                     mean_val = norm_data[metric].mean()
#                     se_val = norm_data[metric].std(ddof=1) / (len(norm_data) ** 0.5) if len(norm_data) > 0 else 0
#                     row[metric] = f"{mean_val * 10000:.2f}±{se_val * 10000:.2f}"
#                 elif metric in norm_data.columns and metric in ["elapsed_time"]:
#                     mean_val = norm_data[metric].mean()
#                     se_val = norm_data[metric].std(ddof=1) / (len(norm_data) ** 0.5) if len(norm_data) > 0 else 0
#                     row[metric] = f"{mean_val:.2f}±{se_val:.2f}"
#                 else:
#                     row[metric] = "N/A"
            
#             normalize_summary.append(row)
        
#         normalize_summary_df = pd.DataFrame(normalize_summary)
#         normalize_summary_df.to_csv("ablation_normalize_summary.csv", index=False)
#         print("Saved normalize ablation summary to ablation_normalize_summary.csv")
    
#     # 3. Baseline ablation
#     baseline_df = results_df[
#         (results_df["n_samples"] == "25") & 
#         (results_df["normalize"] == "True")
#     ]
    
#     if not baseline_df.empty:
#         baseline_summary = []
#         for baseline in baseline_df["baseline"].unique():
#             row = {"Parameter": f"Baseline: {baseline}"}
#             base_data = baseline_df[baseline_df["baseline"] == baseline]
            
#             for metric in metrics_config:
#                 if metric in base_data.columns and metric not in ["elapsed_time"]:
#                     mean_val = base_data[metric].mean()
#                     se_val = base_data[metric].std(ddof=1) / (len(base_data) ** 0.5) if len(base_data) > 0 else 0
#                     row[metric] = f"{mean_val * 10000:.2f}±{se_val * 10000:.2f}"
#                 elif metric in base_data.columns and metric in ["elapsed_time"]:
#                     mean_val = base_data[metric].mean()
#                     se_val = base_data[metric].std(ddof=1) / (len(base_data) ** 0.5) if len(base_data) > 0 else 0
#                     row[metric] = f"{mean_val:.2f}±{se_val:.2f}"
#                 else:
#                     row[metric] = "N/A"
            
#             baseline_summary.append(row)
        
#         baseline_summary_df = pd.DataFrame(baseline_summary)
#         baseline_summary_df.to_csv("ablation_baseline_summary.csv", index=False)
#         print("Saved baseline ablation summary to ablation_baseline_summary.csv")

# def main():
#     # Define parameters for main experiments
#     data_list = ["mimic3o", "physionet19"]
#     modeltype_list = ["LSTM", "SEFT"]
#     explainer_list = ["lime", "shap", "kernelshap","ig", "deeplift", "fo", "afo", "fit", "winit", "deltashap"]
#     seed_list = ["0", "1", "2", "3", "4"]
#     base_path = "../output"
    
#     try:
#         print(f"Finding result files in {base_path}...")
#         file_info_list = find_result_files(base_path, data_list, modeltype_list, explainer_list, seed_list)
        
#         if not file_info_list:
#             print("No result files found. Check the paths and file naming pattern.")
#         else:
#             print(f"Found {len(file_info_list)} result files")
            
#             results_df = parse_results(file_info_list)
            
#             if results_df.empty:
#                 print("No results could be parsed from the files.")
#             else:
#                 # Generate summaries for each model-dataset combination
#                 generate_model_data_summaries(results_df, modeltype_list, data_list, explainer_list)
        
#         # Process ablation study results
#         print("\nProcessing ablation study results...")
#         ablation_data = "mimic3o"
#         ablation_modeltype = "LSTM"
#         ablation_explainer = "deltashap"
#         ablation_seed_list = ["0", "1", "2", "3", "4"]
#         ablation_n_samples_list = ["1", "10", "25", "100"]
#         ablation_normalize_list = ["True", "False"]
#         ablation_baseline_list = ["carryforward", "zero"]
        
#         ablation_file_info = find_ablation_result_files(
#             base_path, ablation_data, ablation_modeltype, ablation_explainer,
#             ablation_seed_list, ablation_n_samples_list, ablation_normalize_list, ablation_baseline_list
#         )
        
#         if not ablation_file_info:
#             print("No ablation study result files found.")
#         else:
#             print(f"Found {len(ablation_file_info)} ablation study result files")
            
#             ablation_results_df = parse_ablation_results(ablation_file_info)
            
#             if ablation_results_df.empty:
#                 print("No ablation study results could be parsed from the files.")
#             else:
#                 # Generate summaries for ablation study
#                 generate_ablation_summaries(ablation_results_df)
    
#     except Exception as e:
#         print(f"Error in main execution: {str(e)}")
#         import traceback
#         traceback.print_exc()

# if __name__ == "__main__":
#     main()

# %%
import pandas as pd
import os
import glob
import re
from typing import Dict, List, Tuple
import csv
from pathlib import Path

def find_ablation_result_files(base_path: str, modeltype: str, data: str, explainer: str,
                              seed_list: List[str], n_samples_list: List[str], 
                              normalize_list: List[str], baseline_list: List[str]) -> List[Tuple[str, Dict]]:
    """
    Find result files from DeltaSHAP ablation study with parameters varied.
    """
    result_files = []
    
    # Check for standard settings first
    standard_n_samples = "25"
    standard_normalize = "True"
    standard_baseline = "carryforward"
    
    # Process each seed
    for seed in seed_list:
        # Standard configuration
        file_pattern = f"{modeltype}_{data}_{explainer}_{seed}_{standard_n_samples}_{standard_normalize}_{standard_baseline}"
        file_path = f"{base_path}/{file_pattern}/{file_pattern}"
        
        print(f"{file_path=}")
        
        if os.path.exists(file_path) or os.path.exists(f"{file_path}.csv"):
            path_to_use = file_path if os.path.exists(file_path) else f"{file_path}.csv"
            params = {
                "modeltype": modeltype,
                "dataset": data,
                "explainer": explainer,
                "seed": seed,
                "n_samples": standard_n_samples,
                "normalize": standard_normalize,
                "baseline": standard_baseline,
                "ablation_type": "standard"
            }
            result_files.append((path_to_use, params))
            print(f"Found standard file: {path_to_use}")
    
    # Process n_samples ablation
    for n_samples in n_samples_list:
        if n_samples == standard_n_samples:
            continue  # Skip the standard setting as it's already processed
            
        for seed in seed_list:
            file_pattern = f"{modeltype}_{data}_{explainer}_{seed}_{n_samples}_{standard_normalize}_{standard_baseline}"
            file_path = f"{base_path}/{file_pattern}/{file_pattern}"
            
            if os.path.exists(file_path) or os.path.exists(f"{file_path}.csv"):
                path_to_use = file_path if os.path.exists(file_path) else f"{file_path}.csv"
                params = {
                    "modeltype": modeltype,
                    "dataset": data,
                    "explainer": explainer,
                    "seed": seed,
                    "n_samples": n_samples,
                    "normalize": standard_normalize,
                    "baseline": standard_baseline,
                    "ablation_type": "n_samples"
                }
                result_files.append((path_to_use, params))
                print(f"Found n_samples ablation file: {path_to_use}")
    
    # Process baseline ablation
    for baseline in baseline_list:
        if baseline == standard_baseline:
            continue  # Skip the standard setting
            
        for seed in seed_list:
            file_pattern = f"{modeltype}_{data}_{explainer}_{seed}_{standard_n_samples}_{standard_normalize}_{baseline}"
            file_path = f"{base_path}/{file_pattern}/{file_pattern}"
            
            if os.path.exists(file_path) or os.path.exists(f"{file_path}.csv"):
                path_to_use = file_path if os.path.exists(file_path) else f"{file_path}.csv"
                params = {
                    "modeltype": modeltype,
                    "dataset": data,
                    "explainer": explainer,
                    "seed": seed,
                    "n_samples": standard_n_samples,
                    "normalize": standard_normalize,
                    "baseline": baseline,
                    "ablation_type": "baseline"
                }
                result_files.append((path_to_use, params))
                print(f"Found baseline ablation file: {path_to_use}")
    
    # Process normalize ablation
    for normalize in normalize_list:
        if normalize == standard_normalize:
            continue  # Skip the standard setting
            
        for seed in seed_list:
            file_pattern = f"{modeltype}_{data}_{explainer}_{seed}_{standard_n_samples}_{normalize}_{standard_baseline}"
            file_path = f"{base_path}/{file_pattern}/{file_pattern}"
            
            if os.path.exists(file_path) or os.path.exists(f"{file_path}.csv"):
                path_to_use = file_path if os.path.exists(file_path) else f"{file_path}.csv"
                params = {
                    "modeltype": modeltype,
                    "dataset": data,
                    "explainer": explainer,
                    "seed": seed,
                    "n_samples": standard_n_samples,
                    "normalize": normalize,
                    "baseline": standard_baseline,
                    "ablation_type": "normalize"
                }
                result_files.append((path_to_use, params))
                print(f"Found normalize ablation file: {path_to_use}")
    
    # print(f"Found {len(result_files)} result files")
    return result_files

def parse_ablation_results(file_info_list: List[Tuple[str, Dict]]) -> pd.DataFrame:
    """
    Parse the ablation study result files and combine them into a single DataFrame.
    """
    all_results = []
    
    for file_path, params in file_info_list:
        try:
            df = pd.read_csv(file_path)
            
            # Add parameters as columns
            for key, value in params.items():
                df[key] = value
            
            all_results.append(df)
            
        except Exception as e:
            print(f"Error processing {file_path}: {str(e)}")
            import traceback
            traceback.print_exc()
    
    # print(f"{all_results=}")
    if not all_results:
        print("No results could be parsed from any files.")
        return pd.DataFrame()
    
    try:
        combined_results = pd.concat(all_results, ignore_index=True)
        print(f"Combined results shape: {combined_results.shape}")
        print(f"Combined results columns: {combined_results.columns.tolist()}")
        return combined_results
    except Exception as e:
        print(f"Error combining results: {str(e)}")
        import traceback
        traceback.print_exc()
        return pd.DataFrame()

def generate_ablation_summaries(results_df: pd.DataFrame, metrics_list: List[str]):
    """
    Generate summary tables for each ablation type.
    """
    # Check if we have the necessary columns
    required_cols = ["ablation_type", "n_samples", "normalize", "baseline", "seed"]
    if any(col not in results_df.columns for col in required_cols):
        print(f"Warning: Required columns {required_cols} not found in results.")
        missing = [col for col in required_cols if col not in results_df.columns]
        print(f"Missing columns: {missing}")
        return
    
    # Group by ablation type
    for ablation_type in results_df["ablation_type"].unique():
        ablation_df = results_df[results_df["ablation_type"] == ablation_type]
        
        if ablation_df.empty:
            print(f"No data found for ablation type: {ablation_type}")
            continue
        
        print(f"\nProcessing ablation type: {ablation_type}")
        
        # Create summary based on ablation type
        if ablation_type == "n_samples":
            param_values = ablation_df["n_samples"].unique()
            param_name = "n_samples"
        elif ablation_type == "baseline":
            param_values = ablation_df["baseline"].unique()
            param_name = "baseline"
        elif ablation_type == "normalize":
            param_values = ablation_df["normalize"].unique()
            param_name = "normalize"
        elif ablation_type == "standard":
            # Just use a placeholder for the standard configuration
            param_values = ["standard"]
            param_name = "config"
        else:
            print(f"Unknown ablation type: {ablation_type}")
            continue
        
        # Create summary data
        summary_data = []
        
        for param_value in param_values:
            if ablation_type == "standard":
                filtered_df = ablation_df  # All standard data
            else:
                filtered_df = ablation_df[ablation_df[param_name] == param_value]
            
            row = {
                "Configuration": f"{param_name}={param_value}"
            }
            
            # Calculate statistics for each metric
            for metric in metrics_list:
                if metric in filtered_df.columns:
                    mean_val = filtered_df[metric].mean()
                    se_val = filtered_df[metric].std(ddof=1) / (len(filtered_df) ** 0.5) if len(filtered_df) > 0 else 0
                    
                    # Format based on metric type
                    if metric in ["elapsed_time", "avg_masked_count"]:
                        row[metric] = f"{mean_val:.2f}±{se_val:.2f}"
                    else:
                        row[metric] = f"{mean_val * 10000:.2f}±{se_val * 10000:.2f}"
                else:
                    row[metric] = "N/A"
            
            summary_data.append(row)
        
        # Create DataFrame
        summary_df = pd.DataFrame(summary_data)
        
        # Ensure all columns exist
        for col in ["Configuration"] + metrics_list:
            if col not in summary_df.columns:
                summary_df[col] = "N/A"
        
        # Select and order columns
        summary_df = summary_df[["Configuration"] + metrics_list]
        
        # Save summary
        modeltype = ablation_df["modeltype"].iloc[0]
        dataset = ablation_df["dataset"].iloc[0]
        explainer = ablation_df["explainer"].iloc[0]
        
        filename = f"{modeltype}_{dataset}_{explainer}_{ablation_type}_ablation_summary.csv"
        summary_df.to_csv(filename, index=False)
        print(f"Saved summary to {filename}")

def plot_ablation_results(results_df: pd.DataFrame, metrics_list: List[str], output_dir: str = "plots"):
    """
    Generate plots for ablation studies.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    import numpy as np
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Process each ablation type
    for ablation_type in results_df["ablation_type"].unique():
        if ablation_type == "standard":
            continue  # Skip standard configuration for plotting
            
        ablation_df = results_df[results_df["ablation_type"] == ablation_type]
        
        if ablation_df.empty:
            continue
        
        # Set parameter name based on ablation type
        if ablation_type == "n_samples":
            param_name = "n_samples"
            # Convert to numeric for proper ordering in plots
            ablation_df[param_name] = pd.to_numeric(ablation_df[param_name])
        elif ablation_type == "baseline":
            param_name = "baseline"
        elif ablation_type == "normalize":
            param_name = "normalize"
        else:
            continue
        
        modeltype = ablation_df["modeltype"].iloc[0]
        dataset = ablation_df["dataset"].iloc[0]
        explainer = ablation_df["explainer"].iloc[0]
        
        # Plot each metric
        for metric in metrics_list:
            if metric not in ablation_df.columns:
                continue
                
            plt.figure(figsize=(10, 6))
            
            # Create boxplot
            sns.boxplot(x=param_name, y=metric, data=ablation_df)
            
            # Add individual points
            sns.stripplot(x=param_name, y=metric, data=ablation_df, 
                         color='black', size=5, alpha=0.5)
            
            # Add mean value as text
            for i, param_val in enumerate(sorted(ablation_df[param_name].unique())):
                mean_val = ablation_df[ablation_df[param_name] == param_val][metric].mean()
                plt.text(i, ablation_df[metric].max() * 1.05, 
                        f"{mean_val:.4f}", ha='center')
            
            plt.title(f"{metric} vs {param_name} for {explainer}\n({modeltype}, {dataset})")
            plt.tight_layout()
            
            # Save plot
            filename = f"{output_dir}/{modeltype}_{dataset}_{explainer}_{ablation_type}_{metric}.png"
            plt.savefig(filename, dpi=300)
            plt.close()
            print(f"Saved plot to {filename}")

# def main():
#     # Define parameters
#     data_list = ["mimic3o", "physionet19"]
#     # modeltype_list = ["LSTM", "SEFT"]
#     modeltype_list = ["LSTM"]
#     # explainer_list = ["deltashap", "ig", "deeplift", "fo", "afo", "fit", "winit", "lime", "kernelshap", "gradientshap"]
#     explainer_list = ["deltashap", "ig", "deeplift", "gradientshap", "timing"]
#     # explainer_list = ["deltashap", "ig", "deeplift", "fo", "afo", "fit", "winit", "lime", "gradientshap", "timing"]
#     # explainer_list = ["lime", "shap", "kernelshap","ig", "deeplift", "fo", "afo", "fit", "winit", "deltashap"]
#     seed_list = ["0", "1", "2", "3", "4"]
#     base_path = "../output/neurips"
    
#     try:
#         print(f"Finding result files in {base_path}...")
#         file_info_list = find_result_files(base_path, data_list, modeltype_list, explainer_list, seed_list)
        
#         if not file_info_list:
#             print("No result files found. Check the paths and file naming pattern.")
#             return
        
#         print(f"Found {len(file_info_list)} result files")
        
#         results_df = parse_results(file_info_list)
        
#         if results_df.empty:
#             print("No results could be parsed from the files.")
#             return
        
#         # Generate summaries for each model-dataset combination
#         generate_model_data_summaries(results_df, modeltype_list, data_list, explainer_list)
    
#     except Exception as e:
#         print(f"Error in main execution: {str(e)}")
#         import traceback
#         traceback.print_exc()

# if __name__ == "__main__":
#     main()



"""
def main():
    # Define parameters
    data_list = ["mimic3o"]  # You can extend this list as needed
    modeltype_list = ["LSTM"]  # You can extend this list as needed
    explainer_list = ["deltashap"]
    seed_list = ["0", "1", "2", "3", "4"]
    
    # DeltaSHAP specific parameters from the script
    n_samples_list = ["1", "10", "25", "100"]
    normalize_list = ["True", "False"]
    baseline_list = ["carryforward", "zero"]
    
    base_path = "../output"  # Base path for output files
    
    # Define metrics to analyze
    metrics_list = [
        "AUPD", "AUAUCD", "AUAPRD", "AUF1D",
        "APPP", "AUAUCP", "AUAPRP", "AUF1P",
        "elapsed_time"
    ]
    
    try:
        all_results = []
        
        # Process each model and dataset combination
        for modeltype in modeltype_list:
            for data in data_list:
                print(f"\nProcessing modeltype: {modeltype}, dataset: {data}")
                
                # Find result files for ablation study
                file_info_list = find_ablation_result_files(
                    base_path, 
                    modeltype, 
                    data, 
                    "deltashap",  # We're focusing on deltashap for ablation
                    seed_list,
                    n_samples_list,
                    normalize_list,
                    baseline_list
                )
                
                if not file_info_list:
                    print(f"No result files found for {modeltype} on {data}")
                    continue
                
                # Parse results
                results_df = parse_ablation_results(file_info_list)
                
                if results_df.empty:
                    print(f"No results could be parsed for {modeltype} on {data}")
                    continue
                
                # Generate summaries
                generate_ablation_summaries(results_df, metrics_list)
                
                # Generate plots
                plot_ablation_results(results_df, metrics_list)
                
                # Add to overall results
                all_results.append(results_df)
        
        # Combine all results if we have multiple models/datasets
        if len(all_results) > 1:
            combined_df = pd.concat(all_results, ignore_index=True)
            combined_df.to_csv("all_ablation_results.csv", index=False)
            print("Saved combined results to all_ablation_results.csv")
    
    except Exception as e:
        print(f"Error in main execution: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
"""

# %%
import csv
modeltype="LSTM"
data_list = ["stateo", "switch_featureo"]
explainer_list = ["SWING", "SWINGOLD", "IG", "DeepLIFT", "AFO", "WinIT", "TIMING"]
seed_list = ["0", "1", "2", "3", "4"]
num_samples_per_instance = 5
time_difference = 1
top_points = 50
top_ratio = 0.01
use_top_points = True

not_exist_list = []

for data in data_list:
    for explainer in explainer_list:
        for seed in seed_list:
            filename = f"../output/{modeltype}_{data}_{explainer}_{seed}_samples_{num_samples_per_instance}_td_{time_difference}_top_points_{top_points}_top_ratio_{top_ratio}_use_top_points_{use_top_points}/{data}/results.csv"
            print(f"{filename=} {os.path.exists(filename)=}")
            if not os.path.exists(filename):
                not_exist_list.append(filename)
                continue
            with open(filename, "r") as f:
                reader = csv.reader(f)
                for row in reader:
                    print(row)

# %%
print(not_exist_list)

modeltype="LSTM"
data_list = ["activityo"]
explainer_list = ["SWING", "SWINGOLD", "IG", "DeepLIFT", "AFO", "WinIT", "TIMING"]
seed_list = ["0", "1", "2", "3", "4"]
num_samples_per_instance = 200
time_difference = 1
top_points = 50
top_ratio = 0.01
use_top_points = True

not_exist_list = []

for data in data_list:
    for explainer in explainer_list:
        for seed in seed_list:
            filename = f"../output/{modeltype}_{data}_{explainer}_{seed}_samples_{num_samples_per_instance}_td_{time_difference}_top_points_{top_points}_top_ratio_{top_ratio}_use_top_points_{use_top_points}/{data}/results.csv"
            print(f"{filename=} {os.path.exists(filename)=}")
            if not os.path.exists(filename):
                not_exist_list.append(filename)
                continue
            with open(filename, "r") as f:
                reader = csv.reader(f)
                for row in reader:
                    print(row)

# %%
import pandas as pd

def aggregate_results_over_seeds():
    """Simple aggregation over seeds with mean and standard error."""
    
    # Configuration (same as your existing code)
    modeltype = "LSTM"
    data_list = ["stateo", "switch_featureo", "delayed_spikeo", "spikeo"]
    explainer_list = ["SWING", "SWINGOLD", "IG", "DeepLIFT", "AFO", "WinIT", "TIMING"]
    seed_list = ["0", "1", "2", "3", "4"]
    num_samples_per_instance = 5
    time_difference = 1
    top_points = 50
    top_ratio = 0.01
    use_top_points = True
    
    all_data = []
    
    # Collect all results
    for data in data_list:
        for explainer in explainer_list:
            for seed in seed_list:
                filename = f"../output/{modeltype}_{data}_{explainer}_{seed}_samples_{num_samples_per_instance}_td_{time_difference}_top_points_{top_points}_top_ratio_{top_ratio}_use_top_points_{use_top_points}/{data}/results.csv"
                
                if os.path.exists(filename):
                    df = pd.read_csv(filename)
                    df['data'] = data
                    df['explainer'] = explainer
                    df['seed'] = seed
                    all_data.append(df)
    
    if not all_data:
        print("No data found")
        return
    
    # Combine all results
    combined_df = pd.concat(all_data, ignore_index=True)
    
    # Define all metrics to aggregate
    metrics = [
        'Prediction Difference', 
        'Area Under Prediction Difference', 
        'Macro Prediction Difference', 
        'Area Under Macro Prediction Difference', 
        'Prediction Preservation', 
        'Area Under Prediction Preservation', 
        'Macro Prediction Preservation', 
        'Area Under Macro Prediction Preservation', 
        'Correlation Coefficient in All Importances', 
        'Correlation Coefficient in Top Importances', 
        'Correlation Coefficient in Bottom Importances', 
        'Avg. Mask Count', 
        'Elapsed Real Time', 
        'Peak Memory'
    ]
    
    # Group by data and explainer, calculate mean and SE
    summary_data = []
    for (data, explainer), group in combined_df.groupby(['data', 'explainer']):
        row = {'Dataset': data, 'Explainer': explainer}
        
        for metric in metrics:
            if metric in group.columns:
                values = group[metric].dropna()
                if len(values) > 0:
                    mean_val = values.mean()
                    se_val = values.std() / (len(values) ** 0.5) if len(values) > 1 else 0
                    
                    # Format: multiply small values by 1000 for readability (except time/memory/count metrics)
                    if metric in ["Correlation Coefficient in All Importances", "Correlation Coefficient in Top Importances", "Correlation Coefficient in Bottom Importances", "Elapsed Real Time", "Peak Memory", "Avg. Mask Count"]:
                        row[metric] = f"{mean_val:.2f}±{se_val:.2f}"
                    else:
                        row[metric] = f"{mean_val*1000:.2f}±{se_val*1000:.2f}"
        
        summary_data.append(row)
    
    # Create and display summary
    summary_df = pd.DataFrame(summary_data)
    
    # Sort by explainer in specified order
    explainer_order = ["IG", "DeepLIFT", "AFO", "WinIT", "TIMING", "SWINGOLD", "SWING"]
    summary_df['Explainer'] = pd.Categorical(summary_df['Explainer'], categories=explainer_order, ordered=True)
    summary_df = summary_df.sort_values(['Dataset', 'Explainer']).reset_index(drop=True)
    
    print("\nSUMMARY AGGREGATED OVER SEEDS:")
    print(summary_df.to_csv(index=False))
    
    # Save results
    summary_df.to_csv("aggregated_summary.csv", index=False)
    combined_df.to_csv("all_raw_results.csv", index=False)
    
    return summary_df

# For activityo dataset (different num_samples_per_instance)
def aggregate_activityo():
    modeltype = "LSTM"
    data_list = ["activityo"]
    explainer_list = ["SWING", "SWINGOLD", "IG", "DeepLIFT", "AFO", "WinIT", "TIMING"]
    seed_list = ["0", "1", "2", "3", "4"]
    num_samples_per_instance = 200  # Different for activityo
    time_difference = 1
    top_points = 50
    top_ratio = 0.01
    use_top_points = True
    
    all_data = []
    
    for data in data_list:
        for explainer in explainer_list:
            for seed in seed_list:
                filename = f"../output/{modeltype}_{data}_{explainer}_{seed}_samples_{num_samples_per_instance}_td_{time_difference}_top_points_{top_points}_top_ratio_{top_ratio}_use_top_points_{use_top_points}/{data}/results.csv"
                
                if os.path.exists(filename):
                    df = pd.read_csv(filename)
                    df['data'] = data
                    df['explainer'] = explainer
                    df['seed'] = seed
                    all_data.append(df)
    
    if all_data:
        combined_df = pd.concat(all_data, ignore_index=True)
        
        # All metrics
        metrics = [
            'Prediction Difference', 
            'Area Under Prediction Difference', 
            'Macro Prediction Difference', 
            'Area Under Macro Prediction Difference', 
            'Prediction Preservation', 
            'Area Under Prediction Preservation', 
            'Macro Prediction Preservation', 
            'Area Under Macro Prediction Preservation', 
            'Correlation Coefficient in All Importances', 
            'Correlation Coefficient in Top Importances', 
            'Correlation Coefficient in Bottom Importances', 
            'Avg. Mask Count', 
            'Elapsed Real Time', 
            'Peak Memory'
        ]
        
        summary_data = []
        for (data, explainer), group in combined_df.groupby(['data', 'explainer']):
            row = {'Dataset': data, 'Explainer': explainer}
            
            for metric in metrics:
                if metric in group.columns:
                    values = group[metric].dropna()
                    if len(values) > 0:
                        mean_val = values.mean()
                        se_val = values.std() / (len(values) ** 0.5) if len(values) > 1 else 0
                        
                        if metric in ["Correlation Coefficient in All Importances", "Correlation Coefficient in Top Importances", "Correlation Coefficient in Bottom Importances", "Elapsed Real Time", "Peak Memory", "Avg. Mask Count"]:
                            row[metric] = f"{mean_val:.2f}±{se_val:.2f}"
                        else:
                            row[metric] = f"{mean_val*1000:.2f}±{se_val*1000:.2f}"
            
            summary_data.append(row)
        
        summary_df = pd.DataFrame(summary_data)
        
        # Sort by explainer in specified order
        explainer_order = ["IG", "DeepLIFT", "AFO", "WinIT", "TIMING", "SWINGOLD", "SWING"]
        summary_df['Explainer'] = pd.Categorical(summary_df['Explainer'], categories=explainer_order, ordered=True)
        summary_df = summary_df.sort_values(['Dataset', 'Explainer']).reset_index(drop=True)
        
        print("\nACTIVITYO SUMMARY AGGREGATED OVER SEEDS:")
        print(summary_df.to_csv(index=False))
        
        summary_df.to_csv("activityo_aggregated_summary.csv", index=False)

aggregate_results_over_seeds()
aggregate_activityo()

# %%
import pandas as pd

# Helper function to find result files with multiple naming patterns
def find_result_file(base_path):
    """Find results.csv or results (1).csv, results (2).csv, etc."""
    # Try exact filename first
    if os.path.exists(base_path):
        return base_path
    
    # Try numbered variations
    for i in range(1, 10):
        alt_path = base_path.replace("results.csv", f"results ({i}).csv")
        if os.path.exists(alt_path):
            return alt_path
    
    return None

# For ablation study experiments (output/iclr/ path)
def aggregate_ablation_studies():
    """Parse ablation study experiments with different configurations."""
    
    modeltype = "LSTM"
    data_list = ["mimic3o"]
    seed_list = ["0", "1", "2", "3", "4"]
    num_samples_per_instance = 5
    time_difference = 24
    top_points = 50
    top_ratio = 0.01
    use_top_points = True
    
    all_data = []
    
    # 1. Overall path ablation (near/far)
    explainer_list = ["SWING"]
    swing_overall_path_list = ["near", "far"]
    swing_baseline = "carry_forward"
    swing_path = "dual"
    swing_n_samples = 50
    swing_td = 1
    
    print("Checking overall path ablation files...")
    for swing_overall_path in swing_overall_path_list:
        for data in data_list:
            for explainer in explainer_list:
                for seed in seed_list:
                    base_filename = f"../output/iclr/{modeltype}_{data}_{explainer}_{swing_overall_path}_{swing_baseline}_{swing_path}_{swing_n_samples}_{swing_td}_{seed}_samples_{num_samples_per_instance}_td_{time_difference}_top_points_{top_points}_top_ratio_{top_ratio}_use_top_points_{use_top_points}/{data}/results.csv"
                    
                    filename = find_result_file(base_filename)
                    if filename:
                        df = pd.read_csv(filename)
                        df['data'] = data
                        df['explainer'] = explainer
                        df['seed'] = seed
                        df['config_type'] = 'overall_path'
                        df['config_value'] = swing_overall_path
                        all_data.append(df)
                        print(f"Found overall_path={swing_overall_path}, seed={seed}: {filename}")
                    else:
                        print(f"Missing overall_path={swing_overall_path}, seed={seed}: {base_filename}")
    
    # 2. Baseline ablation (zero + linear)
    swing_baseline = "zero"
    swing_path = "linear"
    swing_n_samples = 50
    swing_td = 1
    
    print("Checking baseline ablation files...")
    for data in data_list:
        for explainer in explainer_list:
            for seed in seed_list:
                base_filename = f"../output/iclr/{modeltype}_{data}_{explainer}_{swing_baseline}_{swing_path}_{swing_n_samples}_{swing_td}_{seed}_samples_{num_samples_per_instance}_td_{time_difference}_top_points_{top_points}_top_ratio_{top_ratio}_use_top_points_{use_top_points}/{data}/results.csv"
                
                filename = find_result_file(base_filename)
                if filename:
                    df = pd.read_csv(filename)
                    df['data'] = data
                    df['explainer'] = explainer
                    df['seed'] = seed
                    df['config_type'] = 'baseline'
                    df['config_value'] = f"{swing_baseline}_{swing_path}"
                    all_data.append(df)
                    print(f"Found baseline={swing_baseline}_{swing_path}, seed={seed}: {filename}")
                else:
                    print(f"Missing baseline={swing_baseline}_{swing_path}, seed={seed}: {base_filename}")
    
    # 3. Path ablation (linear, old, new, dual)
    swing_baseline = "carry_forward"
    swing_path_list = ["linear", "old", "new", "dual"]
    swing_n_samples = 50
    swing_td = 1
    
    print("Checking path ablation files...")
    for swing_path in swing_path_list:
        for data in data_list:
            for explainer in explainer_list:
                for seed in seed_list:
                    base_filename = f"../output/iclr/{modeltype}_{data}_{explainer}_{swing_baseline}_{swing_path}_{swing_n_samples}_{swing_td}_{seed}_samples_{num_samples_per_instance}_td_{time_difference}_top_points_{top_points}_top_ratio_{top_ratio}_use_top_points_{use_top_points}/{data}/results.csv"
                    
                    filename = find_result_file(base_filename)
                    if filename:
                        df = pd.read_csv(filename)
                        df['data'] = data
                        df['explainer'] = explainer
                        df['seed'] = seed
                        df['config_type'] = 'path'
                        df['config_value'] = swing_path
                        all_data.append(df)
                        print(f"Found path={swing_path}, seed={seed}: {filename}")
                    else:
                        print(f"Missing path={swing_path}, seed={seed}: {base_filename}")
    
    # 4. N samples ablation (10, 20, 30, 50, 100)
    swing_baseline = "carry_forward"
    swing_path = "dual"
    swing_n_samples_list = ["10", "20", "30", "50", "100"]
    swing_td = 1
    
    print("Checking N samples ablation files...")
    for swing_n_samples in swing_n_samples_list:
        for data in data_list:
            for explainer in explainer_list:
                for seed in seed_list:
                    base_filename = f"../output/iclr/{modeltype}_{data}_{explainer}_{swing_baseline}_{swing_path}_{swing_n_samples}_{swing_td}_{seed}_samples_{num_samples_per_instance}_td_{time_difference}_top_points_{top_points}_top_ratio_{top_ratio}_use_top_points_{use_top_points}/{data}/results.csv"
                    
                    filename = find_result_file(base_filename)
                    if filename:
                        df = pd.read_csv(filename)
                        df['data'] = data
                        df['explainer'] = explainer
                        df['seed'] = seed
                        df['config_type'] = 'n_samples'
                        df['config_value'] = swing_n_samples
                        all_data.append(df)
                        print(f"Found N_samples={swing_n_samples}, seed={seed}: {filename}")
                    else:
                        print(f"Missing N_samples={swing_n_samples}, seed={seed}: {base_filename}")
    
    # 5. TD ablation - SKIPPED for now
    print("Skipping TD ablation...")
    
    # 6. SWINGOLD experiments (same structure)
    explainer_list = ["SWINGOLD"]
    
    # SWINGOLD overall path
    swing_overall_path_list = ["near", "far"]
    swing_baseline = "carry_forward"
    swing_path = "dual"
    swing_n_samples = 50
    swing_td = 1
    
    for swing_overall_path in swing_overall_path_list:
        for data in data_list:
            for explainer in explainer_list:
                for seed in seed_list:
                    filename = f"../output/iclr/{modeltype}_{data}_{explainer}_{swing_overall_path}_{swing_baseline}_{swing_path}_{swing_n_samples}_{swing_td}_{seed}_samples_{num_samples_per_instance}_td_{time_difference}_top_points_{top_points}_top_ratio_{top_ratio}_use_top_points_{use_top_points}/{data}/results.csv"
                    
                    if os.path.exists(filename):
                        df = pd.read_csv(filename)
                        df['data'] = data
                        df['explainer'] = explainer
                        df['seed'] = seed
                        df['config_type'] = 'overall_path'
                        df['config_value'] = swing_overall_path
                        all_data.append(df)
    
    # SWINGOLD baseline
    swing_baseline = "zero"
    swing_path = "linear"
    swing_n_samples = 50
    swing_td = 1
    
    for data in data_list:
        for explainer in explainer_list:
            for seed in seed_list:
                filename = f"../output/iclr/{modeltype}_{data}_{explainer}_{swing_baseline}_{swing_path}_{swing_n_samples}_{swing_td}_{seed}_samples_{num_samples_per_instance}_td_{time_difference}_top_points_{top_points}_top_ratio_{top_ratio}_use_top_points_{use_top_points}/{data}/results.csv"
                
                if os.path.exists(filename):
                    df = pd.read_csv(filename)
                    df['data'] = data
                    df['explainer'] = explainer
                    df['seed'] = seed
                    df['config_type'] = 'baseline'
                    df['config_value'] = f"{swing_baseline}_{swing_path}"
                    all_data.append(df)
    
    # SWINGOLD path ablation
    swing_baseline = "carry_forward"
    swing_path_list = ["linear", "old", "new", "dual"]
    swing_n_samples = 50
    swing_td = 1
    
    for swing_path in swing_path_list:
        for data in data_list:
            for explainer in explainer_list:
                for seed in seed_list:
                    filename = f"../output/iclr/{modeltype}_{data}_{explainer}_{swing_baseline}_{swing_path}_{swing_n_samples}_{swing_td}_{seed}_samples_{num_samples_per_instance}_td_{time_difference}_top_points_{top_points}_top_ratio_{top_ratio}_use_top_points_{use_top_points}/{data}/results.csv"
                    
                    if os.path.exists(filename):
                        df = pd.read_csv(filename)
                        df['data'] = data
                        df['explainer'] = explainer
                        df['seed'] = seed
                        df['config_type'] = 'path'
                        df['config_value'] = swing_path
                        all_data.append(df)
    
    # SWINGOLD n_samples ablation (note: different output path)
    swing_baseline = "carry_forward"
    swing_path = "dual"
    swing_n_samples_list = ["10", "20", "30", "50", "100"]
    swing_td = 1
    
    for swing_n_samples in swing_n_samples_list:
        for data in data_list:
            for explainer in explainer_list:
                for seed in seed_list:
                    filename = f"../output/{modeltype}_{data}_{explainer}_{swing_baseline}_{swing_path}_{swing_n_samples}_{swing_td}_{seed}_samples_{num_samples_per_instance}_td_{time_difference}_top_points_{top_points}_top_ratio_{top_ratio}_use_top_points_{use_top_points}/{data}/results.csv"
                    
                    if os.path.exists(filename):
                        df = pd.read_csv(filename)
                        df['data'] = data
                        df['explainer'] = explainer
                        df['seed'] = seed
                        df['config_type'] = 'n_samples'
                        df['config_value'] = swing_n_samples
                        all_data.append(df)
    
    # SWINGOLD td ablation
    swing_baseline = "carry_forward"
    swing_path = "dual"
    swing_n_samples = 50
    swing_td_list = ["0", "1", "2", "3", "5", "10"]
    
    for swing_td in swing_td_list:
        for data in data_list:
            for explainer in explainer_list:
                for seed in seed_list:
                    filename = f"../output/iclr/{modeltype}_{data}_{explainer}_{swing_baseline}_{swing_path}_{swing_n_samples}_{swing_td}_{seed}_samples_{num_samples_per_instance}_td_{time_difference}_top_points_{top_points}_top_ratio_{top_ratio}_use_top_points_{use_top_points}/{data}/results.csv"
                    
                    if os.path.exists(filename):
                        df = pd.read_csv(filename)
                        df['data'] = data
                        df['explainer'] = explainer
                        df['seed'] = seed
                        df['config_type'] = 'swing_td'
                        df['config_value'] = swing_td
                        all_data.append(df)
    
    if not all_data:
        print("No ablation study data found")
        return
    
    # Combine all results
    combined_df = pd.concat(all_data, ignore_index=True)
    
    # All metrics
    metrics = [
        'Prediction Difference', 
        'Area Under Prediction Difference', 
        'Macro Prediction Difference', 
        'Area Under Macro Prediction Difference', 
        'Prediction Preservation', 
        'Area Under Prediction Preservation', 
        'Macro Prediction Preservation', 
        'Area Under Macro Prediction Preservation', 
        'Correlation Coefficient in All Importances', 
        'Correlation Coefficient in Top Importances', 
        'Correlation Coefficient in Bottom Importances', 
        'Avg. Mask Count', 
        'Elapsed Real Time', 
        'Peak Memory'
    ]
    
    # Generate summaries for each config type
    config_types = combined_df['config_type'].unique()
    
    for config_type in config_types:
        print(f"\n{'='*60}")
        print(f"ABLATION STUDY: {config_type.upper()}")
        print(f"{'='*60}")
        
        config_df = combined_df[combined_df['config_type'] == config_type]
        
        summary_data = []
        for (explainer, config_value), group in config_df.groupby(['explainer', 'config_value']):
            row = {'Explainer': explainer, 'Configuration': config_value}
            
            for metric in metrics:
                if metric in group.columns:
                    values = group[metric].dropna()
                    if len(values) > 0:
                        mean_val = values.mean()
                        se_val = values.std() / (len(values) ** 0.5) if len(values) > 1 else 0
                        
                        if metric in ["Elapsed Real Time", "Peak Memory", "Avg. Mask Count"]:
                            row[metric] = f"{mean_val:.3f}±{se_val:.3f}"
                        else:
                            row[metric] = f"{mean_val*1000:.2f}±{se_val*1000:.2f}"
            
            summary_data.append(row)
        
        summary_df = pd.DataFrame(summary_data)
        
        # Sort by explainer and config value
        if config_type in ['n_samples', 'swing_td']:
            # Numeric sorting for these
            summary_df['config_sort'] = summary_df['Configuration'].astype(int)
            summary_df = summary_df.sort_values(['Explainer', 'config_sort']).drop('config_sort', axis=1)
        else:
            summary_df = summary_df.sort_values(['Explainer', 'Configuration'])
        
        summary_df = summary_df.reset_index(drop=True)
        
        print(f"\n{config_type.upper()} ABLATION SUMMARY:")
        print(summary_df.to_csv(index=False))
        
        # Save individual summaries
        summary_df.to_csv(f"ablation_{config_type}_summary.csv", index=False)
    
    # Save combined raw data
    combined_df.to_csv("ablation_all_raw_results.csv", index=False)
    
    print(f"\n{'='*60}")
    print("ABLATION ANALYSIS COMPLETE!")
    print("Files generated:")
    for config_type in config_types:
        print(f"  - ablation_{config_type}_summary.csv")
    print("  - ablation_all_raw_results.csv")
    print(f"{'='*60}")

aggregate_ablation_studies()