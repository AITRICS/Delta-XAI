# %%
import pandas as pd
import os
import glob
from typing import Dict, List, Tuple
import traceback
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def find_swing_ablation_files(base_path: str, data: str="mimic3o", modeltype: str="LSTM", 
                             explainer: str="SWING", seed_list: List[str]=None,
                             sample_num: str="5", td: str="24",
                             top_points: str="50", top_ratio: str="0.01",
                             use_top_points: str="True") -> Dict[str, List[str]]:
    """
    Find result files for SWING ablation studies with different configurations.
    Returns a dictionary with categories of experiments.
    """
    if seed_list is None:
        seed_list = ["0", "1", "2", "3", "4"]
    
    result_files = {
        "baseline_ablation": [],  # zero vs carry_forward
        "path_ablation": [],      # linear, old, new, dual
        "n_samples_ablation": [], # 10, 20, 30, 50, 100
        "td_ablation": []         # 0, 1, 2, 3, 5, 10
    }
    
    # Baseline ablation (zero vs carry_forward)
    baselines = ["zero", "carry_forward"]
    for baseline in baselines:
        for seed in seed_list:
            # Default values for other parameters
            path = "linear" if baseline == "zero" else "dual"
            n_samples = "50"
            swing_td = "1"
            
            file_path = f"{base_path}/{modeltype}_{data}_{explainer}_{baseline}_{path}_{n_samples}_{swing_td}_{seed}_samples_{sample_num}_td_{td}_top_points_{top_points}_top_ratio_{top_ratio}_use_top_points_{use_top_points}/{data}/results.csv"
            
            if os.path.exists(file_path):
                result_files["baseline_ablation"].append((file_path, baseline, seed))
                print(f"Found baseline ablation file: {file_path}")
    
    # Path ablation (linear, old, new, dual)
    paths = ["linear", "old", "new", "dual"]
    baseline = "carry_forward"
    n_samples = "50"
    swing_td = "1"
    
    for path in paths:
        for seed in seed_list:
            file_path = f"{base_path}/{modeltype}_{data}_{explainer}_{baseline}_{path}_{n_samples}_{swing_td}_{seed}_samples_{sample_num}_td_{td}_top_points_{top_points}_top_ratio_{top_ratio}_use_top_points_{use_top_points}/{data}/results.csv"
            
            if os.path.exists(file_path):
                result_files["path_ablation"].append((file_path, path, seed))
                print(f"Found path ablation file: {file_path}")
    
    # N samples ablation (10, 20, 30, 50, 100)
    n_samples_list = ["10", "20", "30", "50", "100"]
    baseline = "carry_forward"
    path = "dual"
    swing_td = "1"
    
    for n_samples in n_samples_list:
        for seed in seed_list:
            file_path = f"{base_path}/{modeltype}_{data}_{explainer}_{baseline}_{path}_{n_samples}_{swing_td}_{seed}_samples_{sample_num}_td_{td}_top_points_{top_points}_top_ratio_{top_ratio}_use_top_points_{use_top_points}/{data}/results.csv"
            
            if os.path.exists(file_path):
                result_files["n_samples_ablation"].append((file_path, n_samples, seed))
                print(f"Found n_samples ablation file: {file_path}")
    
    # TD ablation (0, 1, 2, 3, 5, 10)
    td_list = ["0", "1", "2", "3", "5", "10"]
    baseline = "carry_forward"
    path = "dual"
    n_samples = "50"
    
    for swing_td in td_list:
        for seed in seed_list:
            file_path = f"{base_path}/{modeltype}_{data}_{explainer}_{baseline}_{path}_{n_samples}_{swing_td}_{seed}_samples_{sample_num}_td_{td}_top_points_{top_points}_top_ratio_{top_ratio}_use_top_points_{use_top_points}/{data}/results.csv"
            
            if os.path.exists(file_path):
                result_files["td_ablation"].append((file_path, swing_td, seed))
                print(f"Found td ablation file: {file_path}")
    
    return result_files

def parse_swing_ablation_results(result_files: Dict[str, List[Tuple[str, str, str]]]) -> Dict[str, pd.DataFrame]:
    """
    Parse the result files for each ablation category and return DataFrames.
    """
    parsed_results = {}
    
    for category, files in result_files.items():
        all_results = []
        
        for file_path, param_value, seed in files:
            try:
                df = pd.read_csv(file_path)
                
                # Add metadata columns
                df["param_value"] = param_value
                df["seed"] = seed
                
                all_results.append(df)
                
            except Exception as e:
                print(f"Error processing {file_path}: {str(e)}")
                traceback.print_exc()
        
        if all_results:
            try:
                combined_df = pd.concat(all_results, ignore_index=True)
                parsed_results[category] = combined_df
                print(f"Successfully parsed {len(all_results)} files for {category}")
            except Exception as e:
                print(f"Error combining results for {category}: {str(e)}")
                traceback.print_exc()
        else:
            print(f"No results to parse for {category}")
    
    return parsed_results

def generate_ablation_summaries(parsed_results: Dict[str, pd.DataFrame], output_dir: str="swing_ablation_results"):
    """
    Generate summary tables and plots for each ablation study.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Key metrics to analyze
    metrics = [
        "Prediction Difference",
        "Area Under Prediction Difference",
        "Macro Prediction Difference",
        "Area Under Macro Prediction Difference",
        "Prediction Preservation",
        "Area Under Prediction Preservation",
        "Macro Prediction Preservation",
        "Area Under Macro Prediction Preservation",
        "Correlation Coefficient in All Importances",
        # "Elapsed Real Time"
    ]
    
    category_labels = {
        "baseline_ablation": "Baseline Type",
        "path_ablation": "Path Type",
        "n_samples_ablation": "Number of Samples",
        "td_ablation": "Time Difference"
    }
    
    for category, df in parsed_results.items():
        if df.empty:
            continue
            
        print(f"\nGenerating summaries for {category}...")
        
        # Create summary table
        summary_data = []
        param_values = df["param_value"].unique()
        
        for param_value in param_values:
            row = {"Parameter": param_value}
            param_df = df[df["param_value"] == param_value]
            
            for metric in metrics:
                if metric in param_df.columns:
                    mean_val = param_df[metric].mean()
                    se_val = param_df[metric].std(ddof=1) / (len(param_df) ** 0.5) if len(param_df) > 0 else 0
                    
                    # Format differently based on metric type
                    if metric in ["Elapsed Real Time", "Correlation Coefficient in All Importances"]:
                        row[metric] = f"{mean_val:.2f}±{se_val:.2f}"
                    else:
                        # Multiply by 1000 for better readability for small values
                        row[metric] = f"{mean_val*1000:.2f}±{se_val*1000:.2f}"
                        # row[f"{metric}_raw"] = mean_val
                        # row[f"{metric}_se"] = se_val
            
            summary_data.append(row)
        
        # Create summary DataFrame and print it as CSV
        summary_df = pd.DataFrame(summary_data)
        print(f"\n{category.upper()} SUMMARY TABLE (CSV FORMAT):")
        # Print the DataFrame in CSV format to stdout
        print(summary_df.to_csv(index=False))
        
        # Save the summary for reference
        summary_file = f"{output_dir}/{category}_summary.csv"
        summary_df.to_csv(summary_file, index=False)
        print(f"Saved summary to {summary_file}")
        
        # Generate plots for key metrics
        for metric in metrics:
            if metric in df.columns:
                plt.figure(figsize=(10, 6))
                
                # For numerical parameters, ensure proper ordering
                if category in ["n_samples_ablation", "td_ablation"]:
                    param_values = sorted([int(x) for x in param_values])
                    param_values = [str(x) for x in param_values]
                
                # Prepare data for plotting
                plot_data = []
                for param_value in param_values:
                    param_df = df[df["param_value"] == param_value]
                    for _, row in param_df.iterrows():
                        if metric in row:
                            plot_data.append({
                                "Parameter": param_value,
                                "Value": row[metric] * (1000 if metric != "Elapsed Real Time" else 1)
                            })
                
                plot_df = pd.DataFrame(plot_data)
                
                # Create plot without legend
                ax = sns.barplot(x="Parameter", y="Value", data=plot_df)
                plt.title(f"{metric} by {category_labels[category]}")
                plt.xlabel(category_labels[category])
                plt.ylabel(f"{metric}" + (" (×1000)" if metric != "Elapsed Real Time" else ""))
                plt.xticks(rotation=45)
                
                # Remove legend
                if ax.get_legend() is not None:
                    ax.get_legend().remove()
                
                plt.tight_layout()
                
                # Save plot
                plot_file = f"{output_dir}/{category}_{metric.replace(' ', '_')}.png"
                plt.savefig(plot_file)
                plt.close()
                print(f"Saved plot to {plot_file}")
    
    print("\nAll summaries and plots generated successfully!")

def find_specific_swing_config(base_path: str, data: str="mimic3o", modeltype: str="LSTM", 
                              explainer: str="SWING", baseline: str="zero", path: str="dual",
                              n_samples: str="50", swing_td: str="1", seed_list: List[str]=None,
                              sample_num: str="5", td: str="24",
                              top_points: str="50", top_ratio: str="0.01",
                              use_top_points: str="True") -> List[str]:
    """
    Find result files for a specific SWING configuration (baseline=zero, path=dual).
    Returns a list of file paths that match the criteria.
    """
    if seed_list is None:
        seed_list = ["0"]
    
    result_files = []
    
    for seed in seed_list:
        file_path = f"{base_path}/{modeltype}_{data}_{explainer}_{baseline}_{path}_{n_samples}_{swing_td}_{seed}_samples_{sample_num}_td_{td}_top_points_{top_points}_top_ratio_{top_ratio}_use_top_points_{use_top_points}/{data}/results.csv"
        
        if os.path.exists(file_path):
            result_files.append((file_path, f"{baseline}_{path}", seed))
            print(f"Found specific config file: {file_path}")
    
    return result_files

def parse_specific_swing_config(base_path: str, data: str="mimic3o", modeltype: str="LSTM", 
                               explainer: str="SWING", baseline: str="zero", path: str="dual",
                               n_samples: str="50", swing_td: str="1", seed_list: List[str]=None,
                               sample_num: str="5", td: str="24",
                               top_points: str="50", top_ratio: str="0.01",
                               use_top_points: str="True") -> pd.DataFrame:
    """
    Parse results for a specific SWING configuration (baseline=zero, path=dual).
    Returns a DataFrame with the parsed results.
    """
    result_files = find_specific_swing_config(
        base_path, data, modeltype, explainer, baseline, path,
        n_samples, swing_td, seed_list, sample_num, td,
        top_points, top_ratio, use_top_points
    )
    
    if not result_files:
        print(f"No files found for baseline={baseline}, path={path}")
        return pd.DataFrame()
    
    all_results = []
    
    for file_path, config, seed in result_files:
        try:
            df = pd.read_csv(file_path)
            # Print column names to debug
            print(f"Columns in {file_path}: {df.columns.tolist()}")
            
            df['config'] = config
            df['seed'] = seed
            all_results.append(df)
        except Exception as e:
            print(f"Error reading {file_path}: {str(e)}")
    
    if not all_results:
        return pd.DataFrame()
    
    combined_df = pd.concat(all_results, ignore_index=True)
    
    # Calculate summary statistics based on available columns
    available_metrics = [col for col in ['Prediction Difference', 'Area Under Prediction Difference', 
                                        'Macro Prediction Difference', 'Area Under Macro Prediction Difference',
                                        'Prediction Preservation', 'Area Under Prediction Preservation',
                                        'Macro Prediction Preservation', 'Area Under Macro Prediction Preservation',
                                        "Correlation Coefficient in All Importances"] 
                         if col in combined_df.columns]
    
    if available_metrics:
        # Group by config and calculate statistics for available metrics
        summary_dict = {'config': combined_df['config'].unique().tolist()}
        
        for metric in available_metrics:
            mean_values = combined_df.groupby('config')[metric].mean().values
            std_values = combined_df.groupby('config')[metric].std().values
            
            summary_dict[f"{metric}_mean"] = mean_values * 1000
            # summary_dict[f"{metric}_std"] = std_values
        
        summary = pd.DataFrame(summary_dict)
        
        print("\nSummary for baseline=zero, path=dual (CSV FORMAT):")
        print(summary.to_csv(index=False))
        
        # Save the results
        output_dir = "swing_ablation_results"
        os.makedirs(output_dir, exist_ok=True)
        
        combined_df.to_csv(f"{output_dir}/zero_dual_full_results.csv", index=False)
        summary.to_csv(f"{output_dir}/zero_dual_summary.csv")
        
        print(f"Results saved to {output_dir}/zero_dual_full_results.csv and {output_dir}/zero_dual_summary.csv")
    else:
        print("No metrics found in the results file that match expected metrics.")
        # Save the raw results anyway for inspection
        output_dir = "swing_ablation_results"
        os.makedirs(output_dir, exist_ok=True)
        combined_df.to_csv(f"{output_dir}/zero_dual_raw_results.csv", index=False)
        print(f"Raw results saved to {output_dir}/zero_dual_raw_results.csv")
    
    return combined_df

def main():
    # Define parameters
    data = "mimic3o"
    modeltype = "LSTM"
    explainer = "SWING"
    seed_list = ["0", "1", "2", "3", "4"]
    base_path = "../output/iclr"  # Change this to your output directory
    
    try:
        print(f"Finding SWING ablation files in {base_path}...")
        result_files = find_swing_ablation_files(
            base_path, data, modeltype, explainer, seed_list, 
            sample_num="5", td="24", top_points="50", top_ratio="0.01", use_top_points="True"
        )
        
        # Check if we found any files
        total_files = sum(len(files) for files in result_files.values())
        if total_files == 0:
            print("No result files found. Check the paths and file naming pattern.")
            return
        
        print(f"Found {total_files} result files across all ablation categories")
        
        # Parse results
        parsed_results = parse_swing_ablation_results(result_files)
        
        # Generate summaries and plots
        generate_ablation_summaries(parsed_results)
        
        # Save the full parsed results for further analysis
        for category, df in parsed_results.items():
            if not df.empty:
                df.to_csv(f"swing_ablation_results/{category}_full_results.csv", index=False)
                print(f"Saved full results for {category}")
        
        # Parse zero-dual configuration
        parse_zero_dual_config()
    
    except Exception as e:
        print(f"Error in main execution: {str(e)}")
        traceback.print_exc()

def parse_zero_dual_config():
    base_path = "../output/iclr"  # Change this to your output directory
    
    try:
        print(f"Finding SWING files with baseline=zero, path=dual in {base_path}...")
        results_df = parse_specific_swing_config(
            base_path, baseline="zero", path="dual", seed_list=["0"]
        )
        
        if results_df.empty:
            print("No results found for the specified configuration.")
        else:
            print(f"Successfully parsed {len(results_df)} results.")
            
    except Exception as e:
        print(f"Error in parsing zero-dual configuration: {str(e)}")
        traceback.print_exc()

if __name__ == "__main__":
    main()

# %%
