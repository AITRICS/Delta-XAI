# --------------------------
# Library Import
# --------------------------
import os
import random
import pickle
import argparse
import logging
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd

import torch
import torch.backends.cudnn as cudnn

from timeshap.utils import calc_avg_event
from timeshap.explainer import (
    local_pruning, 
    local_event, 
    local_feat, 
    local_cell_level
)

from config import PRUNING_DICT, EVENT_DICT, FEATURE_DICT, CELL_DICT, FEATURE_RANGE
from timeshap_wrapper import MultiInputModelWrapper
from timeshap_visualizer import ExplanationVisualizer

from models.lstm import LSTM, EnsembleModel


# -------------------------
# Defining Methods for TimeSHAP
# -------------------------
def load_models(model_num:int) -> EnsembleModel:
    """
    Load and prepare ensemble of models from checkpoints

    Args:    
        - num_models: number of models to load
    Returns:
        - Ensemble model combining all loaded models
    """
    logging.debug('Loading models...')

    # Initialize model
    model_list = []
    for _, _ in enumerate(range(model_num)):
        model_list.append(LSTM())
        
    # Validate checkpoints
    checkpoints = os.listdir(args.checkpoint_dir)
    if len(checkpoints) != model_num:
        raise RuntimeError(f"Expect {model_num} checkpoints, but fount {len(checkpoints)}")
    
    # Load checkpoints
    checkpoint_list = [
        torch.load(os.path.join(args.checkpoint_dir, cp), map_location=torch.device(args.device))
        for cp in checkpoints
    ]

    # Apply saved states to models
    for model, checkpoint in zip(model_list, checkpoint_list):
        model.load_state_dict(checkpoint['model_state'])
    del checkpoint_list

    # Set training mode
    for model in model_list:
        model.train(False)      # **
        model.lstm.train(True)  # Training mode on

    return EnsembleModel(model_list)

def preprocess_data() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load and preprocess data for TimeShap analysis

    Returns:
        Tuple containing
        - base_data: Background data for SHAP analysis
        - infer_data: Data to be explaind
        - infer_age: Age data for inference
        - infer_pid: Patient IDs
    """
    logging.debug('data preprocess')

    # Load pickles files
    with open(args.base_pkl, 'rb') as f:
        base = pickle.load(f)
    with open(args.infer_pkl, 'rb') as f:
        infer = pickle.load(f)

    # Extract data components
    base_data = base['data']    
    infer_data = infer['data']
    infer_age = infer['age']   
    infer_pid = infer['pid']    

    # Sample base data if needed
    if len(base_data) > args.base_num:  
        base_data = random.sample(base_data, args.base_num)

    # Convert to numpy arrays
    base_data = np.array(base_data)
    infer_data = np.array(infer_data)
    infer_age = np.array(infer_age)

    return base_data, infer_data, infer_age, infer_pid

def prepare_explanation_data(
        base_data:np.ndarray, infer_data:np.ndarray, infer_pid:np.ndarray
) -> Dict:
    """
    Prepares data for TimeShap explanation generation
    
    Args:
        base_data: Background data
        infer_data: target data to be explained
        infer_pid: Patient IDs
    
    Returns:
        dict: A dictionary containing:
            - df_infer_data: Processed inference data
            - df_base_data: Processed background data
            - average_event: Calculated average events
            - model_features: List of model features
            - infer_pid: Patient IDs
    """

    # Define parameters
    model_features = list(FEATURE_RANGE.keys())
    n_ids, n_timestamps, n_features = infer_data.shape
    timestamps = np.tile(np.arange(n_timestamps), n_ids)
    ids = np.repeat(np.arange(n_ids), n_timestamps)

    # Create DataFrame for infer/background data
    df_infer_data = pd.DataFrame(
        infer_data.reshape(-1, n_features), columns=model_features
    ).assign(
        Timestamp=timestamps, ID=ids
    )[['ID', 'Timestamp'] + model_features]

    df_base_data = pd.DataFrame(
        base_data.reshape(-1, n_features), columns=model_features
    ).assign(
        Timestamp=timestamps, ID=ids
    )[['ID', 'Timestamp'] + model_features]

    # Calculate average events ofr SHAP background
    average_event = calc_avg_event(df_base_data, numerical_feats=model_features, categorical_feats=[])

    # Return all processed data in a dictionarry
    return {
        'df_infer_data': df_infer_data,
        'df_base_data': df_base_data,
        'average_event': average_event,
        'model_features': model_features,
        'infer_pid': infer_pid
    }

def timeshap_and_plot(
        model:EnsembleModel, base_data:np.ndarray, 
        infer_data:np.ndarray, infer_age:np.ndarray, infer_pid:np.ndarray
) -> None:
    """
    Generate TimeSHAP explanations and create visualizations

    Args:
        - model: Trained ensemble model
        - base_data: Background data for SHAP analysis
        - infer_data: Target data to be explained
        - infer_age: Age data for each patient
        - infer_pid: Patient IDs
    """
    logging.debug('Generating explanations and visualizations...')

    # Prepare data for explanations
    data_info = prepare_explanation_data(base_data, infer_data, infer_pid)
    infer_data = torch.tensor(infer_data, dtype=torch.float32)  # np.ndarray -> tensor
    infer_age = torch.tensor(infer_age, dtype=torch.float32)    # np.ndarray -> tensor
    output_list = model(infer_data, infer_age).cpu().data.numpy()   # Generate model predictions

    # Create & define model wrpper
    model_wrapped = MultiInputModelWrapper(
        model=model,
        fixed_age=infer_age,
        device=torch.device(args.device)
    )
    f_hs = lambda x, y=None: model_wrapped.predict_last_hs(x, y)

    # Initialize visualization handler
    visualizer = ExplanationVisualizer(args.save_dir)

    for idx, output in enumerate(output_list):
        # Prepare target-specific data
        target_data = prepare_target_data(data_info, idx)

        # Generate explanations
        explanations = generate_explanations(f_hs, target_data, data_info, idx)

        # Visualize explanations
        visualize_explanations(visualizer, data_info, idx, output, explanations)

def prepare_target_data(data_info: Dict, target_id: int) -> Dict:
    """
    Prepare the target data for explanations.

    Args:
        - data_info: Dictionary containing processed data.
        - target_id: Target ID to explain.

    Returns:
        Dict: Target-specific data including `arr_target_data` and `target_pid`.
    """
    df_infer_data = data_info['df_infer_data']
    model_features = data_info['model_features']
    id_column = 'ID'

    arr_target_data = np.expand_dims(
        df_infer_data[model_features][df_infer_data[id_column] == target_id].to_numpy(copy=True),
        axis=0
    )
    target_pid = data_info['infer_pid'][target_id]

    return {'arr_target_data': arr_target_data, 'target_pid': target_pid}

def generate_explanations(f_hs, target_data: Dict, data_info: Dict, target_id: int) -> Dict:
    """
    Generate all explanations (pruning, event, feature, cell levels) for a target.

    Args:
        - f_hs: Prediction function.
        - target_data: Dictionary containing target-specific data.
        - data_info: Dictionary containing processed data.
        - target_id: Target ID to explain.

    Returns:
        Dict: Explanations at all levels.
    """
    arr_target_data = target_data['arr_target_data']

    average_event = data_info['average_event']
    id_column = 'ID'

    # Generate explanations at each level
    coal_plot_data, coal_prun_idx = local_pruning(f_hs, arr_target_data, PRUNING_DICT, average_event, target_id, id_column)
    pruning_idx = arr_target_data.shape[1] + coal_prun_idx  # define pruning_idx
    event_data = local_event(f_hs, arr_target_data, EVENT_DICT, target_id, id_column, average_event, pruning_idx)
    feat_data = local_feat(f_hs, arr_target_data, FEATURE_DICT, target_id, id_column, average_event, pruning_idx)
    cell_data = local_cell_level(f_hs, arr_target_data, CELL_DICT, event_data, feat_data, target_id, id_column, average_event, pruning_idx)

    return {
        'coal_plot_data': coal_plot_data,
        'coal_prun_idx': coal_prun_idx,
        'event_data': event_data,
        'feat_data': feat_data,
        'cell_data': cell_data
    }

def visualize_explanations(visualizer, data_info: Dict, target_id: int, output: float, explanations: Dict) -> None:
    """
    Visualize and save the explanations.

    Args:
        - visualizer: ExplanationVisualizer object.
        - data_info: Dictionary containing processed data.
        - target_id: Target ID to explain.
        - output: Model output for the target.
        - explanations: Dictionary containing generated explanations.
    """
    target_pid = data_info['infer_pid'][target_id]
    target_score = round(output * 100)

    visualizer.visualize_explanations(
        target_pid, target_score,
        explanations['coal_plot_data'], explanations['coal_prun_idx'],
        explanations['event_data'], explanations['feat_data'], explanations['cell_data']
    )

def main(args:argparse.Namespace) -> None:
    """
    Main function for setting up and running TimeSHAP

    Args: 
        - args: Parsed command-line arguments
    """
    # Step 1: Seed Setting
    np.random.seed(args.seed)
    random.seed(args.seed)

    # Step 2: Model Loading
    ensemble_model = load_models(model_num = args.model_num)

    # Step 3: Data Loading & Preprocessing
    base_data, infer_data, infer_age, infer_pid = preprocess_data()

    # Step 4: Model Explanation and Visualization
    timeshap_and_plot(ensemble_model, base_data, infer_data, infer_age, infer_pid)
 
if __name__ == "__main__":
    """
    [Argument Parsing]
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument('--checkpoint_dir', type=str, required=True, help="Directory containing model checkpoints.")
    parser.add_argument('--base_pkl', type=str, required=True, help="Path to the base data pickle file.")
    parser.add_argument('--infer_pkl', type=str, required=True, help="Path to the inference data pickle file.")
    parser.add_argument('--save_dir', type=str, required=True, help="Directory to save visualization results.")
    parser.add_argument('--base_num', type=int, default=100, help="Number of base data samples.")
    parser.add_argument('--model_num', type=int, default=10, help="Number of models in the ensemble.")
    parser.add_argument('--device', type=str, default='cpu', help="Device to run the model (e.g., 'cpu', 'cuda').")
    args = parser.parse_args()
    

    main(args)