from __future__ import annotations

import os
import gc
import pathlib
from typing import Dict, List
import traceback
import logging

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.font_manager import FontProperties

from data.dataloader import DeltaXAIDataset
from utils.utils import aggregate_scores
from utils.config import FEATURE_MAP, FEATURE_MEAN, FEATURE_STD, FEATURE_INDEX_TO_NAME


class BoxPlotter:
    """
    A class for plotting various box plots as plotExampleBox in FIT repo.
    """

    def __init__(self, dataset, plot_path, num_to_plot=20, explainer_name="", time_difference=1):
        self.dataset = dataset
        self.plot_path = plot_path
        self.num_to_plot = num_to_plot
        self.explainer_name = explainer_name
        self.time_difference = time_difference
        testset = list(dataset.test_loader.dataset)
        self.x_test = torch.stack([x[0] for x in testset]).cpu().numpy()
        self.y_test = torch.stack([x[1] for x in testset]).cpu().numpy()
        self.mask_test = torch.stack([x[2] for x in testset]).cpu().numpy()
        self.plot_path.mkdir(parents=True, exist_ok=True)

    def plot_combined_visualization(
        self,
        importances: Dict[int, np.ndarray],
        x_test: np.ndarray,
        mask_test: np.ndarray,
        new_xs: Dict[int, np.ndarray],
        new_masks: Dict[int, np.ndarray],
        importance_masks: Dict[int, np.ndarray],
        orig_preds: Dict[int, np.ndarray],
        new_preds: Dict[int, np.ndarray],
        y_test: np.ndarray,
        mask_name: str,
    ) -> None:
        #target_marker
        """Plot combined visualization for both original and masked data"""
        # Set memory-efficient backend
        plt.switch_backend("Agg")

        # Helper function to safely transpose arrays
        def safe_transpose(arr, axes=(0, 2, 1)):
            if arr is None:
                return None
            if arr.ndim == 3:  # Only transpose 3D arrays
                return np.transpose(arr, axes)
            return arr

        # Safely transpose all arrays
        importances = {cv: safe_transpose(importances[cv]) for cv in importances}
        x_test = safe_transpose(x_test)
        mask_test = safe_transpose(mask_test)
        new_xs = {cv: safe_transpose(new_xs[cv]) for cv in new_xs}
        new_masks = {cv: safe_transpose(new_masks[cv]) for cv in new_masks}
        importance_masks = {
            cv: safe_transpose(importance_masks[cv]) for cv in importance_masks
        }

        # optional: scale importances and predictions by 100 for better visualization
        importances = {cv: importances[cv] * 100 for cv in importances}
        orig_preds = {cv: orig_preds[cv] * 100 for cv in orig_preds}
        new_preds = {cv: new_preds[cv] * 100 for cv in new_preds}

        # Set up fonts
        font_path = "scripts/Times New Roman.ttf"
        TITLE_SIZE = 28
        SUBTITLE_SIZE = 24
        LABEL_SIZE = 18

        times_new_roman_title = FontProperties(fname=font_path, size=TITLE_SIZE)
        times_new_roman_subtitle = FontProperties(fname=font_path, size=SUBTITLE_SIZE)
        times_new_roman_label = FontProperties(fname=font_path, size=LABEL_SIZE)

        plt.rcParams["figure.max_open_warning"] = False

        # Use self.plot_path directly as it's set from the command line argument
        base_path = pathlib.Path(str(self.plot_path))  # Convert to Path object
        for cv, importance_unaggregated in importances.items():
            for i in range(self.num_to_plot):
                try:
                    # Get label value
                    label_val = float(y_test[i])
                    if isinstance(orig_preds[cv], (int, float, np.number)):
                        orig_pred_val = float(orig_preds[cv])
                    else:
                        orig_pred_val = float(orig_preds[cv][i])
                    if isinstance(new_preds[cv], (int, float, np.number)):
                        new_pred_val = float(new_preds[cv])
                    else:
                        new_pred_val = float(new_preds[cv][i])

                    # Create figure with 3x2 subplots
                    fig, axes = plt.subplots(3, 2, figsize=(15, 14))

                    # Main title with Times New Roman font
                    title_text = f"Sample {i} (Label: {'Positive' if label_val == 1 else 'Negative'}, Original Prediction: {orig_pred_val:.3f}, Masked Prediction: {new_pred_val:.3f})"
                    fig.suptitle(
                        title_text, fontproperties=times_new_roman_title, y=0.95
                    )

                    # Function to add calibrated indices with Times New Roman font
                    def add_calibrated_indices(ax, data):
                        num_rows, num_cols = data.shape
                        ax.set_yticks(range(num_rows))
                        ax.set_yticklabels(
                            range(num_rows),
                            fontproperties=times_new_roman_label,
                            fontsize=10,
                        )
                        ax.set_xticks(range(num_cols))
                        ax.set_xticklabels(
                            range(num_cols),
                            fontproperties=times_new_roman_label,
                            fontsize=10,
                            rotation=90,
                        )
                        ax.tick_params(axis="both", which="major", length=0)

                    # Plot configurations
                    plot_configs = [
                        {
                            "data": (
                                x_test[i].cpu().numpy()
                                if torch.is_tensor(x_test[i])
                                else x_test[i]
                            ),
                            "title": "Original Input",
                            "cmap": "Reds",
                            "pos": (0, 0),
                            "symmetric": True,
                            "vmin": 0,
                        },
                        {
                            "data": (
                                new_xs[cv][i].cpu().numpy()
                                if torch.is_tensor(new_xs[cv][i])
                                else new_xs[cv][i]
                            ),
                            "title": "Masked Input",
                            "cmap": "Reds",
                            "pos": (0, 1),
                            "symmetric": True,
                            "vmin": 0,
                        },
                        {
                            "data": (
                                mask_test[i].cpu().numpy()
                                if torch.is_tensor(mask_test[i])
                                else mask_test[i]
                            ),
                            "title": "Original Mask",
                            "cmap": "Reds",
                            "pos": (1, 0),
                            "symmetric": False,
                            "vmin": 0,
                            "vmax": 1,
                        },
                        {
                            "data": (
                                new_masks[cv][i].cpu().numpy()
                                if torch.is_tensor(new_masks[cv][i])
                                else new_masks[cv][i]
                            ),
                            "title": "New Mask",
                            "cmap": "Reds",
                            "pos": (1, 1),
                            "symmetric": False,
                            "vmin": 0,
                            "vmax": 1,
                        },
                        {
                            "data": (
                                importance_unaggregated[i].cpu().numpy()
                                if torch.is_tensor(importance_unaggregated[i])
                                else importance_unaggregated[i]
                            ),
                            "title": "Feature Attributions",
                            "cmap": "RdBu_r",
                            "pos": (2, 0),
                            "symmetric": True,
                            "center": 0,
                        },
                        {
                            "data": (
                                importance_masks[cv][i].cpu().numpy()
                                if torch.is_tensor(importance_masks[cv][i])
                                else importance_masks[cv][i]
                            ),
                            "title": "Removed Points",
                            "cmap": "gray_r",
                            "pos": (2, 1),
                            "symmetric": False,
                            "vmin": 0,
                            "vmax": 1,
                        },
                    ]

                    # Create all subplots
                    for config in plot_configs:
                        ax = axes[config["pos"]]
                        data = np.asarray(config["data"], dtype=np.float32)

                        # Special handling for Feature Attributions
                        if config["title"] == "Feature Attributions":
                                                            # Check if all attributions are non-negative
                                if np.all(data >= 0):
                                    # For non-negative attributions, map to symmetric range for RdBu_r
                                    # This maps [0, max] to [-max, max] so that:
                                    # 0 -> blue, max/2 -> white, max -> red
                                    data_max = float(np.max(data))
                                    if data_max > 0:
                                        # Map [0, max] to [-max, max] for proper RdBu_r coloring
                                        mapped_data = 2 * data - data_max
                                    else:
                                        mapped_data = data
                                    
                                    im = ax.imshow(
                                        mapped_data,
                                        cmap=config["cmap"],
                                        interpolation="nearest",
                                        aspect="auto",
                                        vmin=-data_max,
                                        vmax=data_max
                                    )
                                else:
                                    # Original symmetric handling for mixed positive/negative attributions
                                    abs_max = float(np.max(np.abs(data)))
                                    norm = plt.Normalize(vmin=-abs_max, vmax=abs_max)
                                    im = ax.imshow(
                                        data,  # Use original data, not abs(data)
                                        cmap=config["cmap"],
                                        interpolation="nearest",
                                        aspect="auto",
                                        norm=norm
                                    )
                        else:
                            # Original handling for other plots
                            if config["symmetric"]:
                                abs_max = float(np.max(np.abs(data)))
                                vmin = config.get("vmin", -abs_max)
                                vmax = abs_max
                            else:
                                vmin = config.get("vmin", None)
                                vmax = config.get("vmax", None)

                                im = ax.imshow(
                                data,
                                cmap=config["cmap"],
                                interpolation="nearest",
                                aspect="auto",
                                vmin=vmin,
                                vmax=vmax,
                            )

                        # Add calibrated indices
                        add_calibrated_indices(ax, data)

                        # Add grid for cells
                        num_rows, num_cols = data.shape
                        ax.set_xticks(np.arange(-0.5, num_cols, 1), minor=True)
                        ax.set_yticks(np.arange(-0.5, num_rows, 1), minor=True)
                        ax.grid(
                            which="minor",
                            color="gray",
                            linestyle="-",
                            linewidth=0.5,
                            alpha=0.3,
                        )

                        ax.set_title(
                            config["title"],
                            fontproperties=times_new_roman_subtitle,
                            pad=10,
                        )

                        cbar = plt.colorbar(im, ax=ax)
                        cbar.ax.tick_params(labelsize=LABEL_SIZE)
                        
                        # Set Times New Roman for all colorbar text elements
                        for label in cbar.ax.get_yticklabels():
                            label.set_fontproperties(times_new_roman_label)
                        
                        # Configure scientific notation to use Times New Roman
                        import matplotlib as mpl
                        import matplotlib.ticker as ticker
                        
                        # Store original settings
                        original_mathtext_fontset = mpl.rcParams.get('mathtext.fontset', 'dejavusans')
                        original_mathtext_rm = mpl.rcParams.get('mathtext.rm', 'sans')
                        
                        # Set Times New Roman for math text (scientific notation)
                        mpl.rcParams['mathtext.fontset'] = 'custom'
                        mpl.rcParams['mathtext.rm'] = 'Times New Roman'
                        mpl.rcParams['mathtext.it'] = 'Times New Roman:italic'
                        mpl.rcParams['mathtext.bf'] = 'Times New Roman:bold'
                        
                        # Force the colorbar to use scientific notation with the new font
                        formatter = ticker.ScalarFormatter(useMathText=True)
                        cbar.ax.yaxis.set_major_formatter(formatter)
                        
                        # Set font for offset text and move it to the right
                        cbar.ax.yaxis.offsetText.set_fontproperties(times_new_roman_label)
                        
                        # Move the scientific notation text to the right
                        current_pos = cbar.ax.yaxis.offsetText.get_position()
                        cbar.ax.yaxis.offsetText.set_position((current_pos[0] + 0.1, current_pos[1]))  # Adjust the 0.05 value as needed
                        
                        # Force redraw using the correct method
                        plt.draw()
                        
                        # Restore original settings
                        mpl.rcParams['mathtext.fontset'] = original_mathtext_fontset
                        mpl.rcParams['mathtext.rm'] = original_mathtext_rm

                        for spine in ax.spines.values():
                            spine.set_visible(True)
                            spine.set_linewidth(1.5)

                    plt.tight_layout(rect=[0, 0, 1, 0.95])

                    # Create save directory with proper path handling
                    save_dir = (
                        base_path
                        / self.explainer_name
                    )
                    save_dir.mkdir(parents=True, exist_ok=True)
                    save_path = save_dir / f"sample_{i}.png"

                    logging.info(f"Saving plot to: {save_path}")  # Debug print

                    plt.savefig(
                        str(save_path),
                        bbox_inches="tight",
                        dpi=200,
                    )

                except Exception as e:
                    print(f"Error plotting sample {i}: {str(e)}")
                    traceback.print_exc()

                finally:
                    plt.close("all")

                if i % 5 == 0:
                    gc.collect()

    def _plot_single_visualization(self, _inputs: Dict[int, np.ndarray], 
                                         y_test: np.ndarray,
                                        input_name: str) -> None:
        """
        Plot single heatmap either law input feature or feature attribution.
        """
        #target_marker
        # Set memory-efficient backend
        plt.switch_backend("Agg")

        # Calculate time steps: T2 (current) is last time step, T1 (previous) based on time_difference
        T2 = None  # Current time step (last)
        T1 = None  # Previous time step
        
        # Determine time steps from data shape
        for cv, importance_unaggregated in _inputs.items():
            if importance_unaggregated is not None and len(importance_unaggregated) > 0:
                sample_data = importance_unaggregated[0]
                if torch.is_tensor(sample_data):
                    sample_data = sample_data.cpu().numpy()
                
                if sample_data.ndim >= 2:
                    time_steps = sample_data.shape[0]  # Assuming time is first dimension
                    T2 = time_steps - 1  # Last time step (0-indexed)
                    T1 = max(0, T2 - self.time_difference)  # Previous time step
                break

        # if input_name != "Original_Input":
        #     import pdb; pdb.set_trace()

        # Helper function to safely transpose arrays
        def safe_transpose(arr, axes=(0, 2, 1)):
            if arr is None:
                return None
            if arr.ndim == 3:  # Only transpose 3D arrays
                return np.transpose(arr, axes)
            return arr

        # Safely transpose all arrays
        importances = {cv: safe_transpose(_inputs[cv]) for cv in _inputs}

        # Set up fonts
        font_path = "scripts/Times New Roman.ttf"
        TITLE_SIZE = 40
        SUBTITLE_SIZE = 24
        LABEL_SIZE = 26

        times_new_roman_title = FontProperties(fname=font_path, size=TITLE_SIZE)
        times_new_roman_subtitle = FontProperties(fname=font_path, size=SUBTITLE_SIZE)
        times_new_roman_label = FontProperties(fname=font_path, size=LABEL_SIZE)

        # Use matplotlib's built-in math text renderer (no LaTeX installation required)
        plt.rcParams['mathtext.default'] = 'regular'
        plt.rcParams["figure.max_open_warning"] = False

        base_path = pathlib.Path(str(self.plot_path))  # Convert to Path object
        for cv, importance_unaggregated in importances.items():
            for i in range(self.num_to_plot):
                try:
                    # Get label value
                    label_val = float(y_test[i])

                    fig, ax = plt.subplots(figsize=(15, 14))

                    if input_name=='Original_Input':
                        title_name = 'Input'
                    elif input_name.endswith('TimeXPP'):
                        title_name = 'TimeX++'
                    elif 'SWING' in input_name:
                        title_name = 'SWING'
                    elif input_name.endswith('zero'):
                        title_name = input_name.split('_')[0]
                    else:
                        title_name = input_name
                    title_text = title_name
                    fig.suptitle(title_text, fontproperties=times_new_roman_title, x=0.40, y=0.95)

                    # Function to add calibrated indices with Times New Roman font
                    def add_calibrated_indices(ax, data):
                        num_rows, num_cols = data.shape
                        ax.set_yticks(range(num_rows))
                        ax.set_yticklabels(
                            range(num_rows),
                            fontproperties=times_new_roman_label,
                            fontsize=20,
                        )
                        
                        # Create x-axis labels with T1 and T2 markers
                        x_labels = []
                        for col in range(num_cols):
                            # if col == T1:
                            #     x_labels.append(f"{col}" + r" ($T_1$)")
                            # elif col == T2:
                            #     x_labels.append(f"{col}" + r" ($T_2$)")
                            # else:
                            x_labels.append(str(col))
                        
                        ax.set_xticks(range(num_cols))
                        ax.set_xticklabels(
                            x_labels,
                            fontproperties=times_new_roman_label,
                            fontsize=20,
                            rotation=90,
                        )
                        ax.tick_params(axis="both", which="major", length=0)

                    data = importance_unaggregated[i].cpu().numpy() \
                           if torch.is_tensor(importance_unaggregated[i]) \
                           else importance_unaggregated[i]
                    data = np.asarray(data, dtype=np.float32)
                    _cmap = "RdBu_r"
                    
                    # Calculate T1 and T2 time steps for the entire sample
                    num_rows, num_cols = data.shape
                    T2 = num_cols - 1  # Current time step (last column, 0-indexed)
                    T1 = max(0, T2 - self.time_difference)  # Previous time step

                    if input_name != "Original_Input":
                        if 'Dynamask' in input_name or 'Extrmask' in input_name or 'ContraLSP' in input_name or 'TimeX' in input_name or 'TimeXPP' in input_name:
                            # For non-negative attributions, center colormap at mean value
                            data_mean = float(np.mean(data))
                            data_max = float(np.max(data))
                            data_min = float(np.min(data))
                            
                            # Calculate symmetric range around mean
                            max_deviation = max(data_max - data_mean, data_mean - data_min)
                            vmin = data_mean - max_deviation
                            vmax = data_mean + max_deviation
                            
                            im = ax.imshow(
                                data,
                                cmap=_cmap,
                                interpolation='nearest',
                                aspect='auto',
                                vmin=vmin,
                                vmax=vmax,
                            )
                        else:
                            # Original symmetric handling for mixed positive/negative attributions
                            abs_max = float(np.max(np.abs(data)))
                            vmin = -abs_max
                            vmax = abs_max

                            im = ax.imshow(
                                data,
                                cmap=_cmap,
                                interpolation='nearest',
                                aspect='auto',
                                vmin=vmin,
                                vmax=vmax,
                            )
                    else:
                        im = ax.imshow(
                            data,
                            cmap=_cmap,
                            interpolation='nearest',
                            aspect='auto',
                            vmin=-3,
                            vmax=3,
                        )

                    add_calibrated_indices(ax, data)

                    num_rows, num_cols = data.shape
                    ax.set_xticks(np.arange(-0.5, num_cols, 1), minor=True)
                    ax.set_yticks(np.arange(-0.5, num_rows, 1), minor=True)
                    ax.grid(
                        which='minor',
                        color='gray',
                        linestyle='-',
                        linewidth=0.5,
                        alpha=0.3,
                    )

                    cbar = plt.colorbar(im, ax=ax)
                    cbar.ax.tick_params(labelsize=LABEL_SIZE)
                    for label in cbar.ax.get_yticklabels():
                        label.set_fontproperties(times_new_roman_label)
                    
                    # Configure scientific notation to use Times New Roman
                    import matplotlib as mpl
                    import matplotlib.ticker as ticker
                    
                    # Store original settings
                    original_mathtext_fontset = mpl.rcParams.get('mathtext.fontset', 'dejavusans')
                    original_mathtext_rm = mpl.rcParams.get('mathtext.rm', 'sans')
                    
                    # Set Times New Roman for math text (scientific notation)
                    mpl.rcParams['mathtext.fontset'] = 'custom'
                    mpl.rcParams['mathtext.rm'] = 'Times New Roman'
                    mpl.rcParams['mathtext.it'] = 'Times New Roman:italic'
                    mpl.rcParams['mathtext.bf'] = 'Times New Roman:bold'
                    
                    # Force the colorbar to use scientific notation with the new font
                    formatter = ticker.ScalarFormatter(useMathText=True)
                    cbar.ax.yaxis.set_major_formatter(formatter)
                    
                    # Set font for offset text and move it to the right
                    cbar.ax.yaxis.offsetText.set_fontproperties(times_new_roman_label)
                    
                    # Move the scientific notation text to the right
                    current_pos = cbar.ax.yaxis.offsetText.get_position()
                    cbar.ax.yaxis.offsetText.set_position((current_pos[0] + 0.05, current_pos[1]))  # Adjust the 0.05 value as needed
                    
                    # Force redraw using the correct method
                    plt.draw()
                    
                    # Restore original settings
                    mpl.rcParams['mathtext.fontset'] = original_mathtext_fontset
                    mpl.rcParams['mathtext.rm'] = original_mathtext_rm

                    for spine in ax.spines.values():
                        spine.set_visible(True)
                        spine.set_linewidth(1.5)

                    # Add T₁ and T₂ labels at the top of the plot with LaTeX formatting
                    # Position them above the corresponding columns (negative y to be above the plot)
                    # import matplotlib as mpl
                    # mpl.rcParams.update({
                    #     "text.usetex": False,     # don't call system LaTeX
                    #     "mathtext.fontset": "cm", # Computer Modern math fonts
                    #     "font.family": "serif",   # match the general LaTeX serif feel
                    # })
                    # ax.text(T1, -2, r'$T_1$', fontsize=20, ha='center', va='top', rotation=90, usetex=True)
                    # ax.text(T2, -2, r'$T_2$', fontsize=20, ha='center', va='top', rotation=90, usetex=True)

                    # import matplotlib
                    # matplotlib.rcParams['text.usetex'] = True
                    # matplotlib.rcParams['text.latex.preamble'] = r'\usepackage{amsmath}'

                    # import matplotlib as mpl
                    # mpl.rcParams.update({
                    #     "text.usetex": False,      # make sure this is False
                    #     "mathtext.default": "regular",  # render normal text normally
                    # })
                    # ax.text(T1, -2, r'$T_1$', fontsize=20, ha='center', va='top', rotation=90)
                    # ax.text(T2, -2, r'$T_2$', fontsize=20, ha='center', va='top', rotation=90)

                    plt.tight_layout(rect=[0, 0, 1, 0.95])

                    save_dir = (
                        base_path
                        / input_name
                    )
                    save_dir.mkdir(parents=True, exist_ok=True)
                    save_path = save_dir / f"sample_{i}.png"

                    logging.info(f"Saving plot to: {save_path}")

                    plt.savefig(
                        str(save_path),
                        bbox_inches="tight",
                        dpi=200,
                    )
                except Exception as e:
                    print(f"Error plotting sample {i}: {str(e)}")
                    traceback.print_exc()

                finally:
                    plt.close("all")
                if i%5 == 0:
                    gc.collect()
                            

    def plot_importances(
        self, importances: Dict[int, np.ndarray], aggregate_method: str
    ) -> None:
        """
        Plot the importance for all cv and save it to files.

        Args:
            importances:
                A dictionary from CV to feature importances.
            aggregate_method:
                The aggregation method.
        """
        for cv, importance_unaggregated in importances.items():
            importance_scores = aggregate_scores(
                importance_unaggregated, aggregate_method
            )
            for i in range(self.num_to_plot):
                prefix = (
                    f"{self.explainer_name}_{aggregate_method}_cv_{cv}_attributions"
                )
                self._plot_single_visualization(
                    sample_idx=i,
                    explainer=f"{self.explainer_name}_{aggregate_method}_cv_{cv}_attributions",
                    pred=importance_scores[i],
                    label=self.y_test[i],
                    attr_map=importance_unaggregated[i],
                    save_dir=str(self.plot_path),
                    timewise=False,
                )

    def plot_ground_truth_importances(self, ground_truth_importance: np.ndarray):
        """
        Plot the ground truth importances for all cv and save it to files.

        Args:
            ground_truth_importance:
                The ground truth importance.
        """
        prefix = "ground_truth_attributions"
        for i in range(self.num_to_plot):
            self._plot_single_visualization(
                sample_idx=i,
                explainer=f"{self.explainer_name}_{prefix}_cv_{i}_attributions",
                pred=ground_truth_importance[i],
                label=self.y_test[i],
                attr_map=ground_truth_importance[i],
                save_dir=str(self.plot_path),
                timewise=False,
            )

    def plot_labels(self):
        """
        Plot the labels and save it to files. If the label is one-dimensional, skip the plotting.
        """
        if self.y_test.ndim != 2:
            return
        for i in range(self.num_to_plot):
            self._plot_single_visualization(
                sample_idx=i,
                explainer="labels",
                pred=self.y_test[i],
                label=self.y_test[i],
                attr_map=self.y_test[i],
                save_dir=str(self.plot_path),
                timewise=False,
            )

    def plot_x_pred(
        self,
        x: np.ndarray | Dict[int, np.ndarray] | None,
        preds: Dict[int, np.ndarray],
        prefix: str = None,
    ):
        """
        Plot the data and the corresponding predictions and save it to files.

        Args:
            x:
                The data. Can be a numpy array of a dictionary of CV to numpy arrays.
            preds:
                The predictions. A dictionary of CV to numpy arrays. (In case of only 1 data,
                the predictions are the predictions of the model of the corresponding CV
                on the same data.
            prefix:
                The prefix of the name of the files to be saved.
        """
        if x is None:
            x = self.x_test

        if isinstance(x, np.ndarray):
            for i in range(self.num_to_plot):
                filename_prefix = prefix if prefix is not None else "data"
                self._plot_single_visualization(
                    sample_idx=i,
                    explainer=f"{self.explainer_name}_{filename_prefix}_cv_{i}",
                    pred=x[i],
                    label=self.y_test[i],
                    attr_map=x[i],
                    save_dir=str(self.plot_path),
                    timewise=False,
                )
        elif isinstance(x, dict):
            for cv, xin in x.items():
                for i in range(self.num_to_plot):
                    filename_prefix = (
                        f"data_cv_{cv}" if prefix is None else f"{prefix}_cv_{cv}"
                    )
                    self._plot_single_visualization(
                        sample_idx=i,
                        explainer=f"{self.explainer_name}_{filename_prefix}_cv_{i}",
                        pred=xin[i],
                        label=self.y_test[i],
                        attr_map=xin[i],
                        save_dir=str(self.plot_path),
                        timewise=False,
                    )

        for cv, pred in preds.items():
            for i in range(self.num_to_plot):
                filename_prefix = (
                    f"preds_cv_{cv}" if prefix is None else f"{prefix}_cv_{cv}"
                )
                self._plot_single_visualization(
                    sample_idx=i,
                    explainer=f"{self.explainer_name}_{filename_prefix}_cv_{i}",
                    pred=pred[i],
                    label=self.y_test[i],
                    attr_map=pred[i],
                    save_dir=str(self.plot_path),
                    timewise=False,
                )


def visualize_per_sample_attribution(
    attributions,
    predictions,
    carry_forward_predictions,
    mask_test,
    inputs=None,
    carry_forward_inputs=None,
    feature_names=None,
    save_dir="plots/attributions",
    visualize_last_timestep=True,
):
    """
    Visualize attribution scores for prediction differences.

    Args:
        attributions: Attribution scores
        predictions: Model predictions
        carry_forward_predictions: Baseline predictions
        mask_test: Masks indicating observed features
        inputs: Current input values (optional)
        carry_forward_inputs: Baseline input values (optional)
        feature_names: Names of features
        save_dir: Directory to save plots
        visualize_last_timestep: Whether to visualize only the last timestep
    """
    # Set up fonts
    font_path = "scripts/Times New Roman.ttf"
    TITLE_SIZE = 20
    LABEL_SIZE = 16

    times_new_roman_title = FontProperties(fname=font_path, size=TITLE_SIZE)
    times_new_roman_label = FontProperties(fname=font_path, size=LABEL_SIZE)

    if feature_names is None:
        feature_names = [f"Feature {i}" for i in range(attributions.shape[2])]

    batch_size = attributions.shape[0]
    num_timesteps = attributions.shape[1]
    os.makedirs(save_dir, exist_ok=True)

    attributions = 100 * attributions
    predictions = 100 * predictions
    carry_forward_predictions = 100 * carry_forward_predictions

    # For each sample
    for sample_idx in range(min(batch_size, len(predictions))):
        # Determine which timesteps to visualize
        if visualize_last_timestep:
            timesteps_to_viz = [num_timesteps - 1]  # Just the last timestep
        else:
            timesteps_to_viz = range(1, num_timesteps)  # All timesteps except the first

        # For selected timesteps
        for t in timesteps_to_viz:
            # Get the prediction values safely
            orig_pred = predictions[sample_idx]
            base_pred = carry_forward_predictions[sample_idx]
            curr_attrs = attributions[sample_idx, t, :]

            order = np.argsort(np.abs(curr_attrs))
            active_mask = np.abs(curr_attrs[order]) > 0
            order = order[active_mask]
            num_features = len(order)

            # Skip plotting if there are no features to show
            if num_features == 0:
                continue

            # Set a maximum figure height to prevent excessively tall figures
            max_fig_height = 20  # Maximum height in inches
            row_height = 0.5
            base_height = max(3, num_features * row_height)  # Calculate base height

            # Apply scaling but cap at maximum height
            fig_height = min(base_height * 1.5, max_fig_height)
            plt.figure(figsize=(12, fig_height))

            # Plot variables
            rng = range(num_features)
            prev_loc = base_pred
            loc = base_pred

            # Get figure parameters for text positioning
            fig = plt.gcf()
            ax = plt.gca()
            renderer = fig.canvas.get_renderer()
            bbox = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
            width = bbox.width
            xlen = orig_pred - base_pred
            bbox_to_xscale = xlen / width if abs(xlen) > 1e-6 else 1.0

            for i, idx in enumerate(order):
                sval = float(
                    curr_attrs[idx]
                )  # Convert to float to ensure it's a scalar
                color = "#E9608E" if sval >= 0 else "#4AADDE"

                # Draw vertical line connecting previous bar end to current bar start
                if i > 0:
                    plt.plot(
                        [prev_loc, prev_loc],
                        [rng[i] - 1 - 0.4, rng[i] + 0.4],
                        color="gray",
                        linestyle="--",
                        linewidth=0.5,
                        zorder=-1,
                    )

                # Create rectangle instead of arrow
                height = 0.8 if num_features > 1 else 0.4
                rect = plt.Rectangle(
                    (loc, rng[i] - height / 2),  # (x, y)
                    sval,  # width
                    height,  # height
                    facecolor=color,
                    edgecolor="none",
                )

                ax.add_patch(rect)

                # Add value label (without input values)
                txt_obj = plt.text(
                    loc + sval / 2,
                    rng[i],
                    f"{sval:+.2f}",
                    ha="center",
                    va="center",
                    color="black",
                    fontsize=12,
                    fontproperties=times_new_roman_label,
                )

                # Handle text overflow
                text_bbox = txt_obj.get_window_extent(renderer=renderer)
                rect_bbox = rect.get_window_extent(renderer=renderer)
                if text_bbox.width > rect_bbox.width:
                    txt_obj.remove()
                    if sval >= 0:
                        plt.text(
                            loc + sval + bbox_to_xscale * 0.1,
                            rng[i],
                            f"{sval:+.2f}",
                            ha="left",
                            va="center",
                            color="black",
                            fontsize=12,
                            fontproperties=times_new_roman_label,
                        )
                    else:
                        plt.text(
                            loc + sval - bbox_to_xscale * 0.1,
                            rng[i],
                            f"{sval:+.2f}",
                            ha="right",
                            va="center",
                            color="black",
                            fontsize=12,
                            fontproperties=times_new_roman_label,
                        )

                # Update locations for next iteration
                prev_loc = loc + sval
                loc += sval

            # Add special connecting line for base value
            plt.plot(
                [orig_pred, orig_pred],
                [rng[-1] - 0.4, rng[-1] + 0.4],
                color="gray",
                linestyle="--",
                linewidth=0.5,
                zorder=-1,
            )

            # Customize plot
            plt.gca().set_yticks(range(num_features))

            # Create enhanced y-tick labels with unnormalized feature values
            y_tick_labels = []

            for (
                idx
            ) in order:  # Only create labels for the features we're actually showing
                feature_name = feature_names[idx]
                if inputs is not None and carry_forward_inputs is not None:
                    # Get normalized values
                    curr_input_norm = inputs[sample_idx, -1, idx].item()
                    base_input_norm = carry_forward_inputs[sample_idx, -1, idx].item()

                    # Get mean and std for unnormalization
                    # feature_idx = FEATURE_MAP.get(feature_name, idx)
                    mean = (
                        FEATURE_MEAN[feature_name]
                        if feature_name in FEATURE_MEAN.keys()
                        else 0
                    )
                    std = (
                        FEATURE_STD[feature_name]
                        if feature_name in FEATURE_STD.keys()
                        else 1
                    )

                    # Unnormalize values
                    curr_input_unnorm = curr_input_norm * std + mean
                    base_input_unnorm = base_input_norm * std + mean

                    # Format based on the specific feature requirements
                    if "Glascow" in feature_name or feature_name in [
                        "Hours",
                        "Diastolic Blood Pressure",
                        "Systolic Blood Pressure",
                        "Mean Arterial Pressure",
                        "Heart Rate",
                        "Glucose",
                        "Oxygen Saturation",
                        "Respiratory Rate",
                        "Capillary Refill Rate",
                    ]:
                        # Integer format
                        feature_name = f"{feature_name} ({int(base_input_unnorm)} → {int(curr_input_unnorm)})"
                    elif feature_name in ["Height", "Weight", "pH", "Temperature"]:
                        # 2 decimal places
                        feature_name = f"{feature_name} ({base_input_unnorm:.2f} → {curr_input_unnorm:.2f})"
                    else:
                        # Default to 1 decimal place for any other features
                        feature_name = f"{feature_name} ({base_input_unnorm:.1f} → {curr_input_unnorm:.1f})"

                y_tick_labels.append(feature_name)

            plt.gca().set_yticklabels(
                y_tick_labels, fontproperties=times_new_roman_label
            )

            # Set x-axis ticks font
            ax.tick_params(axis="x", labelsize=12)
            for tick in ax.get_xticklabels():
                tick.set_fontproperties(times_new_roman_label)

            # Add reference lines and styling with labels
            # Bottom label for "Previous"
            ax2 = ax.twiny()
            ax2.set_xlim(ax.get_xlim())
            ax2.set_xticks([base_pred])
            ax2.set_xticklabels(
                [f"Base Score: {base_pred:.2f}"], fontproperties=times_new_roman_label
            )
            ax2.xaxis.set_ticks_position("bottom")
            ax2.xaxis.set_label_position("bottom")
            ax2.tick_params(axis="x", pad=20)
            ax2.spines["right"].set_visible(False)
            ax2.spines["top"].set_visible(False)
            ax2.spines["left"].set_visible(False)
            ax2.spines["bottom"].set_visible(False)

            # Top label for "Current"
            ax3 = ax.twiny()
            ax3.set_xlim(ax.get_xlim())
            ax3.set_xticks([orig_pred])
            ax3.set_xticklabels(
                [f"Current Score: {orig_pred:.2f}"],
                fontproperties=times_new_roman_label,
            )
            ax3.xaxis.set_ticks_position("top")
            ax3.xaxis.set_label_position("top")
            ax3.tick_params(axis="x", pad=10)
            ax3.spines["right"].set_visible(False)
            ax3.spines["top"].set_visible(False)
            ax3.spines["left"].set_visible(False)
            ax3.spines["bottom"].set_visible(False)

            y_max = (rng[0] + 0.4 - ax.get_ylim()[0]) / (
                ax.get_ylim()[1] - ax.get_ylim()[0]
            )
            plt.axvline(
                base_pred,
                0,
                y_max,
                color="gray",
                linestyle="--",
                linewidth=0.5,
                zorder=-1,
            )
            plt.axvline(
                orig_pred,
                0,
                1,
                color="gray",
                linestyle="--",
                linewidth=0.5,
                zorder=-1,
            )

            for i in range(num_features):
                plt.axhline(i, color="gray", lw=0.5, dashes=(1, 5), zorder=-1)

            # Clean up axes
            ax.spines["right"].set_visible(False)
            ax.spines["top"].set_visible(False)
            ax.spines["left"].set_visible(False)

            # Find the last time where any feature was observed (mask sum > 0)
            last_observed_time = -1
            mask_numpy = mask_test[sample_idx]  # Already transposed above

            for prev_t in range(t - 1, -1, -1):
                # Sum across features for the timestep
                if prev_t < mask_numpy.shape[0] and np.sum(mask_numpy[prev_t, :]) > 0:
                    last_observed_time = prev_t
                    break

            # Format title with the last observed time
            title_time = last_observed_time if last_observed_time != -1 else t - 1
            plt.title(
                f"Score Evolution: {base_pred:.2f} → {orig_pred:.2f} (Difference = {orig_pred - base_pred:+.2f})",
                fontproperties=times_new_roman_title,
            )

            # Special filename for last timestep
            if t == num_timesteps - 1:
                save_path = os.path.join(
                    save_dir, f"sample_{sample_idx:03d}_last_timestep.png"
                )
            else:
                save_path = os.path.join(
                    save_dir, f"sample_{sample_idx:03d}_{t:03d}.png"
                )

            logging.info(f"Saving plot to: {save_path}")
            plt.savefig(
                save_path,
                bbox_inches="tight",
                dpi=300,
            )
            plt.close("all")


def visualize_temporal_evolution(
    feature_values,
    masks,
    predictions,
    feature_names=None,
    save_dir="output/temporal",
):
    # Convert tensors to numpy and transpose from (B,F,T) to (B,T,F)
    if torch.is_tensor(feature_values):
        feature_values = feature_values.cpu().numpy()
    if torch.is_tensor(predictions):
        predictions = predictions.cpu().numpy()
    if torch.is_tensor(masks):
        masks = masks.cpu().numpy()

    # Transpose from (B,F,T) to (B,T,F)
    feature_values = np.transpose(feature_values, (0, 2, 1))
    masks = np.transpose(masks, (0, 2, 1))
    predictions = np.round(predictions * 100, 2)

    # Set up fonts with increased sizes
    font_path = "scripts/Times New Roman.ttf"
    TITLE_SIZE = 48
    LEGEND_SIZE = 18
    LABEL_SIZE = 24
    FEATURE_LEGEND_SIZE = 20  # Slightly reduced to fit more labels

    times_new_roman_title = FontProperties(fname=font_path, size=TITLE_SIZE)
    times_new_roman_legend = FontProperties(fname=font_path, size=LEGEND_SIZE)
    times_new_roman_label = FontProperties(fname=font_path, size=LABEL_SIZE)
    times_new_roman_feature_legend = FontProperties(
        fname=font_path, size=FEATURE_LEGEND_SIZE
    )

    # Color palette
    base_colors = [
        # Base colors
        "#000000",  # Black (Height)
        "#1F77B4",  # Blue (Hours)
        "#FF7F0E",  # Orange (DBP)
        "#2CA02C",  # Green (FiO2)
        "#D62728",  # Red (Glucose)
        "#9467BD",  # Purple (HR)
        "#8C564B",  # Brown (MBP)
        "#E377C2",  # Pink (SpO2)
        "#7F7F7F",  # Gray (RR)
        "#BCBD22",  # Olive (SBP)
        "#17BECF",  # Cyan (Temp)
        "#AEC7E8",  # Light Blue (Weight)
        "#FFBB78",  # Light Orange (pH)
        # Extended palette for categorical features
        "#98DF8A",  # Light Green (Cap. Refill)
        # GCS Eye - Blue family
        "#1F77B4",  # Blue
        "#6BAED6",  # Medium Blue
        "#9ECAE1",  # Light Blue
        "#C6DBEF",  # Very Light Blue
        # GCS Motor - Red family
        "#D62728",  # Red
        "#E6550D",  # Dark Orange
        "#FD8D3C",  # Medium Orange
        "#FDAE6B",  # Light Orange
        "#FDD0A2",  # Very Light Orange
        "#FEE6CE",  # Pale Orange
        # GCS Total - Green family
        "#2CA02C",  # Green
        "#31A354",  # Darker Green
        "#74C476",  # Medium Green
        "#A1D99B",  # Light Green
        "#C7E9C0",  # Very Light Green
        "#41AB5D",  # Forrest Green
        "#78C679",  # Grass Green
        "#ADDD8E",  # Mint Green
        "#D9F0A3",  # Pale Green
        "#F7FCB9",  # Lightest Green
        "#FFFFCC",  # Very Pale Yellow
        "#EDF8B1",  # Pale Yellow
        "#C7E9B4",  # Very Pale Green
        # GCS Verbal - Purple family
        "#9467BD",  # Purple
        "#8C6BB1",  # Medium Purple
        "#9E9AC8",  # Light Purple
        "#DADAEB",  # Very Light Purple
        "#F2F0F7",  # Pale Purple
    ]

    MAES_COLOR = "#1F4D78"  # Navy blue for MAES plot

    os.makedirs(save_dir, exist_ok=True)

    for sample_idx in range(feature_values.shape[0]):
        sample_dir = os.path.join(save_dir, f"sample_{sample_idx:03d}")
        if not os.path.exists(sample_dir):
            os.makedirs(sample_dir)

        for end_time in range(1, feature_values.shape[2]):
            print(f"{sample_idx=} {end_time=}")
            print(
                f"{predictions[end_time, sample_idx]=} {predictions[end_time - 1, sample_idx]=}"
            )
            if (
                predictions[end_time, sample_idx]
                == predictions[end_time - 1, sample_idx]
            ):
                continue

            # Create figure with wider aspect ratio for side-by-side plots and increased height
            fig = plt.figure(figsize=(36, 14))  # Increased height from 10 to 14

            # Create GridSpec with side-by-side layout and less spacing
            gs = plt.GridSpec(
                1, 2, width_ratios=[1, 1], wspace=0.1
            )

            # Create subplots with GridSpec
            ax1 = fig.add_subplot(gs[0])
            ax2 = fig.add_subplot(gs[1])

            time_points = np.arange(end_time + 1)  # Only up to current timestep
            valid_timesteps = np.zeros(len(time_points), dtype=bool)

            # Collect valid timesteps up to current time
            for feat_idx, feature in enumerate(feature_names):
                feat_idx_data = FEATURE_MAP[feature]
                # Access using transposed indices (t,f) instead of (f,t)
                mask_data = masks[sample_idx, : end_time + 1, feat_idx_data]
                valid_timesteps = valid_timesteps | (mask_data > 0)

            # Plot MAES predictions up to current time
            valid_time_points = time_points[valid_timesteps]
            valid_pred_data = predictions[: end_time + 1, sample_idx][valid_timesteps]

            if len(valid_time_points) > 0:
                ax1.plot(
                    valid_time_points,
                    valid_pred_data,
                    color=MAES_COLOR,
                    linewidth=2,
                    marker="o",
                    markersize=6,
                    markeredgecolor="white",
                    markeredgewidth=1,
                    zorder=2,
                    label="Score",
                )

            # MAES plot styling
            ax1.set_title("Score", fontproperties=times_new_roman_title, y=1.2)
            ax1.set_xlabel("Time Step", fontproperties=times_new_roman_label)
            ax1.grid(True, linestyle="--", alpha=0.3, color="gray")
            ax1.set_axisbelow(True)
            ax1.set_ylim(-10, 110)
            ax1.set_xlim(-1, 49)
            ax1.set_xticks(valid_time_points)
            ax1.set_xticklabels(valid_time_points, fontproperties=times_new_roman_label)

            # Plot features up to current time
            lines = []
            labels = []
            for feat_idx, feature in enumerate(feature_names):
                feat_idx_data = FEATURE_MAP[feature]
                # Access using transposed indices (t,f) instead of (f,t)
                mask_data = masks[sample_idx, : end_time + 1, feat_idx_data]
                feature_data = feature_values[sample_idx, : end_time + 1, feat_idx_data]

                valid_points = mask_data > 0
                if np.any(valid_points):
                    line = ax2.plot(
                        time_points[valid_points],
                        feature_data[valid_points],
                        label=feature,
                        marker="o",
                        markersize=6,
                        linewidth=2,
                        color=base_colors[feat_idx % len(base_colors)],  # Ensure we don't go out of bounds
                        markeredgecolor="white",
                        markeredgewidth=1,
                    )[0]
                    lines.append(line)
                    labels.append(feature)

            # Features plot styling
            ax2.set_title(
                "Features", fontproperties=times_new_roman_title, y=1.3
            )
            ax2.set_xlabel("Time Step", fontproperties=times_new_roman_label)
            ax2.grid(True, linestyle="--", alpha=0.3, color="gray")
            ax2.set_axisbelow(True)
            ax2.set_ylim(-1.5, 1.5)
            ax2.set_xlim(-1, 49)
            ax2.set_xticks(valid_time_points)
            ax2.set_xticklabels(valid_time_points, fontproperties=times_new_roman_label)

            # Add legend with improved layout
            if lines:
                # Calculate optimal number of columns based on number of features
                num_features = len(lines)
                ncols = min(8, max(4, num_features // 2))  # Between 4 and 8 columns
                
                # Position legend higher above the plot for more space
                ax2.legend(
                    lines,
                    labels,
                    prop=times_new_roman_feature_legend,
                    bbox_to_anchor=(0.5, 1.4),  # Increased y from 1.3 to 1.4
                    loc="upper center",
                    ncol=ncols,
                    frameon=False,
                    columnspacing=1.0,  # Adjust spacing between columns
                )

            # Set consistent styling for both axes
            for ax in [ax1, ax2]:
                ax.tick_params(axis="both", which="major", labelsize=LEGEND_SIZE)
                for tick in ax.get_xticklabels():
                    tick.set_fontproperties(times_new_roman_label)
                for tick in ax.get_yticklabels():
                    tick.set_fontproperties(times_new_roman_legend)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)

            # Adjust positions of subplots for side-by-side layout
            pos1 = ax1.get_position()
            pos2 = ax2.get_position()

            # Make each subplot wider by adjusting position and width
            ax1.set_position(
                [pos1.x0 - 0.08, pos1.y0, pos1.width + 0.1, pos1.height]
            )
            ax2.set_position(
                [pos2.x0 + 0.02, pos2.y0, pos2.width + 0.1, pos2.height]
            )

            # Add more space at the top for the legend
            fig.subplots_adjust(top=0.85)  # Adjust top margin to make room for legend

            save_path = os.path.join(
                sample_dir,
                f"sample_{sample_idx:03d}_temporal_evolution_upto_{end_time:03d}.png",
            )
            print(f"Saving temporal plot to: {save_path}")
            plt.savefig(save_path, bbox_inches="tight", dpi=300)
            plt.close()
