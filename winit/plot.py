from __future__ import annotations

import os
import gc
import pathlib
from typing import Dict, List
import traceback

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.font_manager import FontProperties

from winit.dataloader import WinITDataset
from winit.utils import aggregate_scores
from winit.explainer.masker import FEATURE_MAP


class BoxPlotter:
    """
    A class for plotting various box plots as plotExampleBox in FIT repo.
    """

    def __init__(self, dataset, plot_path, num_to_plot=20, explainer_name=""):
        self.dataset = dataset
        self.plot_path = plot_path
        self.num_to_plot = num_to_plot
        self.explainer_name = explainer_name
        testset = list(dataset.test_loader.dataset)
        self.x_test = torch.stack([x[0] for x in testset]).cpu().numpy()
        self.y_test = torch.stack([x[1] for x in testset]).cpu().numpy()
        self.mask_test = torch.stack([x[2] for x in testset]).cpu().numpy()
        self.plot_path.mkdir(parents=True, exist_ok=True)

    def plot_combined_visualization(
        self,
        importances: Dict[int, np.ndarray],
        aggregate_method: str,
        x_test: np.ndarray,
        mask_test: np.ndarray,
        delta_test: np.ndarray,
        static_test: np.ndarray,
        new_xs: Dict[int, np.ndarray],
        new_masks: Dict[int, np.ndarray],
        importance_masks: Dict[int, np.ndarray],
        orig_preds: Dict[int, np.ndarray],
        new_preds: Dict[int, np.ndarray],
        y_test: np.ndarray,
        mask_name: str,
    ) -> None:
        """Plot combined visualization for both original and masked data"""
        # Set memory-efficient backend
        plt.switch_backend("Agg")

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
        print(f"{base_path=}")

        for cv, importance_unaggregated in importances.items():
            importance_scores = aggregate_scores(
                importance_unaggregated, aggregate_method
            )

            for i in range(self.num_to_plot):
                try:
                    # Convert tensors to numpy arrays if needed
                    if torch.is_tensor(y_test[i]):
                        label_val = float(y_test[i].cpu().numpy())
                    else:
                        label_val = float(y_test[i])

                    if torch.is_tensor(orig_preds[cv][i]):
                        orig_pred_val = float(orig_preds[cv][i].cpu().numpy())
                    else:
                        orig_pred_val = float(orig_preds[cv][i])

                    if torch.is_tensor(new_preds[cv][i]):
                        new_pred_val = float(new_preds[cv][i].cpu().numpy())
                    else:
                        new_pred_val = float(new_preds[cv][i])

                    # Create figure with 3x2 subplots
                    fig, axes = plt.subplots(3, 2, figsize=(15, 14))

                    # Main title with Times New Roman font
                    title_text = f"Sample {i} (Label: {label_val:.0f}, Original Pred: {orig_pred_val:.3f}, Masked Pred: {new_pred_val:.3f})"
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

                    # Print featurewise values for x_test and mask_test
                    # print("\nFeaturewise x_test values:")
                    # for f in range(x_test[i].shape[0]):  # Iterate over features
                    #     print(f"Feature {f}:", end=" ")
                    #     for t in range(x_test[i].shape[1]):  # Iterate over time steps
                    #         val = x_test[i][f,t]
                    #         if torch.is_tensor(val):
                    #             val = val.item()
                    #         print(f"{val:.3f}", end=" ")
                    #     print()

                    # print("\nFeaturewise mask_test values:")
                    # for f in range(mask_test[i].shape[0]):  # Iterate over features
                    #     print(f"Feature {f}:", end=" ")
                    #     for t in range(mask_test[i].shape[1]):  # Iterate over time steps
                    #         val = mask_test[i][f,t]
                    #         if torch.is_tensor(val):
                    #             val = val.item()
                    #         print(f"{val:.3f}", end=" ")
                    #     print()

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
                            "title": "Feature Importance",
                            "cmap": "Blues",
                            "pos": (2, 0),
                            "symmetric": False,
                        },
                        {
                            "data": (
                                importance_masks[cv][i].cpu().numpy()
                                if torch.is_tensor(importance_masks[cv][i])
                                else importance_masks[cv][i]
                            ),
                            "title": "Removed Point",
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

                        # Set vmin/vmax based on config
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
                        for label in cbar.ax.get_yticklabels():
                            label.set_fontproperties(times_new_roman_label)

                        for spine in ax.spines.values():
                            spine.set_visible(True)
                            spine.set_linewidth(1.5)

                    plt.tight_layout(rect=[0, 0, 1, 0.95])

                    # Create save directory with proper path handling
                    save_dir = (
                        base_path
                        / self.explainer_name
                        / aggregate_method
                        / mask_name
                        / f"cv_{cv}"
                    )
                    save_dir.mkdir(parents=True, exist_ok=True)
                    save_path = save_dir / f"sample_{i}.png"

                    print(f"Saving plot to: {save_path}")  # Debug print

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

    def plot_importances(
        self, importances: Dict[int, np.ndarray], aggregate_method: str
    ) -> None:
        """
        Plot the importance for all cv and save it to files.

        Args:
            importances:
                A dictionary from CV to feature importances.
            aggregate_method:
                The aggregation method for WinIT.
        """
        print(f"{self.num_to_plot=}")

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
    feature_names=None,
    save_dir="plots/attributions",
):
    # Set up fonts
    font_path = "scripts/Times New Roman.ttf"
    TITLE_SIZE = 20
    LABEL_SIZE = 16

    times_new_roman_title = FontProperties(fname=font_path, size=TITLE_SIZE)
    times_new_roman_label = FontProperties(fname=font_path, size=LABEL_SIZE)

    if feature_names is None:
        feature_names = [f"Feature {i}" for i in range(attributions.shape[1])]

    batch_size = attributions.shape[0]
    os.makedirs(save_dir, exist_ok=True)

    # Round all values to 2 decimal places
    attributions = np.round(attributions * 100, 2)
    predictions = np.round(predictions * 100, 2)
    carry_forward_predictions = np.round(carry_forward_predictions * 100, 2)

    # For each sample
    for sample_idx in range(batch_size):
        sample_dir = os.path.join(save_dir, f"sample_{sample_idx}")
        os.makedirs(sample_dir, exist_ok=True)

        # For consecutive timesteps
        for t in range(1, len(predictions)):
            # Calculate total prediction difference
            pred_diff = predictions[t, sample_idx] - predictions[t - 1, sample_idx]

            if pred_diff == 0:
                continue

            # Calculate carry-forward difference
            cf_diff = (
                carry_forward_predictions[t, sample_idx]
                - predictions[t - 1, sample_idx]
            )
            remaining_diff = pred_diff - cf_diff

            # Get feature attributions for current sample
            curr_attrs = attributions[sample_idx, :, t]
            curr_attrs *= remaining_diff / curr_attrs.sum()

            # Prepare data for plotting
            values = np.zeros(len(curr_attrs) + 1)
            values[0] = cf_diff
            values[1:] = curr_attrs
            feature_names_with_cf = ["Effective of Previous Timestamps"] + list(
                feature_names
            )

            # Sort by absolute attribution value
            order = np.argsort(np.abs(values))
            active_mask = np.abs(values[order]) > 0.01
            order = order[active_mask]
            num_features = len(order)

            # Skip plotting if there are no features to show
            if num_features == 0:
                continue

            # Setup plot
            plt.style.use("default")
            row_height = 0.5
            # Set a minimum figure height of 3 and scale based on number of features
            fig_height = num_features * row_height * 1.5
            plt.figure(figsize=(12, fig_height))

            # Plot variables
            base_value = predictions[t - 1, sample_idx]
            rng = range(num_features)
            prev_loc = base_value
            loc = base_value

            # Get figure parameters for text positioning
            fig = plt.gcf()
            ax = plt.gca()
            renderer = fig.canvas.get_renderer()
            bbox = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
            width = bbox.width
            xlen = predictions[t, sample_idx] - base_value
            bbox_to_xscale = xlen / width

            for i, idx in enumerate(order):
                sval = values[idx]
                color = "#D62728" if sval >= 0 else "#0072B2"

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

                # Create arrow instead of rectangle
                # Adjust arrow width and head width based on number of features
                arrow_width = 0.8 if num_features > 1 else 0.4
                head_width = 0.8 if num_features > 1 else 0.4
                head_length = max(
                    min(
                        abs(sval) * (0.15 if num_features > 1 else 0.02),
                        0.5 if num_features > 1 else 0.05,
                    ),
                    0.2 if num_features > 1 else 0.05,
                )  # smaller head length for single feature

                arrow = plt.arrow(
                    loc,  # x start
                    rng[i],  # y start
                    sval,  # dx (length)
                    0,  # dy
                    width=arrow_width,  # arrow width
                    head_width=head_width,  # head width
                    head_length=head_length,  # adjusted head length
                    length_includes_head=True,  # length includes arrow head
                    facecolor=color,
                    edgecolor="none",
                )

                ax.add_patch(arrow)

                # Add value label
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
                rect_bbox = arrow.get_window_extent(renderer=renderer)
                if text_bbox.width > rect_bbox.width:
                    txt_obj.remove()
                    if sval >= 0:
                        plt.text(
                            loc + sval + bbox_to_xscale * 0.1,
                            rng[i],
                            f"{sval:+.2f}",
                            ha="left",
                            va="center",
                            color=color,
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
                            color=color,
                            fontsize=12,
                            fontproperties=times_new_roman_label,
                        )

                # Update locations for next iteration
                prev_loc = loc + sval
                loc += sval

            # Add special connecting line for base value
            plt.plot(
                [base_value, base_value],
                [rng[-1] - 0.4, rng[-1] + 0.4],
                color="gray",
                linestyle="--",
                linewidth=0.5,
                zorder=-1,
            )

            # Customize plot
            plt.gca().set_yticks(range(num_features))
            plt.gca().set_yticklabels(
                [feature_names_with_cf[i] for i in order],
                fontproperties=times_new_roman_label,
            )

            # Set x-axis ticks font
            ax.tick_params(axis="x", labelsize=12)
            for tick in ax.get_xticklabels():
                tick.set_fontproperties(times_new_roman_label)

            # Add reference lines and styling with labels
            # Bottom label for "Previous"
            ax2 = ax.twiny()
            ax2.set_xlim(ax.get_xlim())
            ax2.set_xticks([base_value])
            ax2.set_xticklabels(
                [f"Previous: {base_value:.2f}"], fontproperties=times_new_roman_label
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
            ax3.set_xticks([predictions[t, sample_idx]])
            ax3.set_xticklabels(
                [f"Current: {predictions[t, sample_idx]:.2f}"],
                fontproperties=times_new_roman_label,
            )
            ax3.xaxis.set_ticks_position("top")
            ax3.xaxis.set_label_position("top")
            ax3.tick_params(axis="x", pad=10)
            ax3.spines["right"].set_visible(False)
            ax3.spines["top"].set_visible(False)
            ax3.spines["left"].set_visible(False)
            ax3.spines["bottom"].set_visible(False)

            # Add vertical reference lines
            plt.axvline(
                base_value, 0, 1, color="gray", linestyle="--", linewidth=0.5, zorder=-1
            )
            plt.axvline(
                predictions[t, sample_idx],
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
            mask_numpy = mask_test[i].cpu().numpy() if torch.is_tensor(mask_test) else mask_test[i]
            
            for prev_t in range(t-1, -1, -1):
                if np.sum(mask_numpy[:, prev_t]) > 0:
                    last_observed_time = prev_t
                    break

            # Format title with the last observed time
            title_time = last_observed_time if last_observed_time != -1 else t-1
            plt.title(
                f"MAES: {base_value:.2f} (t{title_time}) → {predictions[t, sample_idx]:.2f} (t{t}) | Difference = {pred_diff:+.2f}",
                fontproperties=times_new_roman_title,
            )

            # Update axis labels with Times New Roman font
            plt.gca().set_yticklabels(
                [feature_names_with_cf[i] for i in order],
                fontproperties=times_new_roman_label,
            )

            # Update bottom label for "Previous"
            ax2.set_xticklabels(
                [f"Previous: {base_value:.2f}"], fontproperties=times_new_roman_label
            )
            ax2.tick_params(axis="x", pad=20)  # Set padding separately

            # Update top label for "Current"
            ax3.set_xticklabels(
                [f"Current: {predictions[t, sample_idx]:.2f}"],
                fontproperties=times_new_roman_label,
            )
            ax3.tick_params(axis="x", pad=10)  # Set padding separately

            plt.tight_layout()

            save_path = os.path.join(sample_dir, f"change_{t-1}_to_{t}.png")
            print(f"Saving plot to: {save_path}")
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
    save_dir="plots/temporal",
):
    # Convert tensors to numpy if needed
    if torch.is_tensor(feature_values):
        feature_values = feature_values.cpu().numpy()
    if torch.is_tensor(predictions):
        predictions = predictions.cpu().numpy()
    if torch.is_tensor(masks):
        masks = masks.cpu().numpy()
    predictions = np.round(predictions * 100, 2)

    # Set up fonts with increased sizes
    font_path = "scripts/Times New Roman.ttf"
    TITLE_SIZE = 20
    LEGEND_SIZE = 16
    LABEL_SIZE = 14

    times_new_roman_title = FontProperties(fname=font_path, size=TITLE_SIZE)
    times_new_roman_legend = FontProperties(fname=font_path, size=LEGEND_SIZE)
    times_new_roman_label = FontProperties(fname=font_path, size=LABEL_SIZE)

    # Define feature groups
    vital_signs = feature_names[:6]
    clinical_scores = feature_names[6:12]
    lab_values = feature_names[12:]

    # Single unified color palette for all feature groups
    base_colors = [
        "#000000",  # Black
        "#D62728",  # Red
        "#1F77B4",  # Blue
        "#2CA02C",  # Green
        "#FF7F0E",  # Orange
        "#9467BD",  # Purple
    ]

    # Use the same colors for all groups
    color_palettes = {
        "vital_signs": base_colors,
        "clinical_scores": base_colors,
        "lab_values": base_colors
    }

    # MAES plot color - using a distinctive color not used in other plots
    MAES_COLOR = "#1F4D78"  # Navy blue for MAES plot

    os.makedirs(save_dir, exist_ok=True)
    fixed_time_points = np.arange(49)  # 0 to 48

    # For each sample
    for sample_idx in range(feature_values.shape[0]):
        sample_dir = os.path.join(save_dir, f"sample_{sample_idx}")
        os.makedirs(sample_dir, exist_ok=True)

        # Create figure with 2x2 subplots
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 16))
        time_points = np.arange(feature_values.shape[2])

        # Track which timesteps have any observed features
        valid_timesteps = np.zeros(len(time_points), dtype=bool)

        # Plot each group
        for group_idx, (ax, group, title, palette_key) in enumerate([
            (ax1, vital_signs, "Vital Signs", "vital_signs"),
            (ax2, clinical_scores, "Clinical Scores", "clinical_scores"),
            (ax3, lab_values, "Laboratory Values", "lab_values"),
        ]):
            feature_colors = color_palettes[palette_key]

            for feat_idx, feature in enumerate(group):
                feat_idx_data = FEATURE_MAP[feature]
                feature_data = feature_values[sample_idx, feat_idx_data, :]
                mask_data = masks[sample_idx, feat_idx_data, :]
                
                # Update valid timesteps tracking
                valid_timesteps = valid_timesteps | (mask_data > 0)
                
                # Only plot points where mask is 1
                masked_time_points = time_points[mask_data > 0]
                masked_feature_data = feature_data[mask_data > 0]
                
                if len(masked_time_points) > 0:
                    ax.plot(
                        masked_time_points,
                        masked_feature_data,
                        label=feature,
                        marker="o",
                        markersize=6,
                        linewidth=2,
                        color=feature_colors[feat_idx],
                        markeredgecolor='white',
                        markeredgewidth=1,
                        zorder=len(group)-feat_idx,
                    )

            # Set y-axis limits for features [-0.1, 1.1]
            ax.set_ylim(-0.1, 1.1)
            
            # Set fixed x-axis limits and ticks
            ax.set_xlim(-1, 49)  # Slightly wider than data range for padding
            ax.set_xticks(fixed_time_points)
            ax.set_xticklabels(fixed_time_points, 
                              fontproperties=times_new_roman_label,
                              rotation=90)
            
            ax.set_xlabel("Timestep", fontproperties=times_new_roman_label)
            ax.grid(True, linestyle="--", alpha=0.3, color='gray')
            ax.set_axisbelow(True)
            
            # Legend with increased font size and reduced spacing
            legend = ax.legend(
                prop=times_new_roman_legend,
                bbox_to_anchor=(0, 1.02, 1, 0.02),
                loc="lower left",
                mode="expand",
                ncol=3,
                frameon=False
            )

            # Set y-axis label size
            ax.tick_params(axis='y', labelsize=LEGEND_SIZE)
            for tick in ax.get_yticklabels():
                tick.set_fontproperties(times_new_roman_legend)

        # Plot predictions only where features are observed
        pred_data = predictions[:, sample_idx]
        valid_time_points = time_points[valid_timesteps]
        valid_pred_data = pred_data[valid_timesteps]

        if len(valid_time_points) > 0:
            ax4.plot(
                valid_time_points,
                valid_pred_data,
                color=MAES_COLOR,
                linewidth=2,
                marker="o",
                markersize=6,
                markeredgecolor='white',
                markeredgewidth=1,
                zorder=2,
                label="MAES"
            )

        # Align MAES title with other plots' legends
        ax4.set_title("MAES", fontproperties=times_new_roman_title, pad=40)
        ax4.set_xlabel("Timestep", fontproperties=times_new_roman_label)
        ax4.grid(True, linestyle="--", alpha=0.3, color='gray')
        ax4.set_axisbelow(True)

        # Set y-axis limits for MAES
        ax4.set_ylim(0, 100)
        
        # Set fixed x-axis limits and ticks for MAES plot
        ax4.set_xlim(-1, 49)
        ax4.set_xticks(fixed_time_points)
        ax4.set_xticklabels(fixed_time_points, 
                           fontproperties=times_new_roman_label,
                           rotation=90)

        # Set y-axis label size for MAES plot
        ax4.tick_params(axis='y', labelsize=LEGEND_SIZE)
        for tick in ax4.get_yticklabels():
            tick.set_fontproperties(times_new_roman_legend)

        # Set consistent styling for all axes
        for ax in [ax1, ax2, ax3, ax4]:
            ax.tick_params(axis='x', labelsize=LABEL_SIZE)
            for tick in ax.get_xticklabels():
                tick.set_fontproperties(times_new_roman_label)
            
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

        plt.tight_layout()

        save_path = os.path.join(sample_dir, "temporal_evolution.png")
        print(f"Saving temporal plot to: {save_path}")
        plt.savefig(save_path, bbox_inches="tight", dpi=300)
        plt.close()