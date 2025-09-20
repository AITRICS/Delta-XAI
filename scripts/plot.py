# %%
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import matplotlib as mpl
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap

# Set Computer Modern as the default font
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "mathtext.fontset": "cm",
    "axes.unicode_minus": False
})

fontsize = 36
captionsize = 28
font_path = "Times New Roman.ttf"
times_new_roman_font = FontProperties(fname=font_path, size=fontsize)
times_new_roman_caption_font = FontProperties(fname=font_path, size=captionsize)

mpl.rcParams["figure.dpi"] = 300

# Define data
times = [r'$T_1$', r'$T_2$', r'$T_3$']
sepsis_scores = [10, 90, 70]
features = ['Body\nTemp', 'Pulse', 'Resp.\nRate', 'Blood\nPressure']

# Hypothetical feature values
feature_values = [
    [36.5, 80, 18, '120/80'],
    [39.0, 120, 30, '90/50'],
    [37.5, 95, 22, '100/60']
]

# Define color palette
palette = ["#F24141", "#008001", "#1871DE", "#525252"]

# Conventional attributions at each time
# Ensure sum is 70 across all attributions
attrs_T1 = [1.3, 3.7, 4.1, 1.9]  # Sum = 11
attrs_T2 = [10.5, 14.6, 9.7, 11.1]   # Sum = 42.1
attrs_T3 = [4.4, 2.3, 2.9, 3.5]     # Sum = 16.9
# Total sum = 11.0 + 40.0 + 16.9 = 67.9

# Proposed attribution for all three time points
# Ensure sum is -20 across all attributions
attrs_ours_T1 = [-0.1, -0.3, -0.4, 0]  # Sum = -0.8
attrs_ours_T2 = [0.1, 1.0, 0.1, 0.7]  # Sum = 8.0
attrs_ours_T3 = [-4.4, -8.4, -3.7, -4.6]  # Sum = -6.0
# Total sum = -2.0 + (-12.0) + (-6.0) = -20.0

# Verify sums
assert abs(sum(attrs_T1) + sum(attrs_T2) + sum(attrs_T3) - 70.0) < 0.01, "Sum of conventional attributions should be 70"
assert abs(sum(attrs_ours_T1) + sum(attrs_ours_T2) + sum(attrs_ours_T3) + 20.0) < 0.01, "Sum of proposed attributions should be -20"

# Create a 1x4 layout
fig = plt.figure(figsize=(32, 5))
grid = plt.GridSpec(1, 4, figure=fig, wspace=0.4)

# (a) Input Features
ax_a = fig.add_subplot(grid[0, 0])

# Create a line plot for feature trends
feature_numeric = np.array(feature_values)[:, :3].astype(float)  # Convert first 3 features to numeric

features_one_line = ['Body Temp', 'Pulse', 'Resp. Rate', 'Blood Pressure']

# Plot first 3 features with palette colors
for i in range(3):
    ax_a.plot(times, feature_numeric[:, i], marker='o', color=palette[i], label=features_one_line[i])

# Handle blood pressure as a single feature
# Calculate mean arterial pressure (MAP) as an approximation
# MAP ≈ (Systolic BP + 2 × Diastolic BP) / 3
bp_values = []
for bp in [bp_val for bp_val in np.array(feature_values)[:, 3]]:
    sys, dia = map(int, bp.split('/'))
    map_value = (sys + 2 * dia) / 3  # Mean Arterial Pressure
    bp_values.append(map_value)

# Plot blood pressure as a single feature with the fourth palette color
ax_a.plot(times, bp_values, marker='o', color=palette[3], label='Blood Pressure')

# Apply Times New Roman font to title and labels
ax_a.set_title('(a) Input Features', fontproperties=times_new_roman_font, y=1.05)
ax_a.set_ylabel('Vital Sign', fontproperties=times_new_roman_font)
ax_a.grid(True, linestyle='--', alpha=0.5)

# Create legend
legend = ax_a.legend(
    prop=times_new_roman_caption_font,
    loc='upper left',
    # bbox_to_anchor=(0, 1),
    bbox_transform=ax_a.transAxes,
    frameon=False
)

# Apply Times New Roman font to tick labels
for label in ax_a.get_xticklabels():
    label.set_fontproperties(times_new_roman_caption_font)
for label in ax_a.get_yticklabels():
    label.set_fontproperties(times_new_roman_caption_font)

# (b) Model Predictions
ax_b = fig.add_subplot(grid[0, 1])
# Use a color from the palette for predictions
# ax_b.plot(times, sepsis_scores, marker='o', linestyle='-', color=palette[0], label='Prediction')
ax_b.plot(times[:-1], sepsis_scores[:-1], marker='o', linestyle='-', color=palette[0], label='Prediction')
ax_b.plot(times[-1], sepsis_scores[-1], marker='*', markersize=12, linestyle='-', color=palette[0], label='Current Prediction')
ax_b.set_ylim(0, 100)
ax_b.set_ylabel('Sepsis Probability (%)', fontproperties=times_new_roman_font)
ax_b.grid(True, linestyle='--', alpha=0.5)


ax_b.set_title('(b) Model Predictions', fontproperties=times_new_roman_font, y=1.05)
legend_b = ax_b.legend(
    prop=times_new_roman_caption_font,
    loc='lower right',
    # bbox_to_anchor=(0, 1),
    bbox_transform=ax_b.transAxes,
    frameon=False
)

# Apply Times New Roman font to tick labels
for label in ax_b.get_xticklabels():
    label.set_fontproperties(times_new_roman_caption_font)
for label in ax_b.get_yticklabels():
    label.set_fontproperties(times_new_roman_caption_font)

# (c) SHAP Values at Each Timepoint
ax_c = fig.add_subplot(grid[0, 2])
# Create a tile-based visualization for SHAP values
all_attrs = [attrs_T1, attrs_T2, attrs_T3]
shap_data = np.array(all_attrs).T  # Transpose: Shape: (4, 3) - 4 features, 3 timepoints

# Create a custom colormap based on the palette
custom_cmap = LinearSegmentedColormap.from_list("custom", [palette[2], "white", palette[0]], N=100)

# Create a heatmap/tile visualization with the custom colormap
im = ax_c.imshow(shap_data, cmap=custom_cmap, aspect='auto', vmin=-15.0, vmax=15.0)
# Add text annotations on each tile
for i in range(len(features)):
    for j in range(len(times)):
        text = ax_c.text(j, i, f"{shap_data[i, j]:.1f}",
                        ha="center", va="center", color="black",
                        fontproperties=times_new_roman_caption_font)

# Set labels
ax_c.set_yticks(np.arange(len(features)))
ax_c.set_yticklabels(features, fontproperties=times_new_roman_caption_font)
ax_c.set_xticks(np.arange(len(times)))
ax_c.set_xticklabels(times, fontproperties=times_new_roman_caption_font)
ax_c.set_title('(c) Attributions of Existing XAI', fontproperties=times_new_roman_font, y=1.05)

# Add colorbar
cbar = plt.colorbar(im, ax=ax_c)
# cbar.set_label('SHAP Value', fontproperties=times_new_roman_font)
cbar.ax.tick_params(labelsize=captionsize)
for label in cbar.ax.get_yticklabels():
    label.set_fontproperties(times_new_roman_caption_font)

# (d) SHAP Values for All Features
ax_d = fig.add_subplot(grid[0, 3])

# Define the complete feature list for subplot (d)
# Unify Blood Pressure instead of separate Systolic and Diastolic
features_d = ['Body\nTemp', 'Pulse', 'Resp.\nRate', 'Blood\nPressure']

# Create a matrix with attributions for all features at all time points
# Each row is a feature, each column is a time point
all_attributions = np.zeros((len(features_d), 3))
all_attributions[:, 0] = attrs_ours_T1  # T1 attributions
all_attributions[:, 1] = attrs_ours_T2  # T2 attributions
all_attributions[:, 2] = attrs_ours_T3  # T3 attributions

# Create a heatmap visualization with the same custom colormap
im_d = ax_d.imshow(all_attributions, cmap=custom_cmap, aspect='auto', vmin=-10.0, vmax=10.0)

# Add text annotations on each tile with explicit Times New Roman font
for i in range(len(features_d)):
    for j in range(all_attributions.shape[1]):
        text = ax_d.text(j, i, f"{all_attributions[i, j]:.1f}",
                        ha="center", va="center", color="black",
                        fontproperties=times_new_roman_caption_font)

# Set labels with explicit Times New Roman font
ax_d.set_yticks(np.arange(len(features_d)))
ax_d.set_yticklabels(features_d, fontproperties=times_new_roman_caption_font)
ax_d.set_xticks(np.arange(3))
ax_d.set_xticklabels(times, fontproperties=times_new_roman_caption_font)
ax_d.set_title('(d) Attributions of Ours', fontproperties=times_new_roman_font, y=1.05)

# Add colorbar with explicit Times New Roman font
cbar_d = plt.colorbar(im_d, ax=ax_d)
# cbar_d.set_label('SHAP Value', fontproperties=times_new_roman_font)
cbar_d.ax.tick_params(labelsize=captionsize)
for label in cbar_d.ax.get_yticklabels():
    label.set_fontproperties(times_new_roman_caption_font)

plt.tight_layout()
plt.show()







# %%
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import matplotlib as mpl
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap

# Set Computer Modern as the default font
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "mathtext.fontset": "cm",
    "axes.unicode_minus": False
})

fontsize = 36
captionsize = 28
font_path = "Times New Roman.ttf"
times_new_roman_font = FontProperties(fname=font_path, size=fontsize)
times_new_roman_caption_font = FontProperties(fname=font_path, size=captionsize)

mpl.rcParams["figure.dpi"] = 300

# Define data
times = [r'$T_1$', r'$T_2$', r'$T_3$']
sepsis_scores = [40, 80, 85]
features = ['Body\nTemp', 'Pulse', 'Resp.\nRate', 'Blood\nPressure']

# Hypothetical feature values
feature_values = [
    [37.9, 100, 18, '120/80'],
    [38.3, 50, 30, '80/40'],
    [38.3, 50, 30, '80/40']
]

# Define color palette
palette = ["#F24141", "#008001", "#1871DE", "#525252"]

# Conventional attributions at each time
# Ensure sum is 70 across all attributions
#attrs_T1 = [1.3, 3.7, 4.1, 1.9]  # Sum = 11
#attrs_T2 = [10.5, 14.6, 9.7, 11.1]   # Sum = 42.1
#attrs_T3 = [4.4, 2.3, 2.9, 3.5]     # Sum = 16.9
attrs_T1 = [1.8, 1.4, 1.0, 2.2]  # Sum = 6.4
attrs_T2 = [2.7, 2.1, 1.4, 2.0]   # Sum = 8.2
attrs_T3 = [14.2, 23.7, 12.9, 19.6]     # Sum = 70.4
# Total sum = 79.2

# Proposed attribution for all three time points
# Ensure sum is -20 across all attributions
attrs_ours_T1 = [7.9, 9.6, 11.3, 11.2]  # Sum = 1.8
attrs_ours_T2 = [11.5, 8.3, 12.6, 7.6]  # Sum = -1.0
attrs_ours_T3 = [0.7, 1.3, 2.2, 0.8]  # Sum = 6.2
# Total sum = -2.0 + (-12.0) + (-6.0) = -20.0


# # # Define data
# times = [r'$T_1$', r'$T_2$', r'$T_3$']
# sepsis_scores = [10, 90, 70]
# features = ['Body\nTemp', 'Pulse', 'Resp.\nRate', 'Blood\nPressure']

# # Hypothetical feature values
# feature_values = [
#     [36.5, 80, 18, '120/80'],
#     [39.0, 120, 30, '90/50'],
#     [37.5, 95, 22, '100/60']
# ]

# # Define color palette
# palette = ["#F24141", "#008001", "#1871DE", "#525252"]

# # Conventional attributions at each time
# # Ensure sum is 70 across all attributions
# attrs_T1 = [1.3, 3.7, 4.1, 1.9]  # Sum = 11
# attrs_T2 = [10.5, 14.6, 9.7, 11.1]   # Sum = 42.1
# attrs_T3 = [4.4, 2.3, 2.9, 3.5]     # Sum = 16.9
# # Total sum = 11.0 + 40.0 + 16.9 = 67.9

# # Proposed attribution for all three time points
# # Ensure sum is -20 across all attributions
# attrs_ours_T1 = [-0.1, -0.3, -0.4, 0]  # Sum = -0.8
# attrs_ours_T2 = [0.1, 1.0, 0.1, 0.7]  # Sum = 8.0
# attrs_ours_T3 = [-4.4, -8.4, -3.7, -4.6]  # Sum = -6.0
# # Total sum = -2.0 + (-12.0) + (-6.0) = -20.0

# Verify sums
#assert abs(sum(attrs_T1) + sum(attrs_T2) + sum(attrs_T3) - 70.0) < 0.01, "Sum of conventional attributions should be 70"
#assert abs(sum(attrs_ours_T1) + sum(attrs_ours_T2) + sum(attrs_ours_T3) + 20.0) < 0.01, "Sum of proposed attributions should be -20"

# Create a 1x4 layout
fig = plt.figure(figsize=(32, 5))
grid = plt.GridSpec(1, 4, figure=fig, wspace=0.4)

# (a) Input Features
ax_a = fig.add_subplot(grid[0, 0])

# Create a line plot for feature trends
feature_numeric = np.array(feature_values)[:, :3].astype(float)  # Convert first 3 features to numeric

features_one_line = ['Body Temp', 'Pulse', 'Resp. Rate', 'Blood Pressure']

# Plot first 3 features with palette colors
for i in range(3):
    ax_a.plot(times, feature_numeric[:, i], marker='o', color=palette[i], label=features_one_line[i])

# Handle blood pressure as a single feature
# Calculate mean arterial pressure (MAP) as an approximation
# MAP ≈ (Systolic BP + 2 × Diastolic BP) / 3
bp_values = []
for bp in [bp_val for bp_val in np.array(feature_values)[:, 3]]:
    sys, dia = map(int, bp.split('/'))
    map_value = (sys + 2 * dia) / 3  # Mean Arterial Pressure
    bp_values.append(map_value)

# Plot blood pressure as a single feature with the fourth palette color
ax_a.plot(times, bp_values, marker='o', color=palette[3], label='Blood Pressure')

# Apply Times New Roman font to title and labels
ax_a.set_title('(a) Input Features', fontproperties=times_new_roman_font, y=1.05)
ax_a.set_ylabel('Vital Sign', fontproperties=times_new_roman_font)
ax_a.grid(True, linestyle='--', alpha=0.5)

# Create legend
legend = ax_a.legend(
    prop=times_new_roman_caption_font,
    loc='upper left',
    # bbox_to_anchor=(0, 1),
    bbox_transform=ax_a.transAxes,
    frameon=False
)

# Apply Times New Roman font to tick labels
for label in ax_a.get_xticklabels():
    label.set_fontproperties(times_new_roman_caption_font)
for label in ax_a.get_yticklabels():
    label.set_fontproperties(times_new_roman_caption_font)

# (b) Model Predictions
ax_b = fig.add_subplot(grid[0, 1])
# Use a color from the palette for predictions
ax_b.plot(times, sepsis_scores, marker='', color=palette[0])
ax_b.plot(times[:-1], sepsis_scores[:-1], marker='o', linestyle='-', color=palette[0], label='Prediction')
ax_b.plot(times[-1], sepsis_scores[-1], marker='*', markersize=12, linestyle='-', color=palette[0], label='Current Prediction')
ax_b.set_ylim(0, 100)
ax_b.set_ylabel('Sepsis Probability (%)', fontproperties=times_new_roman_font)
ax_b.grid(True, linestyle='--', alpha=0.5)


ax_b.set_title('(b) Model Predictions', fontproperties=times_new_roman_font, y=1.05)
legend_b = ax_b.legend(
    prop=times_new_roman_caption_font,
    loc='lower right',
    # bbox_to_anchor=(0, 1),
    bbox_transform=ax_b.transAxes,
    frameon=False
)

# Apply Times New Roman font to tick labels
for label in ax_b.get_xticklabels():
    label.set_fontproperties(times_new_roman_caption_font)
for label in ax_b.get_yticklabels():
    label.set_fontproperties(times_new_roman_caption_font)

# (c) SHAP Values at Each Timepoint
ax_c = fig.add_subplot(grid[0, 2])
# Create a tile-based visualization for SHAP values
all_attrs = [attrs_T1, attrs_T2, attrs_T3]
shap_data = np.array(all_attrs).T  # Transpose: Shape: (4, 3) - 4 features, 3 timepoints

# Create a custom colormap based on the palette
custom_cmap = LinearSegmentedColormap.from_list("custom", [palette[2], "white", palette[0]], N=100)

# Create a heatmap/tile visualization with the custom colormap
im = ax_c.imshow(shap_data, cmap=custom_cmap, aspect='auto', vmin=-15.0, vmax=15.0)
# Add text annotations on each tile
for i in range(len(features)):
    for j in range(len(times)):
        text = ax_c.text(j, i, f"{shap_data[i, j]:.1f}",
                        ha="center", va="center", color="black",
                        fontproperties=times_new_roman_caption_font)

# Set labels
ax_c.set_yticks(np.arange(len(features)))
ax_c.set_yticklabels(features, fontproperties=times_new_roman_caption_font)
ax_c.set_xticks(np.arange(len(times)))
ax_c.set_xticklabels(times, fontproperties=times_new_roman_caption_font)
ax_c.set_title('(c) Attributions of Existing XAI', fontproperties=times_new_roman_font, y=1.05)

# Add colorbar
cbar = plt.colorbar(im, ax=ax_c)
# cbar.set_label('SHAP Value', fontproperties=times_new_roman_font)
cbar.ax.tick_params(labelsize=captionsize)
for label in cbar.ax.get_yticklabels():
    label.set_fontproperties(times_new_roman_caption_font)

# (d) SHAP Values for All Features
ax_d = fig.add_subplot(grid[0, 3])

# Define the complete feature list for subplot (d)
# Unify Blood Pressure instead of separate Systolic and Diastolic
features_d = ['Body\nTemp', 'Pulse', 'Resp.\nRate', 'Blood\nPressure']

# Create a matrix with attributions for all features at all time points
# Each row is a feature, each column is a time point
all_attributions = np.zeros((len(features_d), 3))
all_attributions[:, 0] = attrs_ours_T1  # T1 attributions
all_attributions[:, 1] = attrs_ours_T2  # T2 attributions
all_attributions[:, 2] = attrs_ours_T3  # T3 attributions

# Create a heatmap visualization with the same custom colormap
im_d = ax_d.imshow(all_attributions, cmap=custom_cmap, aspect='auto', vmin=-10.0, vmax=10.0)

# Add text annotations on each tile with explicit Times New Roman font
for i in range(len(features_d)):
    for j in range(all_attributions.shape[1]):
        text = ax_d.text(j, i, f"{all_attributions[i, j]:.1f}",
                        ha="center", va="center", color="black",
                        fontproperties=times_new_roman_caption_font)

# Set labels with explicit Times New Roman font
ax_d.set_yticks(np.arange(len(features_d)))
ax_d.set_yticklabels(features_d, fontproperties=times_new_roman_caption_font)
ax_d.set_xticks(np.arange(3))
ax_d.set_xticklabels(times, fontproperties=times_new_roman_caption_font)
ax_d.set_title('(d) Attributions of Ours', fontproperties=times_new_roman_font, y=1.05)

# Add colorbar with explicit Times New Roman font
cbar_d = plt.colorbar(im_d, ax=ax_d)
# cbar_d.set_label('SHAP Value', fontproperties=times_new_roman_font)
cbar_d.ax.tick_params(labelsize=captionsize)
for label in cbar_d.ax.get_yticklabels():
    label.set_fontproperties(times_new_roman_caption_font)

plt.tight_layout()
plt.show()

plt.savefig('sample2.png')

# %%
