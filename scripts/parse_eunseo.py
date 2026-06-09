# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib.font_manager import FontProperties

# Font settings
fontsize = 24
captionsize = 16
font_path = "Times New Roman.ttf"
times_new_roman_font = FontProperties(fname=font_path, size=fontsize)
times_new_roman_caption_font = FontProperties(fname=font_path, size=captionsize)

# High DPI for better quality
mpl.rcParams["figure.dpi"] = 300

# Data from provided CSV-like format
methods = ["LIME", "GradSHAP", "IG", "DeepLIFT", "FO", "AFO", "FIT", "WinIT", "Dynamsk", "Extrmask", "ContraLSP", "TimeX", "TimeXPP", "TIMING", "SWING"]

elapsed_time = np.array([
    1.31, 
    0.184501845,
    0.0849617672,
    0.1068376068,
    1.66,
    1.78,
    1.9,
    0.6802721088,
    29.5,
    65.33,
    3.83,
    0.006671114076,
    0.006801795674,
    0.09920634921,
    0.3460207612]) * 30973 // 2

area_under_prediction_difference  = np.array([
1.72,
9.05,
9.10,
9.42,
9.92,
9.30,
2.70,
12.25,
7.56,
10.47,
8.69,
11.45,
7.00,
9.71,
16.23,
])

# Convert elapsed time to log scale
log_elapsed_time = np.log10(elapsed_time)

# Define colors
colors = ['#1871DE'] * (len(methods) - 1) + ['#A020F0']  # TIMING is purple, others are blue

# Plot settings
plt.figure(figsize=(7, 7))  # Make the figure square
for i, method in enumerate(methods):
    plt.scatter(log_elapsed_time[i], area_under_prediction_difference[i], marker='o', s=150, color=colors[i], edgecolors='black', zorder=5)
    # 점 옆에 이름
    plt.annotate(method, (log_elapsed_time[i], area_under_prediction_difference[i]), fontproperties=times_new_roman_caption_font, fontsize=12, xytext=(5,5), textcoords='offset points')

# Label
plt.xlabel("Elapsed Real Time (sec/sample)", fontproperties=times_new_roman_font)
plt.ylabel("Area Under Prediction Difference", fontproperties=times_new_roman_font)

# x axis
tick_locs_x = [1, 2, 3, 4, 5, 6]
plt.xticks(tick_locs_x, [f"{t}" for t in tick_locs_x], fontsize=fontsize, fontproperties=times_new_roman_font)

# y axisAF
tick_locs_y = [0, 5, 10, 15, 20]
plt.yticks(tick_locs_y, [f"{t}" for t in tick_locs_y], fontsize=fontsize, fontproperties=times_new_roman_font)

# grid
plt.grid(axis='both', color='gray', linestyle='dotted', linewidth=0.5)

# Increase border thickness of the plot
plt.gca().spines['top'].set_linewidth(2)
plt.gca().spines['right'].set_linewidth(2)
plt.gca().spines['left'].set_linewidth(2)
plt.gca().spines['bottom'].set_linewidth(2)

# plt.title("Elapsed Real Time vs. Area Under Prediction Difference for XAI Methods", fontproperties=times_new_roman_font)
plt.tight_layout()
plt.show()


# %% Figure 2
# from adjustText import adjust_text
import matplotlib.pyplot as plt
import numpy as np
import matplotlib as mpl
from matplotlib.font_manager import FontProperties


# Font settings
fontsize = 24
captionsize = 12
font_path = "Times New Roman.ttf"
times_new_roman_font = FontProperties(fname=font_path, size=fontsize)
times_new_roman_caption_font = FontProperties(fname=font_path, size=captionsize)

# Data
methods = ["LIME", "GradSHAP", "IG", "DeepLIFT", "FO", "AFO", "FIT", "WinIT", "Dynamsk", "Extrmask", "ContraLSP", "TimeX", "TimeXPP", "TIMING", "SWING"]
peak_memory = np.array([
    374, 438, 448, 438, 392, 392, 522, 449, 438, 442, 440, 376, 380, 448, 448])
area_under_prediction_difference = np.array([
1.72,
9.05,
9.10,
9.42,
9.92,
9.30,
2.70,
12.25,
7.56,
10.47,
8.69,
11.45,
7.00,
9.71,
16.23,
])

# Color
colors = ['#1871DE'] * (len(methods) - 1) + ['#A020F0']

# Label
plt.figure(figsize=(7, 7))
texts = []
for i, method in enumerate(methods):
    plt.scatter(peak_memory[i], area_under_prediction_difference[i], marker='o', s=150, color=colors[i], edgecolors='black', zorder=5)

    # # Label position
    txt = plt.text(peak_memory[i] + 1, area_under_prediction_difference[i] + 0.3,
                   f"{method} ({peak_memory[i]:.0f}, {area_under_prediction_difference[i]:.2f})",
                   fontproperties=times_new_roman_caption_font, fontsize=12)
    texts.append(txt)

# adjust_text(texts, expand_text=(1.2, 1.2), expand_points=(1.5, 1.5),
            # arrowprops=dict(arrowstyle='-', color='gray', lw=0.5))

# Label
plt.xlabel("Peak Memory (MB/sample)", fontproperties=times_new_roman_font)
plt.ylabel("Area Under Prediction Difference", fontproperties=times_new_roman_font)

# x axis
plt.xlim(350, 550)
plt.xticks([350, 400, 450, 500, 550], fontsize=fontsize, fontproperties=times_new_roman_font)

# y axis
plt.yticks([0, 5, 10, 15, 20], fontsize=fontsize, fontproperties=times_new_roman_font)

# Grid
plt.grid(which='major', axis='both', color='gray', linestyle='dotted', linewidth=0.5)

# border 두께
ax = plt.gca()
for spine in ax.spines.values():
    spine.set_linewidth(2)

plt.tight_layout()
plt.show()


# %%
# hyperparameter sensitivity
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

# font
plt.rcParams['mathtext.fontset'] = 'cm'

# Data
n_samples_list = np.array(['10', '20', '30', '50', '100'])
n_samples_acc_list = np.array([32.64, 32.67, 32.68, 32.69, 32.68])

# Font setup (update font_path to your local .ttf location)
font_path = "Times New Roman.ttf"
title_font = FontProperties(fname=font_path, size=24)
tick_font = FontProperties(fname=font_path, size=24)

plt.figure(figsize=(7, 7), dpi=300)
plt.plot(n_samples_list, n_samples_acc_list, marker='o', markersize=10, color='#1871DE', linestyle='-', linewidth=5)

plt.axhline(y=26.21, color='gray', linestyle='--', linewidth=3)

# X-axis
plt.xticks(n_samples_list, fontproperties=tick_font)
plt.xlabel(r"$n_{\mathrm{samples}}$", fontproperties=title_font)

# Y-axis
plt.yticks([25, 27.5, 30, 32.5, 35], fontproperties=tick_font)
plt.ylabel("Area Under Prediction Difference", fontproperties=title_font)

# Grid and borders
ax = plt.gca()
ax.grid(which='major', color='gray', linestyle='dotted', linewidth=0.5)
for spine in ax.spines.values():
    spine.set_linewidth(2)

plt.tight_layout()
plt.show()

# %%
from adjustText import adjust_text
import matplotlib.pyplot as plt
import numpy as np
import matplotlib as mpl
from matplotlib.font_manager import FontProperties


# Font settings
fontsize = 24
captionsize = 12
font_path = "./Times New Roman.ttf"
times_new_roman_font = FontProperties(fname=font_path, size=fontsize)
times_new_roman_caption_font = FontProperties(fname=font_path, size=captionsize)

# Data
methods = ["LIME", "GradSHAP", "IG", "DeepLIFT", "FO", "AFO", "FIT", "WinIT", "Dynamsk", "Extrmask", "ContraLSP", "TimeX", "TimeXPP", "TIMING", "SWING"]
peak_memory = np.array([374, 438, 448, 438, 392, 392, 522, 449, 438, 442, 440, 376, 380, 448, 448])
area_under_prediction_difference = np.array([1.62, 8.78, 8.75, 9.13, 9.59, 9.07, 2.58, 11.77, 7.85, 0.04, 8.73, 1.55, 1.65, 9.44, 19.60])

# Color
colors = ['#1871DE'] * (len(methods) - 1) + ['#A020F0']

# Label
plt.figure(figsize=(7, 7))
texts = []
for i, method in enumerate(methods):
    plt.scatter(peak_memory[i], area_under_prediction_difference[i], marker='o', s=150, color=colors[i], edgecolors='black', zorder=5)

    # Label position
    txt = plt.text(peak_memory[i] + 1, area_under_prediction_difference[i] + 0.3,
                   f"{method} ({peak_memory[i]:.0f}, {area_under_prediction_difference[i]:.2f})",
                   fontproperties=times_new_roman_caption_font, fontsize=12)
    texts.append(txt)

adjust_text(texts, expand_text=(1.2, 1.2), expand_points=(1.5, 1.5),
            arrowprops=dict(arrowstyle='-', color='gray', lw=0.5))

# Label
plt.xlabel("Peak Memory (MB/sample)", fontproperties=times_new_roman_font)
plt.ylabel("Area Under Prediction Difference", fontproperties=times_new_roman_font)

# x axis
plt.xlim(350, 550)
plt.xticks([350, 400, 450, 500, 550], fontsize=fontsize, fontproperties=times_new_roman_font)

# y axis
plt.yticks([0, 5, 10, 15, 20], fontsize=fontsize, fontproperties=times_new_roman_font)

# Grid
plt.grid(which='major', axis='both', color='gray', linestyle='dotted', linewidth=0.5)

# border 두께
ax = plt.gca()
for spine in ax.spines.values():
    spine.set_linewidth(2)

plt.tight_layout()
plt.show()
# %%
