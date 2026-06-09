import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import os
from pathlib import Path
from matplotlib.font_manager import FontProperties


if __name__=='__main__':
    if not os.path.exists("merged_heatmap2"):
        os.makedirs("merged_heatmap2")
    '''
    explainer_zero_list = ['LIME', 'GradSHAP', 'IG', 'DeepLIFT', 'FO', 'AFO',
                           'Dynamask', 'Extrmask', 'ContraLSP', 'TIMING', 'SWING']
    explainer_list = ['FIT', 'WinIT', 'TimeX', 'TimeXPP']
    '''
    original_input = 'output/iclr/LSTM_mimic3o_LIME_0_samples_5_td_1_top_points_50_top_ratio_0.01_use_top_points_True/Original_Input/'
    '''
    explainer_zero_paths = [os.path.join('output', f'LSTM_mimic3o_{exp}_0_samples_5_td_1_top_points_50_top_ratio_0.01_use_top_points_True', f'{exp}_zero') for exp in explainer_zero_list]
    explainer_paths = [os.path.join('output', f'LSTM_mimic3o_{exp}_0_samples_5_td_1_top_points_50_top_ratio_0.01_use_top_points_True', exp) for exp in explainer_list]
    '''
    explainer_zero_paths = [os.path.join('output/iclr', f'LSTM_mimic3o_{exp}_0_samples_5_td_1_top_points_50_top_ratio_0.01_use_top_points_True', f'{exp}_zero') for exp in ['SWING']]

    #final_path_list = [original_input] + explainer_zero_paths[:6] + explainer_paths[:3] + \
    #                  explainer_zero_paths[6:9] + eoxplainer_paths[3:] + explainer_zero_paths[9:]
    font_path = "scripts/Times New Roman.ttf"
    times_new_roman_title = FontProperties(fname=font_path, size=24)
    final_path_list = [original_input] + explainer_zero_paths
    sample_list = os.listdir(final_path_list[0])
    for sample in sample_list:
        fig, axes = plt.subplots(1, 2, figsize=(15, 10))
        image_paths = [os.path.join(p, sample) for p in final_path_list]
        for idx, ax in enumerate(axes.flatten()):
            img = mpimg.imread(image_paths[idx])
            ax.imshow(img)
            ax.axis("off")
            '''
            if idx == 0:
                ax.set_title(f"Input Data", y=-0.10, fontproperties=times_new_roman_title)
            else:
                ax.set_title(f"Feature Attribution",y=-.10,fontproperties=times_new_roman_title)
            '''

        plt.tight_layout(pad=0)

        fig.savefig(os.path.join("merged_heatmap2", sample), dpi=300, bbox_inches="tight")
        plt.close('all')
