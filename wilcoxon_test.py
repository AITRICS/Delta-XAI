import argparse
import pandas as pd
import os
import pdb
from scipy.stats import wilcoxon


def main(args):

    baseline = ['LIME', 'GradSHAP', 'IG', 'DeepLIFT', 'FO', 'AFO', 'FIT', 'WinIT',
                'Dynamask', 'Extrmask', 'ContraLSP', 'TimeX', 'TimeXPP', 'TIMING']
    cv_list = ['cv0.csv', 'cv1.csv', 'cv2.csv', 'cv3.csv', 'cv4.csv']
    target_metric = ["Prediction Difference",
                     "Area Under Prediction Difference",
                     "Macro Prediction Difference",
                     "Area Under Macro Prediction Difference",
                     "Prediction Preservation",
                     "Area Under Prediction Preservation",
                     "Macro Prediction Preservation",
                     "Area Under Macro Prediction Preservation",
                     "Correlation Coefficient in All Importances"]

    target_csv = [pd.read_csv(os.path.join(args.data_dir, 'SWING', x)) for x in cv_list]

    wilcoxon_result = dict()
    wilcoxon_result['baseline'] = baseline
    for b in baseline:
        baseline_csv = [pd.read_csv(os.path.join(args.data_dir, b, x)) for x in cv_list]
        for tm in target_metric:
            target_score = [x[tm].iloc[0] for x in target_csv]
            baseline_score = [x[tm].iloc[0] for x in baseline_csv]
            try:
                _, p_value = wilcoxon(target_score, baseline_score, mode='approx')
            except:
                p_value = 0.0
            wilcoxon_result[tm] = wilcoxon_result.get(tm, [])
            wilcoxon_result[tm].append(p_value)

    df = pd.DataFrame(wilcoxon_result)
    df.to_csv(args.save_csv, index=False)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', '-dd', type=str, default=None)
    parser.add_argument('--save_csv', '-sc', type=str, default=None)
    args = parser.parse_args()

    main(args)
