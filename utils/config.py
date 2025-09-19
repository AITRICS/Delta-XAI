from __future__ import annotations

import argparse
import warnings
warnings.filterwarnings(action="ignore")

# FEATURE_MAP = { # VitalCare
#     "PULSE": 0,
#     "RESP": 1,
#     "SBP": 2,
#     "DBP": 3,
#     "TEMP": 4,
#     "SpO2": 5,
#     "GCS": 6,
#     "BILIRUBIN": 7,
#     "LACTATE": 8,
#     "CREATININE": 9,
#     "PLATELET": 10,
#     "APH": 11,
#     "SODIUM": 12,
#     "POTASSIUM": 13,
#     "HEMATOCRIT": 14,
#     "WBC": 15,
#     "HCO3": 16,
#     "CRP": 17,
# }


#FEATURE_MAP = { # MIMIC-III
#        "Height": 0,
#        "Hours": 1,
#        "DBP": 2,
#        "FiO2": 3,
#        "Glucose": 4,
#        "HR": 5,
#        "MBP": 6,
#        "SpO2": 7,
#        "RR": 8,
#        "SBP": 9,
#        "Temp": 10,
#        "Weight": 11,
#        "pH": 12,
#        "Cap. Refill": 13,
#        "GCS-E0": 14,
#        "GCS-E1": 15,
#        "GCS-E2": 16,
#        "GCS-E3": 17,
#        "GCS-M0": 18,
#        "GCS-M1": 19,
#        "GCS-M2": 20,
#        "GCS-M3": 21,
#        "GCS-M4": 22,
#        "GCS-M5": 23,
#        "GCS-T0": 24,
#        "GCS-T1": 25,
#        "GCS-T2": 26,
#        "GCS-T3": 27,
#        "GCS-T4": 28,
#        "GCS-T5": 29,
#        "GCS-T6": 30,
#        "GCS-T7": 31,
#        "GCS-T8": 32,
#        "GCS-T9": 33,
#        "GCS-T10": 34,
#        "GCS-T11": 35,
#        "GCS-T12": 36,
#        "GCS-V0": 37,
#        "GCS-V1": 38,
#        "GCS-V2": 39,
#        "GCS-V3": 40,
#        "GCS-V4": 41
#}

#FEATURE_MAP = {
#    "Height": 0,
#    "Hours": 1,
#    "Diastolic Blood Pressure": 2,
#    "Fraction Inspired Oxygen": 3,
#    "Glucose": 4,
#    "Heart Rate": 5,
#    "Mean Arterial Pressure": 6,
#    "Oxygen Saturation": 7,
#    "Respiratory Rate": 8,
#    "Systolic Blood Pressure": 9,
#    "Temperature": 10,
#    "Weight": 11,
#    "pH": 12,
#    "Capillary Refill Rate": 13,
#    "GCS Eye Opening 0": 14,
#    "GCS Eye Opening 1": 15,
#    "GCS Eye Opening 2": 16,
#    "GCS Eye Opening 3": 17,
#    "GCS Motor Response 0": 18,
#    "GCS Motor Response 1": 19,
#    "GCS Motor Response 2": 20,
#    "GCS Motor Response 3": 21,
#    "GCS Motor Response 4": 22,
#    "GCS Motor Response 5": 23,
#    "GCS Total 0": 24,
#    "GCS Total 1": 25,
#    "GCS Total 2": 26,
#    "GCS Total 3": 27,
#    "GCS Total 4": 28,
#    "GCS Total 5": 29,
#    "GCS Total 6": 30,
#    "GCS Total 7": 31,
#    "GCS Total 8": 32,
#    "GCS Total 9": 33,
#    "GCS Total 10": 34,
#    "GCS Total 11": 35,
#    "GCS Total 12": 36,
#    "GCS Verbal Response 0": 37,
#    "GCS Verbal Response 1": 38,
#    "GCS Verbal Response 2": 39,
#    "GCS Verbal Response 3": 40,
#    "GCS Verbal Response 4": 41,
#}

FEATURE_MAP = { # PhysioNet 2019
     "Gender": 0,
     "Unit1": 1,
     "Unit2": 2,
     "Age": 3,
     "HospAdmTime": 4,
     "Hours": 5,
     "HR": 6,
     "SpO2": 7,
     "Temp": 8,
     "SBP": 9,
     "MAP": 10,
     "DBP": 11,
     "RR": 12,
     "EtCO2": 13,
     "BE": 14,
     "HCO3": 15,
     "FiO2": 16,
     "pH": 17,
     "PaCO2": 18,
     "SaO2": 19,
     "AST": 20,
     "BUN": 21,
     "AlkPhos": 22,
     "Ca": 23,
     "Cl": 24,
     "Cr": 25,
     "BiliD": 26,
     "Glucose": 27,
     "Lactate": 28,
     "Mg": 29,
     "Phos": 30,
     "K": 31,
     "BiliT": 32,
     "TropI": 33,
     "Hct": 34,
     "Hgb": 35,
     "PTT": 36,
     "WBC": 37,
     "Fib": 38,
     "Plt": 39
}

FEATURE_NAMES = {
     "Patient Gender": 0,
     "Hospital Unit Type 1": 1,
     "Hospital Unit Type 2": 2,
     "Patient Age": 3,
     "Hospital Admission Time": 4,
     "Hours Since Admission": 5,
     "Heart Rate": 6,
     "Oxygen Saturation": 7,
     "Body Temperature": 8,
     "Systolic Blood Pressure": 9,
     "Mean Arterial Pressure": 10,
     "Diastolic Blood Pressure": 11,
     "Respiratory Rate": 12,
     "End-tidal CO2": 13,
     "Base Excess": 14,
     "Bicarbonate": 15,
     "Fraction of Inspired O2": 16,
     "Blood pH": 17,
     "Partial Pressure CO2": 18,
     "Arterial O2 Saturation": 19,
     "Aspartate Aminotransferase": 20,
     "Blood Urea Nitrogen": 21,
     "Alkaline Phosphatase": 22,
     "Calcium": 23,
     "Chloride": 24,
     "Creatinine": 25,
     "Direct Bilirubin": 26,
     "Blood Glucose": 27,
     "Blood Lactate": 28,
     "Magnesium": 29,
     "Phosphate": 30,
     "Potassium": 31,
     "Total Bilirubin": 32,
     "Troponin I": 33,
     "Hematocrit": 34,
     "Hemoglobin": 35,
     "Partial Thromboplastin Time": 36,
     "White Blood Cell Count": 37,
     "Fibrinogen": 38,
     "Platelet Count": 39
}

FEATURE_RANGE = {
    "PULSE": (0, 300),
    "RESP": (0, 120),
    "SBP": (0, 300),
    "DBP": (0, 300),
    "TEMP": (25, 50),
    "SpO2": (0, 100),  # Changed from SPO2 to SpO2
    "GCS": (3, 15),
    "BILIRUBIN": (0, 75),
    "LACTATE": (0, 20),
    "CREATININE": (0, 20),
    "PLATELET": (0, 1000),
    "APH": (0, 14),  # Changed from PH to APH
    "SODIUM": (0, 500),
    "POTASSIUM": (0, 15),
    "HEMATOCRIT": (0, 100),
    "WBC": (0, 100),
    "HCO3": (0, 100),
    "CRP": (0, 900),
}

# Normalize the normal values using feature ranges
NORMAL_VALUE = {
    feature: (value - FEATURE_RANGE[feature][0])
    / (FEATURE_RANGE[feature][1] - FEATURE_RANGE[feature][0])
    for feature, value in {
        "PULSE": 80,  # Median of 60-100 bpm
        "RESP": 16,  # Median of 12-20 breaths/min
        "SBP": 105,  # Median of 90-120 mmHg
        "DBP": 70,  # Median of 60-80 mmHg
        "TEMP": 37,  # Median of 36.5-37.5°C
        "SpO2": 100.0,
        "GCS": 15,
        "BILIRUBIN": 0.6,
        "LACTATE": 0.7,
        "CREATININE": 0.8,
        "PLATELET": 300,
        "APH": 7.4,
        "SODIUM": 140,
        "POTASSIUM": 4.2,
        "HEMATOCRIT": 45,
        "WBC": 7,
        "HCO3": 24,
        "CRP": 1.5,
    }.items()
}

# Mean and standard deviation for MIMIC-III features (for unnormalization)
FEATURE_MEAN = {
    "Height": 169.205709,
    "Hours": 130.768304,
    "Capillary Refill Rate": 0.147333,
    "Diastolic Blood Pressure": 61.089489,
    "Fraction Inspired Oxygen": 0.502612,
    "Glascow Coma Scale Eye Opening": 3.441144,
    "Glascow Coma Scale Motor Response": 5.312734,
    "Glascow Coma Scale Total": 9.706133,
    "Glascow Coma Scale Verbal Response": 3.143159,
    "Glucose": 137.852357,
    "Heart Rate": 85.581663,
    "Mean Arterial Pressure": 79.419124,
    "Oxygen Saturation": 96.740761,
    "Respiratory Rate": 19.819856,
    "Systolic Blood Pressure": 122.518329,
    "Temperature": 36.942249,
    "Weight": 84.240189,
    "pH": 7.143808,
}

FEATURE_STD = {
    "Height": 11.948060,
    "Hours": 196.464241,
    "Capillary Refill Rate": 0.354437,
    "Diastolic Blood Pressure": 14.652923,
    "Fraction Inspired Oxygen": 0.167981,
    "Glascow Coma Scale Eye Opening": 0.918765,
    "Glascow Coma Scale Motor Response": 1.403024,
    "Glascow Coma Scale Total": 3.745524,
    "Glascow Coma Scale Verbal Response": 1.909381,
    "Glucose": 51.831027,
    "Heart Rate": 17.527301,
    "Mean Arterial Pressure": 15.729320,
    "Oxygen Saturation": 4.820498,
    "Respiratory Rate": 6.204572,
    "Systolic Blood Pressure": 22.909507,
    "Temperature": 0.777391,
    "Weight": 24.830271,
    "pH": 0.707209,
}

# Map feature indices to their names for easier lookup
FEATURE_INDEX_TO_NAME = {v: k for k, v in FEATURE_MAP.items()}


def get_args():
    parser = argparse.ArgumentParser()

    # basic
    parser.add_argument("--train", action="store_true", help="Run model training")
    parser.add_argument("--traingen", action="store_true", help="Run generator training")
    parser.add_argument("--skipexplain", action="store_true", help="skip explanation generation")
    parser.add_argument("--eval", action="store_true", help="run feature importance evalation")
    parser.add_argument("--device", type=str, default="cuda", help="Device to run the model on")
    parser.add_argument("--data", type=str, default="spike", help="Dataset")
    parser.add_argument("--time_difference", type=int, default=1, help="Time difference to explain")
    parser.add_argument("--num_samples_per_instance", type=int, default=5, help="Number of timesteps per sample")
    parser.add_argument("--cv", nargs="+", type=int, default=[0, 1, 2, 3, 4], help="CV to run")
    parser.add_argument("--modeltype", type=str, default="gru", help="model architecture type for base model")
    parser.add_argument("--numensemble", type=int, default=1, help="Number of ensemble models")
    parser.add_argument("--explainer", nargs="+", type=str, default=["winit"], help="Explainer model")
    parser.add_argument("--testbs", type=int, default=1024, help="test batch size")

    # evaluation
    parser.add_argument("--use_top_points", type=eval, default=True, help="Use top points or top ratio")
    parser.add_argument("--top_points", type=int, default=50, help="Number of points to mask")
    parser.add_argument("--top_ratio", type=float, default=0.01, help="Ratio to mask per time series")
    parser.add_argument("--substitution", type=str, default="carry_forward", choices=["zero", "mean", "carry_forward"], help="Substitution strategy")

    # visualization
    parser.add_argument("--vis", type=eval, default=False, help="Visualize explanations")
    parser.add_argument("--vis_dir", type=str, default="plots", help="Visualize explanations")
    parser.add_argument("--num_vis", type=int, default=10, help="Number of samples to visualize")

    # seed
    parser.add_argument("--dataseed", type=int, default=1234, help="random state for data split")
    parser.add_argument("--explainerseed", type=int, default=2345, help="random state for explainer")
    parser.add_argument("--maskseed", type=int, default=43814, help="Seed for tie breaker on importance scores.")

    # logging
    parser.add_argument("--datapath", type=str, default=None, help="path to data")
    parser.add_argument("--ckptpath", type=str, default="./ckpt/", help="path to model and generator files")
    parser.add_argument("--outpath", type=str, default="./output/", help="path to output files")
    parser.add_argument("--resultfile", type=str, default="results.csv", help="result csv file name")
    parser.add_argument("--logfile", type=str, default="log.txt", help="log file name")

    # FIT/WinIT
    parser.add_argument("--joint", action="store_true", help="use joint generator")
    parser.add_argument("--conditional", action="store_true", help="use conditional generator")
    parser.add_argument("--window", nargs="+", type=int, default=[10], help="WinIT window size")
    parser.add_argument("--winitmetric", type=str, nargs="+", choices=["kl", "js", "pd"], default=["pd"], help="WinIT metrics for divergence of distributions")
    parser.add_argument("--usedatadist", action="store_true", help="Use samples from data distribution instead of generator to generate masked features in WinIT")
    parser.add_argument("--samples", type=int, default=-1, help="Number of samples in generating masked features in WinIT")

    # Dynamask
    parser.add_argument("--area", type=float, nargs="+", default=None, help="Dynamask Area")
    parser.add_argument("--blurtype", type=str, choices=["gaussian", "fadema"], default=None, help="Dynamask blur type")
    parser.add_argument("--deletion", type=bool, default=None, help="Run Dynamask in deletion mode")
    parser.add_argument("--sizereg", type=int, default=None, help="Dynamask size regulator param")
    parser.add_argument("--timereg", type=int, default=None, help="Dynamask time regulator param")
    parser.add_argument("--loss", type=str, choices=["logloss", "ce"], default=None, help="Dynamask loss type")
    parser.add_argument("--epoch", type=int, default=200, help="Dynamask Epochs")

    # TimeX
    parser.add_argument("--pret_ckpt_path", type=str, default="./ckpt/", help="Checkpoint path for pretrained model encoder_main and encoder_t")
    parser.add_argument("--ckpt_save_path", type=str, default="./ckpt/", help="Checkpoint path for pretrained model encoder_main and encoder_t")
    parser.add_argument("--n_prototypes", type=int, default=50, help="Number of clustering centroid")
    parser.add_argument("--gsat_r", type=float, default=0.5, help="Default R term")
    parser.add_argument("--gsat_weight", type=float, default=1.0, help="Default weight on gsat loss")
    parser.add_argument("--connect_weight", type=float, default=2.0, help="Default weight on connect loss")
    parser.add_argument("--archtype", type=str, default="LSTM", help="Default Model for encoder_main and encoder_t")

    # TIMING
    parser.add_argument("--num_segments", type=int, default=50, help="Number of segments")
    parser.add_argument("--max_seg_len", type=int, default=None, help="max segments length")
    parser.add_argument("--min_seg_len", type=int, default=10, help="min segments lengt")

    # SWING
    parser.add_argument("--swing_overall_path", type=str, default="dual", help="swing overall path") # near, far, dual
    parser.add_argument("--swing_path", type=str, default="dual", help="swing path") # linear, old, new, dual
    parser.add_argument("--swing_baseline", type=str, default="carry_forward", help="swing baseline") # zero, carry_forward
    parser.add_argument("--swing_n_samples", type=int, default=50, help="Number of points") # 10, 20, 50, 100
    parser.add_argument("--swing_td", type=int, default=1, help="Number of time steps") # 1, 5, 10

    # check OOD
    parser.add_argument("--ood", action="store_true", help="Run OOD check")
    parser.add_argument("--trainood", action="store_true", help="Run OOD training")
    return parser.parse_args()
