# -------------------------
# Defining valid ranges for each feature
# -------------------------
FEATURE_RANGE = {
    'PULSE': (0, 300),
    'RESP': (0, 120),
    'SBP': (0, 300),
    'DBP': (0, 300),
    'TEMP': (25, 50),
    'SpO2': (0, 100),
    'GCS': (3, 15),
    'BILIRUBIN': (0, 75),
    'LACTATE': (0, 20),
    'CREATININE': (0, 20),
    'PLATELET': (0, 1000),
    'APH': (0, 14),
    'SODIUM': (0, 500),
    'POTASSIUM': (0, 15),
    'HEMATOCRIT': (0, 100),
    'WBC': (0, 100),
    'HCO3': (0, 100),
    'CRP':(0, 90)
}

# -------------------------
# Feature grouping for visulatization
# -------------------------
PLOT_FEATURES = {
    'vital': {
        'PULSE': "PULSE", 
        'RESP': "RESP", 
        'SBP': 'SBP', 
        'DBP': 'DBP', 
        'TEMP': 'TEMP', 
        'SpO2': 'SpO2'
    },
    'lab1': {
        'GCS': 'GCS', 
        'BILIRUBIN': 'BILIRUBIN', 
        'LACTATE': 'LACTATE', 
        'CREATININE': 'CREATININE', 
        'PLATELET': 'PLATELET', 
        'APH': 'APH'
    },
    'lab2': {
        'SODIUM': 'SODIUM', 
        'POTASSIUM': 'POTASSIUM', 
        'HEMATOCRIT': 'HEMATOCRIT', 
        'WBC': 'WBC', 
        'HCO3': 'HCO3', 
        'CRP': 'CRP'
    }
}

# -------------------------
# TimeSHAP parameters
# -------------------------
PRUNING_DICT = {'tol': 0.025}

EVENT_DICT = {'rs': 42, 'nsamples': 32000}

FEATURE_DICT = {
    'rs': 42, 
    'nsamples': 32000, 
    'feature_names': list(FEATURE_RANGE.keys()), 
    'plot_features': None
}

CELL_DICT = {
    'rs': 42, 
    'nsamples': 32000, 
    'top_x_feats': 2, 
    'top_x_events': 2
}