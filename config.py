# ps_detector/config.py
import os
import numpy as np

# --- Project Root Directory ---
# Automatically determines the project's root directory.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

# --- Base Folder Paths (relative to PROJECT_ROOT) ---
BASE_DATA_FOLDER = os.path.join(PROJECT_ROOT, "data")
MODELS_FOLDER = os.path.join(PROJECT_ROOT, "output", "models")
REPORTS_FOLDER = os.path.join(PROJECT_ROOT, "output", "reports")
MARKED_IMAGES_FOLDER = os.path.join(PROJECT_ROOT, "output", "marked_images")

# --- Input Data Configuration ---
# CSV file containing image paths and labels.
INPUT_CSV_PATH = os.path.join(BASE_DATA_FOLDER, "raw", "training_data.csv")
# Column names in the input CSV.
COL_IMAGE_PATH = "image_path"
COL_LABEL = "is_ps"
COL_ID = "image_id"

# --- CNN Model Architecture & Feature Selection ---
# Dimensions of the patches extracted from images.
PATCH_HEIGHT = 256
PATCH_WIDTH = 256

# Switches to enable/disable different feature streams in the CNN.
USE_RGB_STREAM = True
USE_ELA_STREAM = True
USE_NOISE_STREAM = True
USE_HIGHPASS_STREAM = True
USE_DCT_STREAM = True
USE_TEXTURE_STREAM = True

# Channel configuration for each stream.
CHANNELS_RGB = 3
CHANNELS_ELA = 1
CHANNELS_NOISE = 1
CHANNELS_HIGHPASS = 1
CHANNELS_DCT = 1
CHANNELS_TEXTURE = 1

# --- Model Training Parameters ---
EPOCHS = 15
BATCH_SIZE = 16
VALIDATION_SPLIT = 0.2
LEARNING_RATE = 0.0001
# Path to save/load the trained PyTorch model.
MODEL_SAVE_PATH = os.path.join(MODELS_FOLDER, "ps_detector_cnn.pth")
# If True, load an existing model from MODEL_SAVE_PATH instead of training.
LOAD_EXISTING_MODEL = True

# --- Feature Extraction Parameters ---
ELA_QUALITY = 90
LBP_POINTS = 8
LBP_RADIUS = 1
DCT_COEFF_SIZE = 16 # Size of the top-left block of DCT coefficients to visualize.

# --- Aggregation Strategy & Hyperparameter Search ---
# If True, run hyperparameter search at the beginning of the main workflow.
RUN_HYPERPARAMETER_SEARCH = True
# Number of samples to use for the search (None or 0 means use all available).
SEARCH_SAMPLE_SIZE = 2000
# File to save the best found parameters.
BEST_PARAMS_FILE = os.path.join(MODELS_FOLDER, "best_aggregation_params.json")
# Metrics to optimize during the search.
SEARCH_OPTIMIZATION_METRICS = ['f1_ps', 'recall_ps', 'precision_ps']

# Default parameters for aggregation strategies.
DEFAULT_STRATEGY_PARAMS = {
    "log_odds": {
        'decision_threshold': 0.60,
        'prior_log_odds': 0.0,
        'weighting_scheme': 'sum'
    },
    "geom_mean": {
        'decision_threshold': 0.55
    },
    "abnormal_focus": {
        'high_confidence_threshold': 0.95,
        'mid_confidence_threshold_low': 0.65,
        'min_mid_confidence_patches': 3
    },
    "ensemble": {
        "recall_strategy_name": "geom_mean",
        "precision_strategy_name": "log_odds",
        "f1_strategy_name": "abnormal_focus",
        "voting_threshold": 2,
        "ensemble_decision_threshold": 0.5,
        "precision_weight": 0.5
    }
}

# Parameter grids for hyperparameter search.
STRATEGY_PARAM_GRIDS = {
    "log_odds": {
        "decision_threshold": np.linspace(0.3, 0.9, 8).tolist(),
        "weighting_scheme": ['average', 'p_weighted', 'sum'],
        "prior_log_odds": np.linspace(-2.0, 2.0, 5).tolist()
    },
    "geom_mean": {
        "decision_threshold": np.linspace(0.1, 0.9, 9).tolist()
    },
    "abnormal_focus": {
        "high_confidence_threshold": [0.90, 0.95, 0.98, 0.99],
        "mid_confidence_threshold_low": [0.6, 0.7, 0.75],
        "min_mid_confidence_patches": [2, 3]
    },
    "ensemble": {
        "ensemble_decision_threshold": np.linspace(0.3, 0.8, 6).tolist(),
        "precision_weight": np.linspace(0.3, 0.7, 5).tolist(),
        "voting_threshold": [1, 2]
    }
}

# --- Evaluation & Prediction ---
# Number of samples for the final evaluation run (None or 0 means all).
EVALUATION_SAMPLE_SIZE = None
# Whether to save images with suspicious patches marked.
SAVE_MARKED_IMAGES = True
# Probability threshold for a patch to be considered "suspicious" for visual marking.
PATCH_MARKER_THRESHOLD = 0.7
# Add probability text to marked patches.
ADD_TEXT_ON_MARKED_PATCHES = True
