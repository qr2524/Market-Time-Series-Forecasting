import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# --- Model hyperparameters (modest for interactive, in-app training) ---
HIDDEN_DIM = 32
NUM_LAYERS = 2
DROPOUT = 0.2
TRANSFORMER_NHEAD = 4
TRANSFORMER_LAYERS = 2

# --- Training hyperparameters ---
BATCH_SIZE = 32
MAX_EPOCHS = 40
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 1e-5
EARLY_STOP_PATIENCE = 6

TRAINING_PRESETS = {
    "Fast": {"max_epochs": 12, "patience": 4},
    "Standard": {"max_epochs": 25, "patience": 6},
    "Full": {"max_epochs": 40, "patience": 8},
}

RANDOM_SEED = 42

TRAIN_FRAC = 0.70
VAL_FRAC = 0.15

TRANSACTION_COST_BPS = 5

EXTRA_FEATURE_OPTIONS = [
    "rolling_mean_3", "rolling_mean_12", "rolling_vol_3", "rolling_vol_12", "momentum_12",
]

# Quick-period labels → approximate calendar span (days). YTD handled separately.
PERIOD_OPTIONS = [
    "1mo", "3mo", "6mo", "YTD", "1y", "2y", "3y", "5y", "10y", "max",
]

PERIOD_DAYS = {
    "1mo": 30,
    "3mo": 90,
    "6mo": 180,
    "1y": 365,
    "2y": 365 * 2,
    "3y": 365 * 3,
    "5y": 365 * 5,
    "10y": 365 * 10,
    "max": 365 * 40,
}
