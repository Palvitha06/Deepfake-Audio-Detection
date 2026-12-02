import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
REAL_DIR = os.path.join(RAW_DATA_DIR, "real")
FAKE_DIR = os.path.join(RAW_DATA_DIR, "fake")
FEATURES_CSV = os.path.join(DATA_DIR, "processed_features.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")

# Audio Processing Parameters
SAMPLE_RATE = 16000
DURATION = 4.0  # seconds
N_MFCC = 20
N_MELS = 64

# Splits
RANDOM_STATE = 42
TEST_SPLIT = 0.10
VAL_SPLIT = 0.10

# Create required directories
for d in [DATA_DIR, RAW_DATA_DIR, REAL_DIR, FAKE_DIR, MODELS_DIR, UPLOAD_FOLDER]:
    os.makedirs(d, exist_ok=True)