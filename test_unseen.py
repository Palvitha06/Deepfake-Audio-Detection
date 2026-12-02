import sys
import os
import joblib
import json
import numpy as np
from feature_extraction import preprocess_audio, extract_features
import config

def predict_audio(file_path):
    if not os.path.exists(file_path):
        print(f"[-] File not found: {file_path}")
        return

    scaler = joblib.load(f"{config.MODELS_DIR}/scaler.joblib")
    xgb = joblib.load(f"{config.MODELS_DIR}/xgboost_model.joblib")
    cat = joblib.load(f"{config.MODELS_DIR}/catboost_model.joblib")
    lgb = joblib.load(f"{config.MODELS_DIR}/lightgbm_model.joblib")

    with open(f"{config.MODELS_DIR}/feature_columns.json", "r") as f:
        feature_cols = json.load(f)

    y, sr = preprocess_audio(file_path)
    feats = extract_features(y, sr)
    feature_vector = np.array([[feats[col] for col in feature_cols]])
    scaled_vec = scaler.transform(feature_vector)

    p_xgb = xgb.predict_proba(scaled_vec)[0, 1]
    p_cat = cat.predict_proba(scaled_vec)[0, 1]
    p_lgb = lgb.predict_proba(scaled_vec)[0, 1]
    p_ens = (p_xgb + p_cat + p_lgb) / 3.0

    label = "FAKE (Synthetic/Spoofed)" if p_ens >= 0.5 else "REAL (Human Speech)"
    confidence = p_ens if p_ens >= 0.5 else (1.0 - p_ens)

    print("\n" + "="*40)
    print(f"Prediction for: {os.path.basename(file_path)}")
    print(f"Final Label   : {label}")
    print(f"Confidence    : {confidence * 100:.2f}%\n")
    print(f"  - XGBoost Prob(Fake)  : {p_xgb * 100:.2f}%")
    print(f"  - CatBoost Prob(Fake) : {p_cat * 100:.2f}%")
    print(f"  - LightGBM Prob(Fake) : {p_lgb * 100:.2f}%")
    print("="*40 + "\n")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        predict_audio(sys.argv[1])
    else:
        print("Usage: python test_unseen.py <path_to_audio_file>")