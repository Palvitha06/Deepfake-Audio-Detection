import os
import json
import uuid
import joblib
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
import config
from feature_extraction import preprocess_audio, extract_features

app = Flask(__name__)
os.makedirs(config.UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = config.UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024

ALLOWED_EXTENSIONS = {"wav", "mp3", "flac", "ogg", "oga", "m4a", "mp4", "wma", "aac"}

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

# =====================================================================
# LOAD TRAINED MODELS & METADATA
# =====================================================================
scaler = joblib.load(f"{config.MODELS_DIR}/scaler.joblib")
xgb_model = joblib.load(f"{config.MODELS_DIR}/xgboost_model.joblib")
cat_model = joblib.load(f"{config.MODELS_DIR}/catboost_model.joblib")
lgb_model = joblib.load(f"{config.MODELS_DIR}/lightgbm_model.joblib")

# Meta-learner if present
meta_model_path = f"{config.MODELS_DIR}/meta_model.joblib"
meta_model = joblib.load(meta_model_path) if os.path.exists(meta_model_path) else None

with open(f"{config.MODELS_DIR}/feature_columns.json", "r") as f:
    feature_cols = json.load(f)

# Load ensemble configuration masks and threshold
config_path = f"{config.MODELS_DIR}/ensemble_config.json"
if os.path.exists(config_path):
    with open(config_path, "r") as f:
        ens_cfg = json.load(f)
        xgb_mask = ens_cfg.get("xgb_feat_mask", None)
        cat_mask = ens_cfg.get("cat_feat_mask", None)
        lgb_mask = ens_cfg.get("lgb_feat_mask", None)
        CLASSIFICATION_THRESHOLD = float(ens_cfg.get("threshold", 0.50))
else:
    xgb_mask, cat_mask, lgb_mask = None, None, None
    CLASSIFICATION_THRESHOLD = 0.50

def generate_summary(p_ens):
    if p_ens >= CLASSIFICATION_THRESHOLD:
        return "Classified as FAKE (AI-Generated / Synthetic). Neural vocoder synthesis artifacts detected."
    return "Classified as REAL (Genuine Human Voice). Authentic biological vocal dynamics verified."

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/analyze", methods=["POST"])
@app.route("/predict", methods=["POST"])
def analyze_audio():
    # Accept audio from either 'audio' or 'file' key
    file = request.files.get("audio") or request.files.get("file")
    if not file:
        return jsonify({"error": "No audio file provided"}), 400

    if file.filename == "" or not allowed_file(file.filename):
        return jsonify({"error": "Invalid file format. Please upload WAV, MP3, OGG, or AAC."}), 400

    ext = file.filename.rsplit(".", 1)[1].lower()
    safe_filename = f"upload_{uuid.uuid4().hex[:10]}.{ext}"
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], safe_filename)
    file.save(filepath)

    try:
        y, sr = preprocess_audio(filepath)
        feats = extract_features(y, sr)

        # Build feature DataFrame matching exact model training signature
        row_dict = {col: [feats.get(col, 0.0)] for col in feature_cols}
        feat_df = pd.DataFrame(row_dict)
        scaled_vec = scaler.transform(feat_df)

        # -----------------------------------------------------------------
        # Dynamic Feature Alignment for Base Models (Prevents shape mismatch)
        # -----------------------------------------------------------------
        # 1. XGBoost
        if xgb_mask is not None:
            xgb_in = scaled_vec[:, xgb_mask]
        elif hasattr(xgb_model, "n_features_in_") and xgb_model.n_features_in_ != scaled_vec.shape[1]:
            xgb_in = scaled_vec[:, :xgb_model.n_features_in_]
        else:
            xgb_in = scaled_vec
        p_xgb = float(xgb_model.predict_proba(xgb_in)[0, 1])

        # 2. CatBoost
        if cat_mask is not None:
            cat_in = scaled_vec[:, cat_mask]
        elif hasattr(cat_model, "n_features_in_") and cat_model.n_features_in_ != scaled_vec.shape[1]:
            cat_in = scaled_vec[:, :cat_model.n_features_in_]
        else:
            cat_in = scaled_vec
        p_cat = float(cat_model.predict_proba(cat_in)[0, 1])

        # 3. LightGBM
        if lgb_mask is not None:
            lgb_in = scaled_vec[:, lgb_mask]
        elif hasattr(lgb_model, "n_features_in_") and lgb_model.n_features_in_ != scaled_vec.shape[1]:
            lgb_in = scaled_vec[:, :lgb_model.n_features_in_]
        else:
            lgb_in = scaled_vec
        p_lgb = float(lgb_model.predict_proba(lgb_in)[0, 1])

        # -----------------------------------------------------------------
        # Ensemble Prediction
        # -----------------------------------------------------------------
        if meta_model is not None:
            meta_in = np.array([[p_xgb, p_cat, p_lgb]])
            raw_meta_p = float(meta_model.predict_proba(meta_in)[0, 1])
            p_ens = float(0.50 * raw_meta_p + 0.30 * p_cat + 0.20 * ((p_xgb + p_lgb) / 2.0))
        else:
            p_ens = float((p_xgb + p_cat + p_lgb) / 3.0)

        final_label = "FAKE" if p_ens >= CLASSIFICATION_THRESHOLD else "REAL"

        # Threshold-calibrated confidence score (50% to 99.9%)
        if final_label == "FAKE":
            calc_confidence = 50.0 + ((p_ens - CLASSIFICATION_THRESHOLD) / (1.0 - CLASSIFICATION_THRESHOLD + 1e-6)) * 50.0
        else:
            calc_confidence = 50.0 + ((CLASSIFICATION_THRESHOLD - p_ens) / (CLASSIFICATION_THRESHOLD + 1e-6)) * 50.0

        calc_confidence = min(max(calc_confidence, 50.0), 99.9)
        summary_text = generate_summary(p_ens)

        step = max(1, len(y) // 500)
        waveform_sample = [float(v) for v in y[::step][:500]]
        mfcc_coeffs = [feats.get(f"mfcc_{i+1}_mean", 0.0) for i in range(getattr(config, "N_MFCC", 13))]
        mfcc_avg = float(np.mean(mfcc_coeffs)) if mfcc_coeffs else 0.0

        # Exact JSON response structure expected by your index.html
        response_data = {
            "metadata": {
                "filename": file.filename,
                "duration_processed": f"{getattr(config, 'DURATION', 5)}s",
                "sample_rate": f"{sr} Hz",
                "file_size_kb": f"{os.path.getsize(filepath) / 1024:.1f} KB"
            },
            "ensemble_verdict": {
                "label": final_label,
                "probability_fake": p_ens,
                "confidence": calc_confidence,
                "summary": summary_text
            },
            "model_breakdown": {
                "xgboost": {"fake_prob": p_xgb * 100.0, "label": "FAKE" if p_xgb >= CLASSIFICATION_THRESHOLD else "REAL"},
                "catboost": {"fake_prob": p_cat * 100.0, "label": "FAKE" if p_cat >= CLASSIFICATION_THRESHOLD else "REAL"},
                "lightgbm": {"fake_prob": p_lgb * 100.0, "label": "FAKE" if p_lgb >= CLASSIFICATION_THRESHOLD else "REAL"}
            },
            "features_extracted": {
                "Harmonic Ratio": f"{feats.get('harmonic_ratio', 0.0):.2f}",
                "Pitch Jitter": f"{feats.get('f0_jitter', 0.0):.4f}",
                "Spectral Bandwidth": f"{feats.get('spectral_bandwidth_mean', 0.0):.2f} Hz",
                "Spectral Centroid": f"{feats.get('spectral_centroid_mean', 0.0):.2f} Hz",
                "Spectral Contrast": f"{feats.get('contrast_mean', 0.0):.2f} dB",
                "Spectral Flatness": f"{feats.get('flatness_mean', 0.0):.5f}",
                "Mel-Spectrogram (Mean)": f"{feats.get('mel_spec_mean', 0.0):.2f} dB",
                "MFCC (Mean)": f"{mfcc_avg:.2f}",
                "Zero Crossing Rate (ZCR)": f"{feats.get('zcr_mean', 0.0):.4f}",
                "Chroma STFT (Mean)": f"{feats.get('chroma_mean', 0.0):.4f}",
                "Root Mean Square Energy (RMSE)": f"{feats.get('rms_mean', 0.0):.4f}"
            },
            "visualizations": {
                "waveform": waveform_sample,
                "mfcc_coefficients": mfcc_coeffs
            }
        }

        return jsonify(response_data)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"Server Error: {str(e)}"}), 500

    finally:
        if os.path.exists(filepath):
            try:
                os.remove(filepath)
            except OSError:
                pass

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)