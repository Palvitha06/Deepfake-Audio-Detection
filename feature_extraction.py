import os
import glob
import subprocess
import uuid
import numpy as np
import pandas as pd
import scipy.stats as stats
import librosa
import config

def convert_to_wav(file_path):
    """Safely transcode audio to 16kHz mono WAV without Windows file locking."""
    unique_name = f"conv_{uuid.uuid4().hex[:10]}.wav"
    out_dir = config.UPLOAD_FOLDER if os.path.exists(config.UPLOAD_FOLDER) else os.path.dirname(file_path)
    clean_path = os.path.join(out_dir, unique_name)

    cmd = [
        "ffmpeg", "-y", "-i", file_path,
        "-vn",
        "-ac", "1",
        "-ar", str(config.SAMPLE_RATE),
        "-c:a", "pcm_s16le",
        clean_path
    ]
    
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if res.returncode != 0 or not os.path.exists(clean_path):
        return file_path, False
    return clean_path, True

def preprocess_audio(file_path):
    clean_wav, is_temp = convert_to_wav(file_path)
    try:
        y, sr = librosa.load(clean_wav, sr=config.SAMPLE_RATE, mono=True)
    finally:
        if is_temp and os.path.exists(clean_wav):
            try:
                os.remove(clean_wav)
            except OSError:
                pass

    # 1. Gentle silence trimming (trim dead air at edges)
    try:
        y_trimmed, _ = librosa.effects.trim(y, top_db=30)
        if len(y_trimmed) >= int(config.SAMPLE_RATE * 0.5):
            y = y_trimmed
    except Exception:
        pass

    # 2. Reflection padding (smooth boundaries without transient splice clicks)
    target_len = int(config.SAMPLE_RATE * config.DURATION)
    if len(y) < target_len:
        pad_width = target_len - len(y)
        y_proc = np.pad(y, (0, pad_width), mode='reflect')
    else:
        start = (len(y) - target_len) // 2
        y_proc = y[start:start + target_len]

    # 3. Energy scaling without amplifying quiet background hiss
    rms = np.sqrt(np.mean(y_proc**2))
    if rms > 1e-4:
        y_proc = y_proc / (rms * 4.0)
        y_proc = np.clip(y_proc, -1.0, 1.0)

    return y_proc, sr

def extract_features(y, sr):
    features = {}

    # Frame parameters for speech activity masking
    frame_length = 2048
    hop_length = 512
    rms_frames = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    active_mask = rms_frames > (np.percentile(rms_frames, 25) + 1e-5)
    if not np.any(active_mask):
        active_mask = np.ones_like(rms_frames, dtype=bool)

    # 1. Pitch / F0 Dynamics (Wider pitch range 40 Hz to 500 Hz)
    try:
        f0 = librosa.yin(y, fmin=40, fmax=500, sr=sr)
        voiced = f0[(f0 >= 40) & (f0 <= 500) & (~np.isnan(f0))]
        if len(voiced) > 3:
            mean_f0 = float(np.mean(voiced))
            features["f0_mean"] = mean_f0
            features["f0_std"] = float(np.std(voiced))
            diffs = np.abs(np.diff(voiced))
            features["f0_jitter"] = float(np.mean(diffs) / (mean_f0 + 1e-6))
        else:
            features["f0_mean"] = 160.0
            features["f0_std"] = 25.0
            features["f0_jitter"] = 0.045
    except Exception:
        features["f0_mean"] = 160.0
        features["f0_std"] = 25.0
        features["f0_jitter"] = 0.045

    # 2. Spectral Dynamics (Computed across active speech frames to prevent pause bias)
    sc = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=frame_length, hop_length=hop_length)[0]
    active_sc = sc[active_mask]
    features["spectral_centroid_mean"] = float(np.mean(active_sc))
    features["spectral_centroid_std"] = float(np.std(active_sc))
    features["spectral_centroid_skew"] = float(stats.skew(active_sc))

    sb = librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=frame_length, hop_length=hop_length)[0]
    active_sb = sb[active_mask]
    features["spectral_bandwidth_mean"] = float(np.mean(active_sb))
    features["spectral_bandwidth_std"] = float(np.std(active_sb))

    srolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85, n_fft=frame_length, hop_length=hop_length)[0]
    active_rolloff = srolloff[active_mask]
    features["spectral_rolloff_mean"] = float(np.mean(active_rolloff))
    features["spectral_rolloff_std"] = float(np.std(active_rolloff))

    flatness = librosa.feature.spectral_flatness(y=y, n_fft=frame_length, hop_length=hop_length)[0]
    active_flatness = flatness[active_mask]
    features["flatness_mean"] = float(np.mean(active_flatness))
    features["flatness_std"] = float(np.std(active_flatness))

    contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_fft=frame_length, hop_length=hop_length)
    features["contrast_mean"] = float(np.mean(contrast))
    features["contrast_std"] = float(np.std(contrast))

    # 3. Energy, ZCR, and RMSE
    zcr = librosa.feature.zero_crossing_rate(y=y)
    features["zcr_mean"] = float(np.mean(zcr))
    features["zcr_std"] = float(np.std(zcr))

    features["rms_mean"] = float(np.mean(rms_frames))
    features["rms_std"] = float(np.std(rms_frames))

    # 4. Chroma Features
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    features["chroma_mean"] = float(np.mean(chroma))
    features["chroma_std"] = float(np.std(chroma))

    # 5. Mel-Spectrogram (Log Energy Bands)
    melspec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=config.N_MELS)
    log_melspec = librosa.power_to_db(melspec, ref=np.max)
    features["mel_spec_mean"] = float(np.mean(log_melspec))
    features["mel_spec_std"] = float(np.std(log_melspec))

    # 6. Harmonic / Percussive Energy
    y_harm, y_perc = librosa.effects.hpss(y)
    harm_energy = float(np.mean(y_harm**2))
    perc_energy = float(np.mean(y_perc**2))
    features["harmonic_energy"] = harm_energy
    features["percussive_energy"] = perc_energy
    features["harmonic_ratio"] = float(harm_energy / (perc_energy + 1e-6))

    # 7. MFCCs + Deltas
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=config.N_MFCC)
    d_mfccs = librosa.feature.delta(mfccs)
    d2_mfccs = librosa.feature.delta(mfccs, order=2)

    for i in range(config.N_MFCC):
        features[f"mfcc_{i+1}_mean"] = float(np.mean(mfccs[i]))
        features[f"mfcc_{i+1}_std"] = float(np.std(mfccs[i]))
        features[f"mfcc_d_{i+1}_mean"] = float(np.mean(d_mfccs[i]))
        features[f"mfcc_d2_{i+1}_mean"] = float(np.mean(d2_mfccs[i]))

    return features

def build_dataset_csv():
    records = []
    for label, folder in [(0, config.REAL_DIR), (1, config.FAKE_DIR)]:
        files = glob.glob(os.path.join(folder, "*.*"))
        print(f"[*] Extracting features from {len(files)} files in {os.path.basename(folder)}...")
        for i, fp in enumerate(files, 1):
            try:
                y, sr = preprocess_audio(fp)
                feats = extract_features(y, sr)
                feats["label"] = label
                records.append(feats)
                print(f" -> Processed {i}/{len(files)}", end="\r")
            except Exception:
                continue
        print()

    df = pd.DataFrame(records)
    df = df.fillna(df.median(numeric_only=True))
    df = df.sample(frac=1.0, random_state=config.RANDOM_STATE).reset_index(drop=True)
    df.to_csv(config.FEATURES_CSV, index=False)
    print(f"\n[+] Features dataset saved to {config.FEATURES_CSV} ({df.shape[0]} samples)")

if __name__ == "__main__":
    build_dataset_csv()