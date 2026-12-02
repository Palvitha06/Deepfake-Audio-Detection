import os
import subprocess
import glob
import soundfile as sf
import librosa
import numpy as np
import config

# Verified public sources: Official authentic speeches & documented AI voice clones
SOURCES = [
    # 1. Barack Obama
    {
        "speaker": "obama",
        "tag": "real",
        "url": "https://www.youtube.com/watch?v=OFPwDe22CoY",
        "start": 60,
        "duration": 40
    },
    {
        "speaker": "obama",
        "tag": "fake",
        "url": "https://www.youtube.com/watch?v=cQ54GDm1eL0",
        "start": 15,
        "duration": 40
    },

    # 2. Donald Trump
    {
        "speaker": "trump",
        "tag": "real",
        "url": "https://www.youtube.com/watch?v=3tpfScJ-Vxk",
        "start": 30,
        "duration": 40
    },
    {
        "speaker": "trump",
        "tag": "fake",
        "url": "https://www.youtube.com/watch?v=pU9u8OqjKKk",
        "start": 20,
        "duration": 40
    },

    # 3. Joe Biden
    {
        "speaker": "biden",
        "tag": "real",
        "url": "https://www.youtube.com/watch?v=UlbyOeMCL0g",
        "start": 120,
        "duration": 40
    },
    {
        "speaker": "biden",
        "tag": "fake",
        "url": "https://www.youtube.com/watch?v=8QcbRM0Zq_c",
        "start": 10,
        "duration": 40
    },

    # 4. Elon Musk
    {
        "speaker": "musk",
        "tag": "real",
        "url": "https://www.youtube.com/watch?v=YRvf00NooN8",
        "start": 90,
        "duration": 40
    },
    {
        "speaker": "musk",
        "tag": "fake",
        "url": "https://www.youtube.com/watch?v=2DyPqe0P6IY",
        "start": 15,
        "duration": 40
    }
]

def slice_and_standardize(input_file, speaker, tag, target_dir, target_count=8, segment_len=4.0):
    try:
        y, sr = librosa.load(input_file, sr=16000, mono=True)
    except Exception as e:
        print(f"[-] Error loading {input_file}: {e}")
        return 0

    seg_samples = int(segment_len * sr)
    total_segments = len(y) // seg_samples
    saved = 0

    for i in range(min(total_segments, target_count * 2)):
        if saved >= target_count:
            break

        seg = y[i * seg_samples : (i + 1) * seg_samples]
        rms = np.sqrt(np.mean(seg**2))
        if rms < 0.01:
            continue

        out_name = f"intl_{tag}_{speaker}_{saved:03d}.wav"
        out_path = os.path.join(target_dir, out_name)
        sf.write(out_path, seg, sr)
        saved += 1

    return saved

def fetch_genuine_international_speakers():
    temp_dir = "temp_intl_downloads"
    os.makedirs(temp_dir, exist_ok=True)

    print("=" * 70)
    print("[*] SOURCING VERIFIED PUBLIC FIGURES (OBAMA, TRUMP, BIDEN, MUSK)")
    print("[*] Standardizing 16 kHz Mono audio clips...")
    print("=" * 70 + "\n")

    speakers = ["obama", "trump", "biden", "musk"]
    summary = {spk: {"real": 0, "fake": 0} for spk in speakers}

    # Pre-check already extracted clips to skip completed downloads
    for spk in speakers:
        summary[spk]["real"] = len([f for f in os.listdir(config.REAL_DIR) if f.startswith(f"intl_real_{spk}_")])
        summary[spk]["fake"] = len([f for f in os.listdir(config.FAKE_DIR) if f.startswith(f"intl_fake_{spk}_")])

    for item in SOURCES:
        spk = item["speaker"]
        tag = item["tag"]
        target_dir = config.FAKE_DIR if tag == "fake" else config.REAL_DIR

        # If already populated with 8 or more segments, skip
        if summary[spk][tag] >= 8:
            print(f"[*] {spk.capitalize()} ({tag.upper()}) already has {summary[spk][tag]} clips. Skipping.")
            continue

        print(f"[*] Fetching verified {tag.upper()} source for {spk.capitalize()}...")
        output_template = os.path.join(temp_dir, f"{spk}_{tag}.%(ext)s")

        cmd = [
            "yt-dlp",
            "-x",
            "--audio-format", "wav",
            "--postprocessor-args", f"-ss {item['start']} -t {item['duration']} -ar 16000 -ac 1",
            "-o", output_template,
            item["url"]
        ]

        try:
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            matches = glob.glob(os.path.join(temp_dir, f"{spk}_{tag}.*"))
            if matches:
                downloaded_file = matches[0]
                saved = slice_and_standardize(downloaded_file, spk, tag, target_dir, target_count=8)
                summary[spk][tag] = saved
                print(f" [+] Extracted {saved} verified 16 kHz {tag.upper()} segments for {spk.capitalize()}.")
        except Exception as e:
            print(f" [-] Could not fetch source for {spk} ({tag}): {e}")

    # Clean temporary cache
    for f in glob.glob(os.path.join(temp_dir, "*")):
        try:
            os.remove(f)
        except Exception:
            pass
    try:
        os.rmdir(temp_dir)
    except Exception:
        pass

    print("\n" + "=" * 70)
    print("EXPANDED PUBLIC FIGURES DATASET SUMMARY")
    print("=" * 70)
    for spk, counts in summary.items():
        print(f" - {spk.capitalize():8s} -> Genuine Real: {counts['real']:2d} | Cloned / Fake: {counts['fake']:2d}")
    print("-" * 70)
    print(f"Total Real Audio in repo: {len([f for f in os.listdir(config.REAL_DIR) if f.endswith('.wav')])}")
    print(f"Total Fake Audio in repo: {len([f for f in os.listdir(config.FAKE_DIR) if f.endswith('.wav')])}")
    print("=" * 70)

if __name__ == "__main__":
    fetch_genuine_international_speakers()