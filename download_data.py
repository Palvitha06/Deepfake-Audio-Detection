import os
import io
import soundfile as sf
from datasets import load_dataset, Audio
import config

def fetch_multisource_data(target_per_class=1000):
    token = os.environ.get("HF_TOKEN", None)
    print(f"[*] Downloading diverse multi-source dataset (Target: {target_per_class} REAL, {target_per_class} FAKE)...")

    count_real = len([f for f in os.listdir(config.REAL_DIR) if f.endswith(".wav")])
    count_fake = len([f for f in os.listdir(config.FAKE_DIR) if f.endswith(".wav")])
    print(f"[*] Initial status: {count_real} REAL, {count_fake} FAKE in local directories.")

    # 1. Primary Pair Dataset: garystafford/deepfake-audio-detection
    try:
        print("[*] Streaming from 'garystafford/deepfake-audio-detection'...")
        ds1 = load_dataset(
            "garystafford/deepfake-audio-detection",
            split="train",
            streaming=True,
            token=token
        ).cast_column("audio", Audio(decode=False))

        for sample in ds1:
            if count_real >= target_per_class and count_fake >= target_per_class:
                break
            label = sample.get("label", "")
            is_fake = label in [1, "spoof", "fake"]
            is_real = label in [0, "bona-fide", "real"]

            raw_bytes = sample["audio"]["bytes"]
            data, sr = sf.read(io.BytesIO(raw_bytes))
            if len(data) < int(sr * 1.0):
                continue

            if is_real and count_real < target_per_class:
                sf.write(os.path.join(config.REAL_DIR, f"real_gs_{count_real:04d}.wav"), data, sr)
                count_real += 1
            elif is_fake and count_fake < target_per_class:
                sf.write(os.path.join(config.FAKE_DIR, f"fake_gs_{count_fake:04d}.wav"), data, sr)
                count_fake += 1
            print(f" -> Real: {count_real}/{target_per_class} | Fake: {count_fake}/{target_per_class}", end="\r")
    except Exception as e:
        print(f"[-] Source 1 failed/skipped: {e}")

    # 2. In-The-Wild Dataset (Realistic speech from varied acoustic environments)
    if count_real < target_per_class or count_fake < target_per_class:
        try:
            print("\n[*] Streaming from 'mueller91/In-The-Wild'...")
            ds2 = load_dataset(
                "mueller91/In-The-Wild",
                split="train",
                streaming=True,
                token=token
            ).cast_column("audio", Audio(decode=False))

            for sample in ds2:
                if count_real >= target_per_class and count_fake >= target_per_class:
                    break
                label = sample.get("label", "")
                is_fake = label in [1, "spoof", "fake"]
                is_real = label in [0, "bona-fide", "real"]

                raw_bytes = sample["audio"]["bytes"]
                data, sr = sf.read(io.BytesIO(raw_bytes))
                if len(data) < int(sr * 1.0):
                    continue

                if is_real and count_real < target_per_class:
                    sf.write(os.path.join(config.REAL_DIR, f"real_itw_{count_real:04d}.wav"), data, sr)
                    count_real += 1
                elif is_fake and count_fake < target_per_class:
                    sf.write(os.path.join(config.FAKE_DIR, f"fake_itw_{count_fake:04d}.wav"), data, sr)
                    count_fake += 1
                print(f" -> Real: {count_real}/{target_per_class} | Fake: {count_fake}/{target_per_class}", end="\r")
        except Exception as e:
            print(f"[-] Source 2 failed/skipped: {e}")

    print(f"\n[+] Acquisition Complete: {count_real} REAL and {count_fake} FAKE samples ready.")

if __name__ == "__main__":
    fetch_multisource_data(target_per_class=800)