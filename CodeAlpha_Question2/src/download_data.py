"""Download and extract the Berlin EMO-DB Speech Emotion Recognition dataset."""

from __future__ import annotations

import zipfile
from pathlib import Path
import pandas as pd
import requests

EMODB_URL = "http://emodb.bilderbar.info/download/download.zip"

EMODB_EMOTION_MAP = {
    "W": "angry",
    "L": "boredom",
    "E": "disgust",
    "A": "fearful",
    "F": "happy",
    "T": "sad",
    "N": "neutral",
}

EMODB_SPEAKER_GENDER = {
    "03": "male",
    "08": "female",
    "09": "female",
    "10": "male",
    "11": "male",
    "12": "male",
    "13": "female",
    "14": "female",
    "15": "male",
    "16": "female",
}

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw" / "emodb"
ZIP_PATH = DATA_DIR / "raw" / "emodb_download.zip"
METADATA_PATH = DATA_DIR / "emodb_metadata.csv"


def download_file(url: str, dest: Path) -> None:
    """Stream-download a file with progress updates."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        downloaded = 0
        next_report = 10
        with open(dest, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 128):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = int(downloaded * 100 / total)
                        if pct >= next_report:
                            print(
                                f"Downloading EMO-DB: {pct}% ({downloaded / (1024 * 1024):.1f} MB)",
                                flush=True,
                            )
                            next_report += 10


def parse_emodb_metadata(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Parse EMO-DB filenames (e.g. 03a01Fa.wav) into a structured metadata CSV."""
    records = []
    for wav_path in sorted(raw_dir.rglob("*.wav")):
        stem = wav_path.stem
        if len(stem) < 6:
            continue
        speaker_id = stem[:2]
        sentence_code = stem[2:5]
        emotion_code = stem[5].upper()
        emotion = EMODB_EMOTION_MAP.get(emotion_code)
        if emotion is None:
            continue
        records.append(
            {
                "file_path": str(wav_path.resolve()),
                "rel_path": str(wav_path.relative_to(BASE_DIR)),
                "filename": wav_path.name,
                "emotion": emotion,
                "speaker_id": speaker_id,
                "gender": EMODB_SPEAKER_GENDER.get(speaker_id, "unknown"),
                "sentence_code": sentence_code,
            }
        )
    return pd.DataFrame(records)


def download_and_prepare_emodb(force_download: bool = False) -> pd.DataFrame:
    """Download, extract, and index the Berlin EMO-DB dataset."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    existing_wavs = list(RAW_DIR.rglob("*.wav"))
    if not existing_wavs or force_download:
        if not ZIP_PATH.exists() or force_download:
            print(f"Downloading EMO-DB dataset from {EMODB_URL}...", flush=True)
            download_file(EMODB_URL, ZIP_PATH)
        print(f"Extracting {ZIP_PATH.name} to {RAW_DIR}...", flush=True)
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            zf.extractall(RAW_DIR)

    df = parse_emodb_metadata(RAW_DIR)
    METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(METADATA_PATH, index=False)
    print(f"Indexed {len(df)} EMO-DB speech WAV files -> {METADATA_PATH}", flush=True)
    return df


if __name__ == "__main__":
    metadata = download_and_prepare_emodb()
    print("\nEmotion distribution:")
    print(metadata["emotion"].value_counts())
