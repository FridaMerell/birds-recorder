import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"]  = "3"

import absl.logging
absl.logging.set_verbosity(absl.logging.ERROR)

"""
run2.py
BirdNet capture script for Raspberry Pi 3B with USB microphone.
Records continuously using a producer/consumer thread pattern so there
is no recording gap while analysis is running.

Requirements:
    python -m pip install birdnetlib requests sounddevice soundfile python-dotenv
"""

import logging
import queue
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path

import requests
import sounddevice as sd
import soundfile as sf
from birdnetlib import Recording
from birdnetlib.analyzer import Analyzer
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BACKEND_URL    = os.getenv("BACKEND_URL",  "http://artportalen.local/api/birdnet/detections")
API_KEY        = os.getenv("PI_API_KEY",   "")
MIN_CONFIDENCE = float(os.getenv("MIN_CONFIDENCE", "0.5"))

# 16 kHz is enough for BirdNet and halves the data vs 48 kHz.
SAMPLE_RATE = 16_000
CHUNK_SECS  = 5

# Queue depth of 2: recorder blocks naturally if analysis falls behind,
# preventing unbounded RAM growth.
_audio_queue: queue.Queue[Path] = queue.Queue(maxsize=2)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
log = logging.getLogger("birdnet_uploader")

# ---------------------------------------------------------------------------
# Recording thread  (producer)
# ---------------------------------------------------------------------------

def _recorder() -> None:
    """Continuously record audio chunks and push file paths onto the queue."""
    log.info("Recorder started — %d Hz, %ds chunks", SAMPLE_RATE, CHUNK_SECS)
    while True:
        try:
            data = sd.rec(
                SAMPLE_RATE * CHUNK_SECS,
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocking=True,
            )
            # Write to /var/tmp (SD card) to avoid eating RAM.
            fd, tmp = tempfile.mkstemp(suffix=".wav", dir="/var/tmp")
            os.close(fd)
            path = Path(tmp)
            sf.write(str(path), data.squeeze(), SAMPLE_RATE)
            _audio_queue.put(path)   # blocks if queue is full — intentional
        except Exception as exc:
            log.error("Recorder error: %s", exc)

# ---------------------------------------------------------------------------
# BirdNet analysis  (consumer)
# ---------------------------------------------------------------------------

def analyse_file(analyzer: Analyzer, path: Path) -> dict | None:
    """
    Run BirdNet on one chunk.
    Returns the single highest-confidence detection, or None.
    """
    try:
        recording = Recording(
            analyzer,
            str(path),
            min_conf=MIN_CONFIDENCE,
        )
        recording.analyze()
    finally:
        path.unlink(missing_ok=True)   # always clean up

    if not recording.detections:
        return None

    top = max(recording.detections, key=lambda d: d["confidence"])
    return {
        "species":    top["scientific_name"],
        "confidence": round(float(top["confidence"]), 4),
    }

# ---------------------------------------------------------------------------
# Backend
# ---------------------------------------------------------------------------

def post_detection(species: str, confidence: float) -> None:
    payload = {
        "species":    species,
        "confidence": confidence,
        "detectedAt": datetime.now(timezone.utc).isoformat(),
        "device_id":  "pi-birdnet-001",
    }
    try:
        r = requests.post(
            BACKEND_URL,
            json=payload,
            headers={"X-Api-Key": API_KEY},
            timeout=10,
        )
        if r.status_code == 201:
            log.info("Posted: %s (%.0f%%)", species, confidence * 100)
        else:
            log.warning("Backend %d: %s", r.status_code, r.text[:200])
    except requests.RequestException as exc:
        log.error("POST failed: %s", exc)

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    log.info(
        "Starting — backend: %s, min confidence: %.0f%%",
        BACKEND_URL, MIN_CONFIDENCE * 100,
    )

    analyzer = Analyzer()

    recorder_thread = threading.Thread(target=_recorder, daemon=True, name="recorder")
    recorder_thread.start()

    while True:
        path = _audio_queue.get()
        detection = analyse_file(analyzer, path)

        if detection is None:
            log.info("Nothing detected above %.0f%%", MIN_CONFIDENCE * 100)
        else:
            log.info("Detection: %s (%.0f%%)", detection["species"], detection["confidence"] * 100)
            post_detection(detection["species"], detection["confidence"])


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log.info("Stopped.")