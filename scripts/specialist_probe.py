"""Development-only local evidence. No decoded QR content or OCR text is retained."""

import argparse
import base64
import json
import subprocess
import time
from pathlib import Path

import cv2
from freeze_lab import gallery, images


def evidence(rgb):
    start = time.perf_counter()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    detected, _ = cv2.QRCodeDetector().detect(gray)
    qr_ms = 1000 * (time.perf_counter() - start)
    ok, png = cv2.imencode(".png", gray)
    if not ok:
        raise ValueError("Could not encode input")
    script = Path(__file__).with_name("windows_ocr.ps1")
    output = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-File", str(script)],
        input=base64.b64encode(png) + b"\n",
        capture_output=True,
        check=True,
        timeout=25,
    )
    return {
        "qr_candidate": bool(detected),
        "qr_ms": round(qr_ms, 1),
        **json.loads(output.stdout),
        "total_ms": round(1000 * (time.perf_counter() - start), 1),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--id", type=int, default=27)
    args = parser.parse_args()
    ref, rows, test = gallery()
    dev = [r for r, t in zip(rows, test, strict=True) if not t and r["id"] == args.id]
    if len(dev) != 1:
        parser.error("Choose a single development image")
    print(json.dumps(evidence(next(images(ref, dev, 1280)))))
