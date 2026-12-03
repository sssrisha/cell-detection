"""Verify FastAPI server endpoints and frontend assets end-to-end."""
import json
import subprocess
import sys
import time
from pathlib import Path

import requests

BASE_DIR = Path(__file__).resolve().parent.parent
PORT = 8765
BASE_URL = f"http://127.0.0.1:{PORT}"


def main():
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", str(PORT)],
        cwd=str(BASE_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        # Wait up to 20s for /api/health
        ready = False
        for _ in range(40):
            try:
                r = requests.get(f"{BASE_URL}/api/health", timeout=1)
                if r.status_code == 200:
                    ready = True
                    break
            except Exception:
                time.sleep(0.5)
        if not ready:
            proc.terminate()
            out, _ = proc.communicate(timeout=5)
            raise RuntimeError(f"Uvicorn server did not become ready in time. Output:\n{out.decode('utf-8', errors='replace')}")

        r_home = requests.get(f"{BASE_URL}/", timeout=5)
        assert r_home.status_code == 200 and "Pathology Review Workstation" in r_home.text
        r_css = requests.get(f"{BASE_URL}/static/style.css", timeout=5)
        assert r_css.status_code == 200
        r_js = requests.get(f"{BASE_URL}/static/app.js", timeout=5)
        assert r_js.status_code == 200

        r_health = requests.get(f"{BASE_URL}/api/health", timeout=5)
        assert r_health.status_code == 200
        assert r_health.json()["inference_available"] is True

        r_status = requests.get(f"{BASE_URL}/api/models/status", timeout=5)
        assert r_status.status_code == 200
        assert r_status.json()["ready"] is True

        patch_path = BASE_DIR.parent / "data" / "processed" / "midog_patches" / "midog_002_pos_0001.png"
        with open(patch_path, "rb") as fh:
            r_pred = requests.post(
                f"{BASE_URL}/api/predict",
                files={"file": ("midog_002_pos_0001.png", fh, "image/png")},
                data={
                    "task": "mitosis",
                    "use_denoiser": "true",
                    "include_gradcam": "true",
                    "conf_threshold": "0.50",
                },
                timeout=25,
            )
        assert r_pred.status_code == 200, r_pred.text
        body = r_pred.json()
        print("HOME/STATIC: 200 OK")
        print("HEALTH:", json.dumps(r_health.json()))
        print("STATUS READY:", r_status.json()["ready"])
        summary = {k: v for k, v in body.items() if k not in ("gradcam_image", "denoised_image")}
        summary["has_gradcam"] = bool(body.get("gradcam_image"))
        summary["has_denoised"] = bool(body.get("denoised_image"))
        print("PREDICT:", json.dumps(summary))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
