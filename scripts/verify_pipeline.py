"""Quick end-to-end verification of InferencePipeline on real & sample patches."""
import json
import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.pipeline import InferencePipeline


def main():
    pipeline = InferencePipeline(base_dir=BASE_DIR)
    print("Status payload:")
    print(json.dumps(pipeline.status_payload(), indent=2))

    # Test on real processed patches if available, else sample_data
    test_cases = []
    midog_dir = BASE_DIR.parent / "data" / "processed" / "midog_patches"
    pap_dir = BASE_DIR.parent / "data" / "processed" / "pap_patches"

    if midog_dir.is_dir():
        pos = sorted([f for f in os.listdir(midog_dir) if "pos" in f])
        if len(pos) > 1:
            test_cases.append(("mitosis", midog_dir / pos[1]))
        elif pos:
            test_cases.append(("mitosis", midog_dir / pos[0]))
    if pap_dir.is_dir():
        # Check pap_splits.csv for a label=1 patch
        pap_csv = BASE_DIR.parent / "data" / "processed" / "pap_splits.csv"
        found_pap = None
        if pap_csv.is_file():
            import csv
            with open(pap_csv, "r", encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    if str(row.get("label")) == "1":
                        cand = pap_dir / Path(row["image_path"]).name
                        if cand.is_file():
                            found_pap = cand
                            break
        if found_pap is None:
            files = sorted(os.listdir(pap_dir))
            if files:
                found_pap = pap_dir / files[0]
        if found_pap is not None:
            test_cases.append(("pap", found_pap))

    sample_dir = BASE_DIR / "sample_data" / "images"
    if not test_cases and sample_dir.is_dir():
        files = sorted(os.listdir(sample_dir))
        if files:
            test_cases.append(("mitosis", sample_dir / files[0]))

    for task, img_path in test_cases:
        img_bytes = img_path.read_bytes()
        for thr in (0.50, 0.25):
            res = pipeline.predict(
                upload_bytes=img_bytes,
                task=task,
                use_denoiser=True,
                include_gradcam=True,
                conf_threshold=thr,
            )
            print(
                f"\nTask={task} File={img_path.name} thr={thr}: "
                f"detections={res['detection_count']} time={res['inference_time_ms']}ms "
                f"gradcam={res['gradcam_generated']}"
            )
            for det in res["detections"][:5]:
                print(" ", det)


if __name__ == "__main__":
    main()
