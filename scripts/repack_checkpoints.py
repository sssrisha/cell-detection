"""Repack PyTorch directory-format checkpoints into proper zip .pt files."""
import os
import shutil
import sys
import zipfile

CHECKPOINTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "checkpoints")


def repack(dir_path, zip_path):
    """Repack a PyTorch unzipped checkpoint directory into a proper .zip (.pt) file."""
    archive_name = os.path.basename(dir_path).replace(".pt", "")
    inner_dir = os.path.join(dir_path, archive_name)
    if not os.path.isdir(inner_dir):
        print(f"ERROR: Expected inner dir {inner_dir} not found")
        return False
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as zf:
        for root, dirs, files in os.walk(inner_dir):
            for f in files:
                full = os.path.join(root, f)
                arc_name = os.path.relpath(full, dir_path).replace(os.sep, "/")
                zf.write(full, arc_name)
    print(f"Repacked {dir_path} -> {zip_path} ({os.path.getsize(zip_path)} bytes)")
    return True


def main():
    for name in ["unet", "classifier"]:
        pt_path = os.path.join(CHECKPOINTS_DIR, f"{name}.pt")
        if os.path.isdir(pt_path):
            repacked = os.path.join(CHECKPOINTS_DIR, f"{name}_repacked.pt")
            if repack(pt_path, repacked):
                # Verify the repacked checkpoint loads
                import torch
                try:
                    cp = torch.load(repacked, map_location="cpu", weights_only=False)
                    if isinstance(cp, dict):
                        keys = list(cp.keys())[:5]
                    else:
                        keys = ["(not a dict)"]
                    print(f"  Verified {name}: type={type(cp).__name__}, keys={keys}")
                    # Replace the directory with the file
                    shutil.rmtree(pt_path)
                    shutil.move(repacked, pt_path)
                    print(f"  Replaced directory with file: {pt_path}")
                except Exception as e:
                    print(f"  ERROR loading repacked {name}: {e}")
                    os.remove(repacked)
        elif os.path.isfile(pt_path):
            print(f"{name}.pt is already a file, skipping")
        else:
            print(f"{name}.pt not found at {pt_path}")


if __name__ == "__main__":
    main()
