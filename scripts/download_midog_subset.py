"""MIDOG++ 40-Image Subset Downloader.

Downloads the first --limit 40 .tiff slides listed in MIDOG++.json from the
MIDOG++ Figshare collection into data/midog_images/ using:
1. Primary method: Parsing the official DeepMicroscopy/MIDOGpp Setup.ipynb
2. Secondary method: Paginated Figshare v2 Collection API (page_size=1000)

Handles Figshare 302 redirect to AWS S3 without authorization header conflict.
"""

import argparse
import ast
import json
import os
import re
import sys
import time
from pathlib import Path
import requests
from tqdm import tqdm

FIGSHARE_COLLECTION_ID = 6615571
SETUP_IPYNB_URL = "https://raw.githubusercontent.com/DeepMicroscopy/MIDOGpp/main/Setup.ipynb"
USER_AGENTS = [
    "Mozilla/5.0",
    "Wget/1.21.3",
    "curl/8.4.0",
    "MIDOG-Downloader/1.0"
]


def resolve_data_dir() -> Path:
    """Finds the base data directory (either data/ or ../data/)."""
    if Path("data").exists() and Path("data").is_dir():
        return Path("data").resolve()
    if Path("../data").exists() and Path("../data").is_dir():
        return Path("../data").resolve()
    if Path("../../data").exists() and Path("../../data").is_dir():
        return Path("../../data").resolve()
    return Path("data").resolve()


def find_midog_json(custom_path: str = None) -> Path:
    """Locates MIDOG++.json or midog.json in data/ or ../data/."""
    candidates = []
    if custom_path:
        candidates.append(Path(custom_path))

    data_dir = resolve_data_dir()
    candidates.extend([
        data_dir / "MIDOG++.json",
        data_dir / "midog.json",
        Path("data/MIDOG++.json"),
        Path("../data/MIDOG++.json")
    ])

    for p in candidates:
        if p.exists() and p.is_file():
            return p.resolve()

    raise FileNotFoundError(
        "Could not find MIDOG++.json or midog.json. "
        "Please specify path with --json-path"
    )


def resolve_output_dir(custom_path: str = None) -> Path:
    """Resolves target midog_images output directory."""
    if custom_path:
        out = Path(custom_path).resolve()
    else:
        data_dir = resolve_data_dir()
        out = data_dir / "midog_images"

    out.mkdir(parents=True, exist_ok=True)
    return out.resolve()


def get_target_filenames(json_path: Path, limit: int = 40) -> list:
    """Extracts first `limit` image filenames from COCO JSON."""
    with open(json_path, "r", encoding="utf-8") as f:
        coco_data = json.load(f)

    images = coco_data.get("images", [])
    if not images:
        raise ValueError(f"No 'images' entry found in {json_path}")

    # Sort deterministically by file_name (e.g. 001.tiff ... 040.tiff)
    sorted_images = sorted(images, key=lambda x: str(x.get("file_name", "")))
    target_files = [img["file_name"] for img in sorted_images[:limit]]
    return target_files


def fetch_mapping_from_setup_ipynb(target_files: set) -> dict:
    """Primary Method: Parse official Setup.ipynb from GitHub repo for exact Figshare file IDs."""
    print("Method 1 (Primary): Fetching file mapping from official Setup.ipynb...")
    headers = {"User-Agent": "Mozilla/5.0"}
    file_map = {}

    try:
        resp = requests.get(SETUP_IPYNB_URL, headers=headers, timeout=20)
        resp.raise_for_status()
        nb = resp.json()

        cells = nb.get("cells", [])
        for cell in cells:
            source = "".join(cell.get("source", []))
            if "filename" in source and ".tiff" in source:
                start_idx = source.find("{")
                end_idx = source.rfind("}")
                if start_idx != -1 and end_idx != -1:
                    dict_str = source[start_idx:end_idx + 1]
                    try:
                        raw_dict = ast.literal_eval(dict_str)
                        for fid, fname in raw_dict.items():
                            if fname in target_files:
                                file_map[fname] = f"https://ndownloader.figshare.com/files/{fid}"
                    except Exception:
                        matches = re.findall(r"['\"](\d+)['\"]\s*:\s*['\"]([^'\"]+\.tiff?)['\"]", dict_str)
                        for fid, fname in matches:
                            if fname in target_files:
                                file_map[fname] = f"https://ndownloader.figshare.com/files/{fid}"

            if len(file_map) >= len(target_files):
                break

        if file_map:
            print(f"Setup.ipynb parsed successfully! Matched {len(file_map)}/{len(target_files)} target files.")
        else:
            print("Notice: No matching filenames extracted from Setup.ipynb.")

    except Exception as e:
        print(f"Notice: Failed to fetch/parse Setup.ipynb: {e}")

    return file_map


def fetch_mapping_from_paginated_api(target_files: set, existing_map: dict) -> dict:
    """Secondary Method: Paginated Figshare v2 API (loops page += 1 with page_size=1000)."""
    needed = target_files - set(existing_map.keys())
    if not needed:
        return existing_map

    print(f"\nMethod 2 (Paginated API): Querying Figshare v2 API for remaining {len(needed)} file(s)...")
    headers = {"User-Agent": "Mozilla/5.0"}
    page = 1
    page_size = 100
    matched_articles = []

    try:
        while True:
            url = f"https://api.figshare.com/v2/collections/{FIGSHARE_COLLECTION_ID}/articles?page={page}&page_size={page_size}"
            resp = requests.get(url, headers=headers, timeout=20)
            if resp.status_code != 200:
                break
            articles = resp.json()
            if not articles:
                break

            for art in articles:
                title = art.get("title", "")
                art_id = art.get("id")
                for fname in needed:
                    if fname in title or fname.replace(".tiff", "") in title:
                        matched_articles.append((art_id, fname))

            page += 1
            if page > 20:
                break

        for art_id, fname in matched_articles:
            if fname in existing_map:
                continue
            f_url = f"https://api.figshare.com/v2/articles/{art_id}/files"
            f_resp = requests.get(f_url, headers=headers, timeout=15)
            if f_resp.status_code == 200:
                files_list = f_resp.json()
                for item in files_list:
                    item_name = item.get("name")
                    dl_url = item.get("download_url") or f"https://ndownloader.figshare.com/files/{item.get('id')}"
                    if item_name == fname or (item_name in needed and item_name not in existing_map):
                        existing_map[item_name] = dl_url

    except Exception as e:
        print(f"Notice: Paginated Figshare API encountered error: {e}")

    return existing_map


def download_figshare_file(url: str, dest_path: Path, max_retries: int = 3, chunk_size: int = 1024 * 1024) -> bool:
    """Downloads Figshare file handling 302 S3 signed redirect properly with retry logic."""
    temp_path = dest_path.with_suffix(dest_path.suffix + ".part")

    for attempt in range(1, max_retries + 1):
        try:
            s3_download_url = None
            # Try user agents to avoid AWS WAF challenge on automated download endpoints
            for ua in USER_AGENTS:
                try:
                    r_redirect = requests.get(url, headers={"User-Agent": ua}, allow_redirects=False, timeout=20)
                    if r_redirect.status_code in (301, 302, 303, 307, 308):
                        s3_download_url = r_redirect.headers.get("Location")
                        break
                    elif r_redirect.status_code == 200:
                        s3_download_url = url
                        break
                except Exception:
                    continue

            if not s3_download_url:
                raise RuntimeError("Could not resolve redirect location from Figshare.")

            # Download from S3 location without headers that invalidate the AWS signature
            with requests.get(s3_download_url, stream=True, timeout=40) as r:
                r.raise_for_status()
                total_size = int(r.headers.get("content-length", 0))

                with open(temp_path, "wb") as f, tqdm(
                    desc=dest_path.name,
                    total=total_size,
                    unit="iB",
                    unit_scale=True,
                    unit_divisor=1024,
                    leave=False
                ) as pbar:
                    for chunk in r.iter_content(chunk_size=chunk_size):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))

            # Verify downloaded size
            if temp_path.exists() and temp_path.stat().st_size > 1024:
                temp_path.rename(dest_path)
                return True
            else:
                raise RuntimeError(f"Downloaded file {dest_path.name} was truncated or empty.")

        except Exception as e:
            print(f"\n[Attempt {attempt}/{max_retries}] Download error for {dest_path.name}: {e}")
            if temp_path.exists():
                try:
                    temp_path.unlink()
                except Exception:
                    pass
            if attempt < max_retries:
                time.sleep(2 * attempt)
            else:
                return False


def main():
    parser = argparse.ArgumentParser(description="Download MIDOG++ 40-image subset from Figshare")
    parser.add_argument("--limit", type=int, default=40, help="Number of .tiff images to download (default: 40)")
    parser.add_argument("--json-path", type=str, default=None, help="Path to MIDOG++.json or midog.json")
    parser.add_argument("--output-dir", type=str, default=None, help="Target output folder")
    parser.add_argument("--dry-run", action="store_true", help="Print file mapping without downloading")
    args = parser.parse_args()

    json_file = find_midog_json(args.json_path)
    print(f"Using COCO annotation file: {json_file}")

    target_files = get_target_filenames(json_file, limit=args.limit)
    print(f"Selected {len(target_files)} target images: {target_files[:3]} ... {target_files[-1]}")

    out_dir = resolve_output_dir(args.output_dir)
    print(f"Target download folder: {out_dir}")

    # Check already downloaded files (> 100 KB)
    already_downloaded = [f for f in target_files if (out_dir / f).exists() and (out_dir / f).stat().st_size > 100_000]
    pending_files = [f for f in target_files if f not in already_downloaded]
    print(f"Status: {len(already_downloaded)}/{len(target_files)} already downloaded. {len(pending_files)} remaining.")

    if not pending_files:
        print("All target .tiff files are already downloaded!")
        return

    # Method 1: Official Setup.ipynb
    file_map = fetch_mapping_from_setup_ipynb(set(target_files))

    # Method 2: Fallback to Paginated Figshare API if any remain
    if len(file_map) < len(target_files):
        file_map = fetch_mapping_from_paginated_api(set(target_files), file_map)

    # Sanity check: Print first 3 resolved (filename, url) pairs
    resolved_pairs = [(f, file_map[f]) for f in target_files if f in file_map]
    print("\n--- Sanity Check: First 3 Resolved (Filename, URL) Pairs ---")
    for fname, url in resolved_pairs[:3]:
        print(f"  {fname} -> {url}")
    print("----------------------------------------------------------\n")

    if args.dry_run:
        print("[Dry Run] Mapping successful. Exiting without downloading.")
        return

    # Download pending files
    success_count = len(already_downloaded)
    for fname in pending_files:
        if fname not in file_map:
            print(f"Warning: No download URL resolved for {fname}. Skipping.")
            continue

        dl_url = file_map[fname]
        dest = out_dir / fname
        print(f"Downloading [{success_count + 1}/{len(target_files)}] {fname}...")
        if download_figshare_file(dl_url, dest):
            success_count += 1
            print(f"  -> Saved {fname} ({dest.stat().st_size / (1024*1024):.1f} MB)")
        else:
            print(f"  -> Failed to download {fname}")

    print(f"\nDownload process complete: {success_count}/{len(target_files)} files ready in {out_dir}")


if __name__ == "__main__":
    main()
