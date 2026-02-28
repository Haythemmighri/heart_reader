"""
download_ptbxl.py — Cross-platform PTB-XL downloader (works on Windows, Linux, Mac)

Run from the HEART_READER folder:
    python scripts/download_ptbxl.py

Options:
    python scripts/download_ptbxl.py --check-only    # just verify existing files
    python scripts/download_ptbxl.py --fast          # download only first 1000 records (for testing)
"""

import os
import sys
import argparse
import urllib.request
import urllib.error
import time
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
BASE_URL = "https://physionet.org/files/ptb-xl/1.0.3"
DATA_DIR = Path("data/ptb-xl")
TOTAL_RECORDS = 21837


def download_file(url: str, dest: Path, retries: int = 3) -> bool:
    """Download a single file with retry logic."""
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and dest.stat().st_size > 0:
        return True  # Already downloaded

    for attempt in range(retries):
        try:
            urllib.request.urlretrieve(url, dest)
            return True
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False  # File doesn't exist on server
            if attempt < retries - 1:
                time.sleep(1)
        except Exception:
            if attempt < retries - 1:
                time.sleep(1)
    return False


def download_core_files():
    """Download the essential CSV metadata files."""
    print("\n[1/3] Downloading metadata files...")

    files = {
        "ptbxl_database.csv": "Main database with ECG metadata and labels",
        "scp_statements.csv": "SCP diagnostic code descriptions",
        "RECORDS":            "List of all record filenames",
    }

    for filename, desc in files.items():
        dest = DATA_DIR / filename
        url  = f"{BASE_URL}/{filename}"

        if dest.exists():
            print(f"  SKIP (exists): {filename}")
            continue

        print(f"  Downloading: {filename}  ({desc})")
        ok = download_file(url, dest)
        if ok:
            size_kb = dest.stat().st_size // 1024
            print(f"  OK ({size_kb} KB)")
        else:
            print(f"  FAILED: {filename}")
            return False

    return True


def get_record_list() -> list:
    """Read RECORDS file to get all signal file paths."""
    records_path = DATA_DIR / "RECORDS"

    if not records_path.exists():
        print("  RECORDS file not found, generating file list...")
        # Fallback: generate expected paths
        records = []
        for i in range(1, TOTAL_RECORDS + 1):
            folder = f"{((i-1)//1000)*1000:05d}"
            records.append(f"records100/{folder}/{i:05d}_lr")
        return records

    with open(records_path) as f:
        lines = [l.strip() for l in f if l.strip()]

    # Filter to only 100Hz (lr) records
    lr_records = [l for l in lines if "_lr" in l or "records100" in l]

    # If RECORDS doesn't separate by Hz, filter manually
    if not lr_records:
        lr_records = [l for l in lines if l.startswith("records100")]

    print(f"  Found {len(lr_records)} x 100Hz record entries")
    return lr_records


def download_signals(records: list, fast_mode: bool = False):
    """Download all .hea and .dat waveform files."""
    print("\n[2/3] Downloading ECG signal files (100Hz)...")

    if fast_mode:
        records = records[:500]
        print(f"  FAST MODE: downloading first 500 records only")

    total   = len(records) * 2  # .hea + .dat per record
    done    = 0
    skipped = 0
    failed  = 0
    start   = time.time()

    for i, record in enumerate(records):
        for ext in [".hea", ".dat"]:
            url   = f"{BASE_URL}/{record}{ext}"
            dest  = DATA_DIR / (record + ext)

            if dest.exists() and dest.stat().st_size > 0:
                skipped += 1
                done += 1
                continue

            ok = download_file(url, dest)
            done += 1
            if ok:
                pass
            else:
                failed += 1

        # Progress bar
        if (i + 1) % 100 == 0 or i == len(records) - 1:
            elapsed = time.time() - start
            pct     = (i + 1) / len(records) * 100
            eta     = (elapsed / (i + 1)) * (len(records) - i - 1)
            bar     = "█" * int(pct // 5) + "░" * (20 - int(pct // 5))
            print(
                f"\r  [{bar}] {pct:5.1f}%  "
                f"{i+1}/{len(records)} records  "
                f"ETA: {eta/60:.1f}min  "
                f"Failed: {failed}",
                end="", flush=True
            )

    print()  # Newline after progress bar
    print(f"\n  Downloaded: {done - skipped - failed}")
    print(f"  Skipped (existing): {skipped}")
    print(f"  Failed: {failed}")


def verify_download() -> bool:
    """Check all critical files exist."""
    print("\n[3/3] Verifying download...")

    critical = [
        DATA_DIR / "ptbxl_database.csv",
        DATA_DIR / "scp_statements.csv",
    ]

    all_ok = True
    for f in critical:
        if f.exists() and f.stat().st_size > 0:
            size_kb = f.stat().st_size // 1024
            print(f"  OK  {f.name}  ({size_kb} KB)")
        else:
            print(f"  MISSING: {f}")
            all_ok = False

    # Count signal files
    records_dir = DATA_DIR / "records100"
    if records_dir.exists():
        hea_files = list(records_dir.rglob("*.hea"))
        dat_files = list(records_dir.rglob("*.dat"))
        print(f"  Signal files: {len(hea_files)} .hea  |  {len(dat_files)} .dat")

        if len(hea_files) < 100:
            print("  WARNING: Very few signal files. Download may be incomplete.")
    else:
        print("  WARNING: records100/ folder not found")
        all_ok = False

    return all_ok


def main():
    parser = argparse.ArgumentParser(description="Download PTB-XL dataset")
    parser.add_argument("--check-only", action="store_true", help="Only verify existing files")
    parser.add_argument("--fast",       action="store_true", help="Download only first 500 records (testing)")
    args = parser.parse_args()

    print("=" * 55)
    print("  Heart Reader — PTB-XL Downloader (Python)")
    print("=" * 55)
    print(f"  Target directory: {DATA_DIR.absolute()}")

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if args.check_only:
        verify_download()
        return

    # Step 1: Core CSV files
    ok = download_core_files()
    if not ok:
        print("\nERROR: Could not download metadata. Check your internet connection.")
        print("Manual download: https://physionet.org/content/ptb-xl/1.0.3/")
        sys.exit(1)

    # Step 2: Signal files
    records = get_record_list()
    download_signals(records, fast_mode=args.fast)

    # Step 3: Verify
    ok = verify_download()

    print()
    if ok:
        print("=" * 55)
        print("  Download complete!")
        print("  Next step:  python scripts/02_preprocess.py")
        print("=" * 55)
    else:
        print("=" * 55)
        print("  Download incomplete. Alternatives:")
        print("  1. Re-run this script (it skips existing files)")
        print("  2. Manual download ZIP from PhysioNet:")
        print("     https://physionet.org/content/ptb-xl/1.0.3/")
        print("     Extract into:  data\\ptb-xl\\")
        print("=" * 55)


if __name__ == "__main__":
    main()
