"""
Download all 12 phishing email datasets for ECCT 2026 paper.

Dataset Sources:
  1. Kaggle: naserabdullahalam/phishing-email-dataset
     Contains: Enron, Ling, CEAS, Nazario, Nigerian Fraud, SpamAssassin (~82.5K emails)
  2. Kaggle: subhajournal/phishingemails  
     Contains: PhishingEmailData, phishing_email, spamResults, TREC datasets

Usage:
  Option A (Kaggle API - recommended):
    1. pip install kaggle
    2. Place kaggle.json in ~/.kaggle/
    3. python download_datasets.py --method kaggle

  Option B (Manual):
    1. Download from the URLs below
    2. Extract into ./datasets/
    3. python download_datasets.py --method verify
"""

import os
import sys
import zipfile
import argparse
import glob


DATASET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets")

# The 12 expected CSV files from the paper
EXPECTED_FILES = [
    "Assassin.csv",       # SpamAssassin corpus
    "CEAS 08.csv",        # CEAS 2008 spam/phishing
    "Enron.csv",          # Enron email corpus
    "Ling.csv",           # Ling-Spam corpus
    "Nazario.csv",        # Jose Nazario phishing corpus
    "Nigerian Fraud.csv", # Nigerian 419 fraud emails
    "PhishingEmailData.csv",
    "phishing_email.csv",
    "spamResults.csv",
    "TREC 05.csv",        # TREC 2005 spam track
    "TREC 06.csv",        # TREC 2006 spam track
    "TREC 07.csv",        # TREC 2007 spam track
]

# Kaggle dataset slugs to try
KAGGLE_DATASETS = [
    "naserabdullahalam/phishing-email-dataset",
    "subhajournal/phishingemails",
    "ethancrasto/phishing-email-dataset-v2",
]


def download_kaggle(slug, dest):
    """Download a Kaggle dataset."""
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        print(f"📥 Downloading {slug}...")
        api.dataset_download_files(slug, path=dest, unzip=True)
        print(f"✅ Downloaded {slug}")
        return True
    except Exception as e:
        print(f"⚠️  Failed to download {slug}: {e}")
        return False


def find_csvs(root):
    """Recursively find all CSV files under root."""
    found = {}
    for path in glob.glob(os.path.join(root, "**", "*.csv"), recursive=True):
        name = os.path.basename(path)
        found[name] = path
    return found


def flatten_to_dataset_dir(root, dest):
    """Move all found CSVs into dest directory."""
    os.makedirs(dest, exist_ok=True)
    csvs = find_csvs(root)
    moved = 0
    for name, src_path in csvs.items():
        dst_path = os.path.join(dest, name)
        if src_path != dst_path:
            import shutil
            shutil.copy2(src_path, dst_path)
            moved += 1
    print(f"📁 Moved {moved} CSV files to {dest}")


def verify_datasets():
    """Check which datasets are present."""
    print(f"\n🔍 Verifying datasets in: {DATASET_DIR}")
    found = find_csvs(DATASET_DIR)
    
    present = []
    missing = []
    for f in EXPECTED_FILES:
        if f in found:
            size_mb = os.path.getsize(found[f]) / (1024 * 1024)
            present.append((f, size_mb))
            print(f"  ✅ {f} ({size_mb:.1f} MB)")
        else:
            missing.append(f)
            print(f"  ❌ {f} — MISSING")
    
    print(f"\n📊 Found: {len(present)}/{len(EXPECTED_FILES)} datasets")
    
    if missing:
        print(f"\n⚠️  Missing {len(missing)} files:")
        for f in missing:
            print(f"    - {f}")
        print("\n💡 Manual download options:")
        print("   1. https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset")
        print("   2. https://www.kaggle.com/datasets/subhajournal/phishingemails")
        print("   3. https://doi.org/10.6084/m9.figshare.24952503")
        print(f"\n   Extract CSV files into: {DATASET_DIR}")
    else:
        print("\n🎉 All 12 datasets are present!")
    
    return missing


def main():
    parser = argparse.ArgumentParser(description="Download phishing email datasets")
    parser.add_argument("--method", choices=["kaggle", "verify", "manual"],
                        default="verify",
                        help="Download method (default: verify)")
    args = parser.parse_args()
    
    os.makedirs(DATASET_DIR, exist_ok=True)
    
    if args.method == "kaggle":
        # Download from Kaggle
        tmp_dir = os.path.join(DATASET_DIR, "_tmp_download")
        os.makedirs(tmp_dir, exist_ok=True)
        
        for slug in KAGGLE_DATASETS:
            download_kaggle(slug, tmp_dir)
        
        # Flatten all CSVs into dataset dir
        flatten_to_dataset_dir(tmp_dir, DATASET_DIR)
        
        # Verify
        verify_datasets()
        
    elif args.method == "verify":
        missing = verify_datasets()
        if missing:
            sys.exit(1)
    
    elif args.method == "manual":
        print("📋 Manual Download Instructions:")
        print("=" * 60)
        print(f"\n1. Download from these sources:")
        print(f"   • https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset")
        print(f"   • https://www.kaggle.com/datasets/subhajournal/phishingemails")
        print(f"\n2. Extract all CSV files into:")
        print(f"   {DATASET_DIR}")
        print(f"\n3. Run verification:")
        print(f"   python download_datasets.py --method verify")
        print(f"\nExpected files:")
        for f in EXPECTED_FILES:
            print(f"   - {f}")


if __name__ == "__main__":
    main()
