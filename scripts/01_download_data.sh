#!/usr/bin/env bash
# ============================================================
# 01_download_data.sh — Download PTB-XL from PhysioNet
# ============================================================
# Usage: bash scripts/01_download_data.sh
# Requires: wget or curl

set -e

DATA_DIR="data/ptb-xl"
PTBXL_URL="https://physionet.org/files/ptb-xl/1.0.3/"
PTBXLPLUS_URL="https://physionet.org/files/ptb-xl-plus/1.0.1/"

echo "=============================================="
echo " Heart Reader — PTB-XL Data Download"
echo "=============================================="
echo ""

# Check for wget or curl
if command -v wget &> /dev/null; then
    DOWNLOADER="wget -r -N -c -np --no-check-certificate"
elif command -v curl &> /dev/null; then
    DOWNLOADER="curl -LO"
else
    echo "ERROR: Neither wget nor curl found. Please install one."
    exit 1
fi

mkdir -p "$DATA_DIR"

echo "[1/3] Downloading PTB-XL v1.0.3 (100Hz signals)..."
echo "     Source: $PTBXL_URL"
echo "     NOTE: This is ~1.7GB. It may take a while."
echo ""

# Download with wget recursive (PhysioNet recommended method)
cd "$DATA_DIR"

wget -r -N -c -np --no-check-certificate \
    "$PTBXL_URL" \
    -P . \
    --reject "index.html*" \
    2>&1 | tail -5

echo ""
echo "[2/3] Organizing directory structure..."

# PhysioNet wget creates nested dirs — flatten to expected structure
if [ -d "physionet.org/files/ptb-xl/1.0.3/" ]; then
    cp -r physionet.org/files/ptb-xl/1.0.3/* .
    rm -rf physionet.org
    echo "     Flattened PhysioNet directory structure."
fi

echo ""
echo "[3/3] Verifying key files..."

FILES_TO_CHECK=(
    "ptbxl_database.csv"
    "scp_statements.csv"
    "records100"
)

ALL_OK=true
for f in "${FILES_TO_CHECK[@]}"; do
    if [ -e "$f" ]; then
        echo "     ✓ $f"
    else
        echo "     ✗ MISSING: $f"
        ALL_OK=false
    fi
done

echo ""
if [ "$ALL_OK" = true ]; then
    echo "✅ Download complete! All required files present."
    echo "   Data directory: $(pwd)"
else
    echo "⚠️  Some files are missing. Check the download and retry."
    echo "   You can also download manually from:"
    echo "   https://physionet.org/content/ptb-xl/1.0.3/"
fi

echo ""
echo "Next step: python scripts/02_preprocess.py"
