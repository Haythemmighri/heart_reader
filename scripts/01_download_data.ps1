# ============================================================
# 01_download_data.ps1 — Download PTB-XL on Windows
# Run from HEART_READER folder:
#   powershell -ExecutionPolicy Bypass -File scripts/01_download_data.ps1
# ============================================================

$DATA_DIR = "data\ptb-xl"
$BASE_URL = "https://physionet.org/files/ptb-xl/1.0.3"

Write-Host "==============================================" -ForegroundColor Cyan
Write-Host " Heart Reader — PTB-XL Data Download (Windows)" -ForegroundColor Cyan
Write-Host "==============================================" -ForegroundColor Cyan
Write-Host ""

# Create directories
New-Item -ItemType Directory -Force -Path $DATA_DIR | Out-Null
New-Item -ItemType Directory -Force -Path "$DATA_DIR\records100" | Out-Null

Write-Host "[1/3] Downloading core CSV files..." -ForegroundColor Yellow

$core_files = @(
    "ptbxl_database.csv",
    "scp_statements.csv"
)

foreach ($file in $core_files) {
    $url  = "$BASE_URL/$file"
    $dest = "$DATA_DIR\$file"
    if (Test-Path $dest) {
        Write-Host "  SKIP (exists): $file" -ForegroundColor Gray
    } else {
        Write-Host "  Downloading: $file"
        try {
            Invoke-WebRequest -Uri $url -OutFile $dest -UseBasicParsing
            Write-Host "  OK: $file" -ForegroundColor Green
        } catch {
            Write-Host "  FAILED: $file — $_" -ForegroundColor Red
        }
    }
}

Write-Host ""
Write-Host "[2/3] Downloading 100Hz ECG records (this will take a while ~1.7GB)..." -ForegroundColor Yellow
Write-Host "  Tip: The records are split into subfolders 00000-21837" -ForegroundColor Gray
Write-Host ""

# PhysioNet stores records in subfolders like records100/00000/
# We'll download using wget via Python (cross-platform)
$python_downloader = @"
import os, urllib.request, urllib.error

BASE_URL = 'https://physionet.org/files/ptb-xl/1.0.3'
DATA_DIR = r'data/ptb-xl'

print('Downloading file list...')

# Download the RECORDS file which lists all signal files
records_url = f'{BASE_URL}/RECORDS'
try:
    with urllib.request.urlopen(records_url) as r:
        records = r.read().decode().strip().split('\n')
    print(f'Found {len(records)} record entries')
except Exception as e:
    print(f'Could not get RECORDS list: {e}')
    print('Trying manual folder structure...')
    # Generate expected file paths
    records = []
    for i in range(0, 21838, 1000):
        folder = f'{i:05d}'
        for j in range(i, min(i+1000, 21838)):
            records.append(f'records100/{folder}/{j:05d}_lr')

downloaded = 0
skipped = 0
failed = 0

for record in records:
    # Each record has a .hea and .dat file
    for ext in ['.hea', '.dat']:
        url      = f'{BASE_URL}/{record}{ext}'
        local    = os.path.join(DATA_DIR, record + ext)
        local_dir = os.path.dirname(local)
        
        os.makedirs(local_dir, exist_ok=True)
        
        if os.path.exists(local):
            skipped += 1
            continue
        
        try:
            urllib.request.urlretrieve(url, local)
            downloaded += 1
            if downloaded % 500 == 0:
                print(f'  Progress: {downloaded} files downloaded ({failed} failed, {skipped} skipped)')
        except urllib.error.HTTPError as e:
            failed += 1
        except Exception as e:
            failed += 1

print(f'Done! Downloaded: {downloaded}, Skipped: {skipped}, Failed: {failed}')
"@

$python_downloader | python -

Write-Host ""
Write-Host "[3/3] Verifying files..." -ForegroundColor Yellow

$check_files = @(
    "data\ptb-xl\ptbxl_database.csv",
    "data\ptb-xl\scp_statements.csv"
)

$all_ok = $true
foreach ($f in $check_files) {
    if (Test-Path $f) {
        Write-Host "  OK: $f" -ForegroundColor Green
    } else {
        Write-Host "  MISSING: $f" -ForegroundColor Red
        $all_ok = $false
    }
}

Write-Host ""
if ($all_ok) {
    Write-Host "Download complete! Run next step:" -ForegroundColor Green
    Write-Host "  python scripts/02_preprocess.py" -ForegroundColor White
} else {
    Write-Host "Some files missing. See manual download instructions below." -ForegroundColor Red
    Write-Host ""
    Write-Host "MANUAL DOWNLOAD OPTION:" -ForegroundColor Yellow
    Write-Host "  1. Go to: https://physionet.org/content/ptb-xl/1.0.3/"
    Write-Host "  2. Click 'Files' tab"
    Write-Host "  3. Download the ZIP (~1.8GB)"
    Write-Host "  4. Extract into: data\ptb-xl\"
}
