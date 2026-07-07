# setup_env.ps1 — one-shot local environment for FPGA.ipynb
# Run from the luke/ directory: .\setup_env.ps1
# Requirements: uv installed (already present), Python 3.11 available via Astral

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Write-Host "=== Creating virtual environment with Python 3.11 ===" -ForegroundColor Cyan
uv venv .venv --python "3.11"

Write-Host "`n=== Activating environment ===" -ForegroundColor Cyan
& .\.venv\Scripts\Activate.ps1

Write-Host "`n=== Installing PyTorch 2.x with CUDA 12.4 ===" -ForegroundColor Cyan
# Driver 581.83 / CUDA 13.0 is backward-compatible with PyTorch cu124 wheels
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

Write-Host "`n=== Installing ML + notebook dependencies ===" -ForegroundColor Cyan
uv pip install `
    timm `
    opencv-python `
    scikit-learn `
    pandas `
    matplotlib `
    Pillow `
    tqdm `
    joblib `
    jupyter `
    ipykernel

Write-Host "`n=== Registering kernel with Jupyter ===" -ForegroundColor Cyan
python -m ipykernel install --user --name all_classifier --display-name "ALL Classifier (py3.11)"

Write-Host "`n=== Verifying CUDA is visible ===" -ForegroundColor Cyan
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"

Write-Host "`n=== Done. To launch the notebook: ===" -ForegroundColor Green
Write-Host "  .\.venv\Scripts\Activate.ps1" -ForegroundColor Yellow
Write-Host "  jupyter notebook FPGA.ipynb" -ForegroundColor Yellow
