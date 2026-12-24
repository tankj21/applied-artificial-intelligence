param([string]$Python = "python")

$ErrorActionPreference = "Stop"
$previousYoloConfig = $env:YOLO_CONFIG_DIR
$env:YOLO_CONFIG_DIR = Join-Path $PSScriptRoot ".venv"
Push-Location -LiteralPath $PSScriptRoot
try {
    $venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
    if (-not (Test-Path -LiteralPath $venvPython)) {
        & $Python -m venv --system-site-packages .venv
        if ($LASTEXITCODE -ne 0) { throw "Virtual environment creation failed." }
    }
    & $venvPython -m pip install --disable-pip-version-check -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed." }
    & $venvPython -c "import cv2, torch, torchvision, ultralytics, lap; print('OpenCV', cv2.__version__, 'Torch', torch.__version__, 'CUDA', torch.cuda.is_available(), 'YOLO', ultralytics.__version__)"
    if ($LASTEXITCODE -ne 0) { throw "Dependency import check failed." }
} finally {
    Pop-Location
    $env:YOLO_CONFIG_DIR = $previousYoloConfig
}
