param(
    [string]$VenvDir = "",
    [string]$BuildWorkDir = ""
)

$ErrorActionPreference = "Stop"
$PackDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $VenvDir) { $VenvDir = Join-Path $PackDir ".venv" }
if (-not $BuildWorkDir) { $BuildWorkDir = Join-Path $PackDir "build" }
$PyExe = Join-Path $VenvDir "Scripts\python.exe"

if (-not (Test-Path $PyExe)) {
    Write-Host "[Setup] Creating clean lightweight venv at $VenvDir ..."
    uv venv $VenvDir --python 3.14
    uv pip install --python $PyExe onnxruntime tokenizers numpy pywebview pyinstaller
}

$ModelSrcDir = Join-Path $PackDir "model"
$OnnxFiles = Get-ChildItem -Path $ModelSrcDir -Filter "*.onnx" -ErrorAction SilentlyContinue
if (-not $OnnxFiles -or $OnnxFiles.Count -eq 0) {
    throw "Missing ONNX model files in $ModelSrcDir. Please run export_onnx.py first."
}

$DistDir = Join-Path $PackDir "dist"
$TargetAppDir = Join-Path $DistDir "scutie"
$TargetModelDir = Join-Path $TargetAppDir "model"
$IconPath = Join-Path $PackDir "scutie.ico"

$PyInstallerArgs = @(
    "-m", "PyInstaller",
    "--onedir",
    "--noconsole",
    "--name", "scutie",
    "--noconfirm",
    "--clean",
    "--paths", $PackDir,
    "--distpath", $DistDir,
    "--workpath", $BuildWorkDir,
    "--specpath", $BuildWorkDir,
    "--exclude-module", "tkinter",
    "--collect-all", "onnxruntime",
    "--collect-all", "webview",
    "--collect-all", "pythonnet",
    "--collect-all", "clr_loader",
    "--collect-binaries", "tokenizers"
)
if (Test-Path $IconPath) {
    $PyInstallerArgs += @("--icon", $IconPath)
}
$PyInstallerArgs += (Join-Path $PackDir "gui_onnx.py")

Write-Host "[Build] Running PyInstaller (--onedir --noconsole)..."
& $PyExe @PyInstallerArgs

if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller failed with exit code $LASTEXITCODE"
}

New-Item -ItemType Directory -Force -Path $TargetModelDir | Out-Null
Copy-Item -Force (Join-Path $PackDir "ui.html") (Join-Path $TargetAppDir "ui.html")
if (Test-Path $IconPath) {
    Copy-Item -Force $IconPath (Join-Path $TargetAppDir "scutie.ico")
}
$VendorSrcDir = Join-Path $PackDir "vendor"
if (Test-Path $VendorSrcDir) {
    Copy-Item -Recurse -Force $VendorSrcDir (Join-Path $TargetAppDir "vendor")
}
Copy-Item -Force (Join-Path $ModelSrcDir "*.onnx") $TargetModelDir
Copy-Item -Force (Join-Path $ModelSrcDir "tokenizer.json") (Join-Path $TargetModelDir "tokenizer.json")
Copy-Item -Force (Join-Path $ModelSrcDir "scutie_config.json") (Join-Path $TargetModelDir "scutie_config.json")

$SizeMB = [math]::Round(((Get-ChildItem -Recurse $TargetAppDir | Measure-Object -Property Length -Sum).Sum / 1MB), 1)
Write-Host ""
Write-Host "[Done] Portable GUI bundle ready: $TargetAppDir ($SizeMB MB)"
Write-Host "       Run: `"$TargetAppDir\scutie.exe`""
