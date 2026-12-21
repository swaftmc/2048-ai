# Push the training notebook to Kaggle and start it on a GPU. Run on your own machine.
#
#   pip install kaggle
#   $env:KAGGLE_USERNAME = "<you>"
#   $env:KAGGLE_API_TOKEN = "<token from kaggle.com/settings/api>"   # or $env:KAGGLE_KEY = "<legacy key>"
#   powershell -ExecutionPolicy Bypass -File tools\kaggle_push.ps1
$ErrorActionPreference = "Stop"

if (-not $env:KAGGLE_USERNAME) { throw "Set `$env:KAGGLE_USERNAME first." }

$root = Split-Path -Parent $PSScriptRoot
$dir = Join-Path ([IO.Path]::GetTempPath()) ([IO.Path]::GetRandomFileName())
New-Item -ItemType Directory -Path $dir | Out-Null
try {
    Copy-Item (Join-Path $root "notebooks/kaggle_train.ipynb") (Join-Path $dir "train.ipynb")
    $meta = [IO.File]::ReadAllText((Join-Path $root "kaggle/kernel-metadata.json"))
    $meta = $meta.Replace("KAGGLE_USERNAME", $env:KAGGLE_USERNAME)
    # WriteAllText writes UTF-8 without a BOM, which the Kaggle CLI requires
    [IO.File]::WriteAllText((Join-Path $dir "kernel-metadata.json"), $meta)

    kaggle kernels push -p $dir --accelerator NvidiaTeslaT4
    if ($LASTEXITCODE -ne 0) { throw "kaggle kernels push failed (exit $LASTEXITCODE)" }

    Write-Host ""
    Write-Host "Check progress:   kaggle kernels status $($env:KAGGLE_USERNAME)/2048-ai-train"
    Write-Host "Download results: kaggle kernels output $($env:KAGGLE_USERNAME)/2048-ai-train -p out"
}
finally {
    Remove-Item -Recurse -Force $dir
}
