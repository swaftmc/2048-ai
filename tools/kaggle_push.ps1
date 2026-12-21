# Push the training notebook to Kaggle and start it on a GPU. Run on your own machine.
#
#   pip install kaggle
#   kaggle auth login          # once, opens the browser (or set KAGGLE_API_TOKEN instead)
#   powershell -ExecutionPolicy Bypass -File tools\kaggle_push.ps1
$ErrorActionPreference = "Stop"

# take the username from the CLI's login unless KAGGLE_USERNAME is set
$user = $env:KAGGLE_USERNAME
if (-not $user) {
    $line = kaggle config view | Select-String -Pattern "^- username: (.+)$" | Select-Object -First 1
    if ($line) { $user = $line.Matches[0].Groups[1].Value.Trim() }
}
if (-not $user -or $user -eq "None") { throw "Not logged in. Run 'kaggle auth login' or set `$env:KAGGLE_USERNAME." }

$root = Split-Path -Parent $PSScriptRoot
$dir = Join-Path ([IO.Path]::GetTempPath()) ([IO.Path]::GetRandomFileName())
New-Item -ItemType Directory -Path $dir | Out-Null
try {
    Copy-Item (Join-Path $root "notebooks/kaggle_train.ipynb") (Join-Path $dir "train.ipynb")
    $meta = [IO.File]::ReadAllText((Join-Path $root "kaggle/kernel-metadata.json"))
    $meta = $meta.Replace("KAGGLE_USERNAME", $user)
    # WriteAllText writes UTF-8 without a BOM, which the Kaggle CLI requires
    [IO.File]::WriteAllText((Join-Path $dir "kernel-metadata.json"), $meta)

    kaggle kernels push -p $dir --accelerator NvidiaTeslaT4
    if ($LASTEXITCODE -ne 0) { throw "kaggle kernels push failed (exit $LASTEXITCODE)" }

    Write-Host ""
    Write-Host "Check progress:   kaggle kernels status $($user)/2048-ai-train"
    Write-Host "Download results: kaggle kernels output $($user)/2048-ai-train -p out"
}
finally {
    Remove-Item -Recurse -Force $dir
}
