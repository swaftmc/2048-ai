# Push the training notebook to Kaggle and start it on a GPU. Run on your own machine.
#
#   pip install kaggle
#   kaggle auth login          # once, opens the browser (or set KAGGLE_API_TOKEN instead)
#   powershell -ExecutionPolicy Bypass -File tools\kaggle_push.ps1
#
# Default (distill): neural net taught by the n-tuple network, ~10 h on a GPU.
# -Model finetune: improve the net from a finished distill run (~2.5 h on a GPU).
# -Model 32k: train the finished ntuple run further, aimed at the 32768 tile (CPU, ~11 h).
# -Model ntuple: the n-tuple network alone (CPU, no GPU quota).  -Model net: TD from scratch on a GPU.
param([ValidateSet("distill", "ntuple", "net", "finetune", "32k")][string]$Model = "distill")
$ErrorActionPreference = "Stop"

if ($Model -eq "distill") { $notebook = "kaggle_distill.ipynb"; $metaFile = "kernel-metadata-distill.json"; $slug = "2048-ai-distill" }
elseif ($Model -eq "finetune") { $notebook = "kaggle_finetune.ipynb"; $metaFile = "kernel-metadata-finetune.json"; $slug = "2048-ai-finetune" }
elseif ($Model -eq "32k") { $notebook = "kaggle_32k.ipynb"; $metaFile = "kernel-metadata-32k.json"; $slug = "2048-ai-32k" }
elseif ($Model -eq "net") { $notebook = "kaggle_train.ipynb"; $metaFile = "kernel-metadata.json"; $slug = "2048-ai-train" }
else { $notebook = "kaggle_ntuple.ipynb"; $metaFile = "kernel-metadata-ntuple.json"; $slug = "2048-ai-ntuple" }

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
    # the code travels inside the notebook, so the GitHub repo can be private
    python (Join-Path $root "tools/bundle_notebook.py") (Join-Path $root "notebooks/$notebook") (Join-Path $dir "train.ipynb")
    if ($LASTEXITCODE -ne 0) { throw "could not build the notebook (is python installed?)" }
    $meta = [IO.File]::ReadAllText((Join-Path $root "kaggle/$metaFile"))
    $meta = $meta.Replace("KAGGLE_USERNAME", $user)
    # WriteAllText writes UTF-8 without a BOM, which the Kaggle CLI requires
    [IO.File]::WriteAllText((Join-Path $dir "kernel-metadata.json"), $meta)

    if ($Model -eq "ntuple" -or $Model -eq "32k") { kaggle kernels push -p $dir }
    else { kaggle kernels push -p $dir --accelerator NvidiaTeslaT4 }
    if ($LASTEXITCODE -ne 0) { throw "kaggle kernels push failed (exit $LASTEXITCODE)" }

    Write-Host ""
    Write-Host "Check progress:   kaggle kernels status $($user)/$slug"
    Write-Host "Download results: kaggle kernels output $($user)/$slug -p out"
}
finally {
    Remove-Item -Recurse -Force $dir
}
