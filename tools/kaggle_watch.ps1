# Check the Kaggle runs every 15 minutes and download each one's results when it finishes.
# Uses your `kaggle auth login`. Close the window (or Ctrl+C) to stop watching; the runs keep going.
#   powershell -ExecutionPolicy Bypass -File tools\kaggle_watch.ps1
param(
    [string]$User = "tswaft123",
    [string[]]$Kernels = @("2048-ai-finetune", "2048-ai-ntuple"),
    [int]$Minutes = 15
)
$pending = [System.Collections.ArrayList]@($Kernels)
while ($pending.Count -gt 0) {
    foreach ($k in @($pending)) {
        $status = (kaggle kernels status "$User/$k" 2>&1 | Out-String).Trim()
        Write-Host "$(Get-Date -Format 'HH:mm')  $status"
        if ($status -match 'status "[^"]*complete') {
            kaggle kernels output "$User/$k" -p "out/$k" --file-pattern "model\.json|ntuple_model|metrics\.json|meta\.json|2048\.html"
            Write-Host "$k finished. Results are in out\$k" -ForegroundColor Green
            $pending.Remove($k); [console]::Beep()
        }
        elseif ($status -match 'status "[^"]*(error|cancel)') {
            Write-Host "$k stopped with a problem. Open it on kaggle.com and send Claude the log." -ForegroundColor Red
            $pending.Remove($k); [console]::Beep()
        }
    }
    if ($pending.Count -gt 0) { Start-Sleep -Seconds ($Minutes * 60) }
}
