# Runs steps 16 -> 09 for the DINOv2-small backbone, one at a time, killing a step if free RAM < 2 GB.
# (Step 17 export already done.) Progress goes to logs\dino_chain.log.
$py = if ($env:PYTHON) { $env:PYTHON } else { 'python' }   # set $env:PYTHON to a full path if 'python' is not on PATH
$nb = $PSScriptRoot
$chainLog = "$nb\logs\dino_chain.log"
Add-Content $chainLog "`nchain (re)started $(Get-Date -Format 'HH:mm')"
function Say([string]$msg) { Add-Content $chainLog $msg }   # no pipeline output, so return values stay clean

function Invoke-Guarded([string]$Script, [string]$LogName) {
    $p = Start-Process -FilePath $py -ArgumentList '-u', '-W', 'ignore', "$nb\$Script" -WorkingDirectory $nb `
        -RedirectStandardOutput "$nb\logs\$LogName.log" -RedirectStandardError "$nb\logs\$LogName.err" -PassThru -WindowStyle Hidden
    $null = $p.Handle   # cache the process handle, otherwise ExitCode comes back empty after exit
    Say "[$(Get-Date -Format 'HH:mm')] started $Script (PID $($p.Id))"
    $minFree = 99.0
    while (-not $p.HasExited) {
        Start-Sleep 10
        $free = (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB
        if ($free -lt $minFree) { $minFree = $free }
        if ($free -lt 2.0) {
            Get-CimInstance Win32_Process -Filter "Name like 'python%'" |
                Where-Object { $_.ProcessId -eq $p.Id -or $_.ParentProcessId -eq $p.Id } |
                ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
            Say ("KILLED {0}: free RAM {1:N1} GB" -f $Script, $free)
            return $false
        }
    }
    $p.WaitForExit()
    Say ("[{0}] finished {1} (exit {2}); lowest free RAM {3:N1} GB" -f (Get-Date -Format 'HH:mm'), $Script, $p.ExitCode, $minFree)
    Get-Content "$nb\logs\$LogName.log" | Select-Object -Last 16 | ForEach-Object { Say "    $_" }
    Get-Content "$nb\logs\$LogName.err" | Select-String 'Error|Traceback' | Select-Object -Last 6 | ForEach-Object { Say "    ERR $_" }
    return ($p.ExitCode -eq 0)
}

$env:BACKBONE = 'dinov2_s'; $env:ALPHA = '3000'
$env:ONNX = Join-Path (Split-Path $nb -Parent) 'app\models\dinov2_s_image_fp32.onnx'
$env:THREADS = '6'; $env:WORKERS = '2'
$ok = Invoke-Guarded '16_extract_adoption_open.py' '16_extract_dinov2'
if ($ok) {
    $env:EMB_DIR = 'dinov2_s_adoption_parts'; $env:RIDGE = 'dinov2_s_ridge_clean.npz'
    $env:ONLY = 'lgb_categorical'; $env:TAG = '_dino'; $env:THREADS = '6'
    $ok = Invoke-Guarded '09_adoption_with_photos.py' '09_adoption_dino'
}
Say "chain finished at $(Get-Date -Format 'HH:mm') (ok=$ok)"
Get-Content $chainLog
