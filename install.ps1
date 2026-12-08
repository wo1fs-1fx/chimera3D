# Chimera3D installer for Windows (PowerShell 5.1 or 7).
#
#   powershell -ExecutionPolicy Bypass -File install.ps1
#   powershell -ExecutionPolicy Bypass -File install.ps1 -DataDir D:\Chimera3D_data
#   ... -Python C:\Python312\python.exe     use this Python
#   ... -Wheels D:\wheels                    offline: pip --no-index --find-links
#   ... -Tests                               also install pytest
#   ... -Fresh                               make .venv again from scratch
#   ... -DryRun                              print the steps, change nothing
#
# It finds Python 3.11+ (3.11-3.13 first: onnxruntime has wheels for them; the py launcher, then python on
# PATH), makes .venv in this folder, installs requirements.txt, writes chimera3d.json (data_dir, blender),
# writes c3d.cmd (the Windows launcher: c3d.cmd help) and runs 'c3d doctor'. An existing chimera3d.json is
# kept as it is; -DataDir changes only its data_dir.
param(
    [string]$DataDir = "",
    [string]$Python = "",
    [string]$Wheels = "",
    [switch]$Tests,
    [switch]$Fresh,
    [switch]$DryRun
)
$ErrorActionPreference = "Stop"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Venv = Join-Path $Here ".venv"
$Cfg = Join-Path $Here "chimera3d.json"
$Req = Join-Path $Here "requirements.txt"

function Show([string[]]$Cmd) {
    $q = $Cmd | ForEach-Object { if ($_ -match '\s' -or $_ -eq '') { '"' + $_ + '"' } else { $_ } }
    Write-Host ("  > " + ($q -join " "))
}
function Run([string[]]$Cmd) {
    Show $Cmd
    if ($DryRun) { return }
    $exe = $Cmd[0]
    $rest = @()
    if ($Cmd.Length -gt 1) { $rest = $Cmd[1..($Cmd.Length - 1)] }
    & $exe @rest
    if ($LASTEXITCODE -ne 0) { throw "failed ($LASTEXITCODE): $($Cmd -join ' ')" }
}
function PyVersion([string[]]$Py) {
    # "3.12" for a working Python 3.11 or newer, else $null
    try {
        $exe = $Py[0]
        $pre = @()
        if ($Py.Length -gt 1) { $pre = $Py[1..($Py.Length - 1)] }
        $v = & $exe @pre -c "import sys; v = sys.version_info[:2]; print('%d.%d' % v) if v >= (3, 11) else sys.exit(1)" 2>$null
        if ($LASTEXITCODE -eq 0 -and $v) { return ($v | Select-Object -First 1).Trim() }
    } catch { }
    return $null
}
function FindPython([string]$Mode) {
    # $Mode best = 3.11-3.13 only, any = 3.11 and newer. Returns the command as an array (py -3.12 ...).
    $cands = @()
    foreach ($v in @("3.13", "3.12", "3.11")) { $cands += , @("py", "-$v") }
    $cands += , @("py", "-3")
    foreach ($n in @("python3.13", "python3.12", "python3.11", "python3", "python")) { $cands += , @($n) }
    foreach ($d in @("$env:LOCALAPPDATA\Programs\Python\Python313", "$env:LOCALAPPDATA\Programs\Python\Python312",
                     "$env:LOCALAPPDATA\Programs\Python\Python311", "C:\Python313", "C:\Python312", "C:\Python311")) {
        $cands += , @(Join-Path $d "python.exe")
    }
    foreach ($c in $cands) {
        if (-not (Get-Command $c[0] -ErrorAction SilentlyContinue) -and -not (Test-Path $c[0])) { continue }
        $v = PyVersion $c
        if (-not $v) { continue }
        if ($Mode -eq "any" -or @("3.11", "3.12", "3.13") -contains $v) { return , $c }
    }
    return $null
}

Write-Host "Chimera3D install in $Here"
if (-not (Test-Path $Req)) { throw "no requirements.txt next to install.ps1 (run it from the Chimera3D folder)" }

# ---- Python
if ($Python) {
    $Py = @($Python)
    $V = PyVersion $Py
    if (-not $V) { throw "$Python is not Python 3.11 or newer. give another: -Python C:\Python312\python.exe" }
} else {
    $Py = FindPython "best"
    if (-not $Py) { $Py = FindPython "any" }
    if (-not $Py) {
        throw ("no Python 3.11 or newer found. install one from python.org (tick 'Add python.exe to PATH') " +
               "or: winget install Python.Python.3.12, then run this again, or give it: -Python <path>")
    }
    $V = PyVersion $Py
}
Write-Host "python: $($Py -join ' ') ($V)"
if (@("3.11", "3.12", "3.13") -notcontains $V) {
    Write-Host "note: Python $V is newer than 3.13; onnxruntime (photo -> 3D) may have no wheel for it yet"
}

# ---- .venv
$VPy = Join-Path $Venv "Scripts\python.exe"
if (-not $Fresh -and (Test-Path $VPy) -and (PyVersion @($VPy))) {
    Write-Host ".venv: using the one that is there; -Fresh makes it again"
} else {
    if (Test-Path $Venv) { Show @("Remove-Item", "-Recurse", $Venv); if (-not $DryRun) { Remove-Item -Recurse -Force $Venv } }
    Run ($Py + @("-m", "venv", $Venv))
}

# ---- packages
$pipBase = @($VPy, "-m", "pip", "install", "--disable-pip-version-check")
$NoOrt = $false
function PipReqs([string[]]$Extra) {
    # the requirements; when that fails, again without onnxruntime (only photo -> 3D needs it)
    $more = @($Extra | Where-Object { $_ })
    try {
        Run (@($pipBase) + $more + @("-r", $Req))
    } catch {
        Write-Host ("note: that failed. trying again without onnxruntime (no wheel for this computer?): " +
                    "everything but photo -> 3D works without it")
        $req2 = Join-Path $Venv "requirements-without-onnxruntime.txt"
        Get-Content $Req | Where-Object { $_ -notmatch '^\s*onnxruntime' } | Set-Content -Encoding ascii $req2
        Run (@($pipBase) + $more + @("-r", $req2))
        $script:NoOrt = $true
    }
}
if ($Wheels) {
    if (-not (Test-Path $Wheels) -and -not $DryRun) { throw "no wheels folder $Wheels" }
    PipReqs @("--no-index", "--find-links", $Wheels)
    if ($Tests) { Run ($pipBase + @("--no-index", "--find-links", $Wheels, "pytest>=8")) }
} else {
    Run ($pipBase + @("--upgrade", "pip"))
    PipReqs @()
    if ($Tests) { Run ($pipBase + @("pytest>=8")) }
}

# ---- chimera3d.json and the data folder
$Blender = ""
$bl = Get-ChildItem "C:\Program Files\Blender Foundation\Blender*\blender.exe" -ErrorAction SilentlyContinue |
      Sort-Object FullName -Descending | Select-Object -First 1
if ($bl) { $Blender = $bl.FullName }
if (-not $DataDir -and (Test-Path $Cfg)) {
    Write-Host "chimera3d.json: kept as it is (give -DataDir to change its data folder)"
} else {
    if (-not $DataDir) { $DataDir = Join-Path $env:USERPROFILE "Chimera3D_data" }
    $DataDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($DataDir)   # (~ and relative)
    Write-Host "chimera3d.json: data_dir = $DataDir$(if ($Blender) { ", blender = $Blender" })"
    Show @("New-Item", "-ItemType", "Directory", $DataDir)
    if (-not $DryRun) {
        New-Item -ItemType Directory -Force -Path $DataDir | Out-Null
        $obj = [ordered]@{}
        if (Test-Path $Cfg) {
            try {
                $old = Get-Content -Raw $Cfg | ConvertFrom-Json
                foreach ($p in $old.PSObject.Properties) { $obj[$p.Name] = $p.Value }
            } catch { }
        }
        $obj["data_dir"] = $DataDir
        if ($Blender -and -not $obj["blender"]) { $obj["blender"] = $Blender }
        $json = $obj | ConvertTo-Json
        [System.IO.File]::WriteAllText($Cfg, $json + "`n", (New-Object System.Text.UTF8Encoding $false))
    }
}

# ---- the Windows launcher and the check
$Cmd = Join-Path $Here "c3d.cmd"
$launcher = "@echo off`r`nset `"PYTHONPATH=%~dp0;%PYTHONPATH%`"`r`n`"%~dp0.venv\Scripts\python.exe`" -m chimera3d %*`r`n"
Show @("write", $Cmd)
if (-not $DryRun) { [System.IO.File]::WriteAllText($Cmd, $launcher, (New-Object System.Text.ASCIIEncoding)) }
Write-Host "== c3d doctor"
Run @($Cmd, "doctor")
if ($NoOrt) {
    Write-Host "note: onnxruntime is not installed, so photo -> 3D does not work on this computer (the rest does)."
    Write-Host "      try later: $VPy -m pip install onnxruntime"
}
Write-Host "done. try: c3d.cmd help    photo -> 3D needs a depth model once: c3d.cmd models fetch da3 (105 MB)"
