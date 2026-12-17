# Bootstraps the CodeAI development environment on Windows.
# Run from the repository root with the 'codeai' conda env activated:
#     conda activate codeai
#     .\scripts\setup-env.ps1

$ErrorActionPreference = "Stop"

Write-Host "Checking interpreter..."
$pythonPath = (Get-Command python).Source
if ($pythonPath -notmatch "envs\\codeai") {
    Write-Error "Wrong interpreter: $pythonPath`nRun 'conda activate codeai' first."
}
Write-Host "  OK: $pythonPath"

Write-Host "Installing dependencies..."
# Upgrading pip is a convenience, never a reason to abort setup.
try { python -m pip install --upgrade pip } catch { Write-Host "  (pip upgrade skipped)" }
python -m pip install -r requirements-dev.txt

Write-Host "Registering src/ on the interpreter path..."
# A .pth file in site-packages is read by Python's `site` module at startup
# and each line is appended to sys.path. This is the same mechanism an
# editable install uses, so the application never needs sys.path hacks.
$sitePackages = python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])"
$srcPath = (Resolve-Path .\src).Path
# ASCII encoding matters: PowerShell writes UTF-16 by default, which the
# site module cannot parse.
Set-Content -Path "$sitePackages\codeai.pth" -Value $srcPath -Encoding ascii
Write-Host "  Wrote $sitePackages\codeai.pth"

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "  Created .env from .env.example - add your keys to it."
}

Write-Host "Verifying..."
Push-Location $env:USERPROFILE
python -c "import codeai; print('  codeai', codeai.__version__, 'at', codeai.__file__)"
Pop-Location

Write-Host "Environment ready."
