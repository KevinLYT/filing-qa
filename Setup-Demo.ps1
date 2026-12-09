# Run once, from an extracted copy. Safe to repeat before class.
[CmdletBinding()]
param([string]$PythonPath)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$venvDir = Join-Path $root '.venv'
$runtime = Join-Path $venvDir 'Scripts\python.exe'
$helper = Join-Path $root 'demo_setup.py'
$requirements = Join-Path $root 'results\held-out-final\dependencies.txt'
$versionCheck = "import sys, struct; sys.exit(0 if sys.version_info[:2] == (3, 11) and struct.calcsize('P') == 8 else 1)"

function Find-Python311 {
    $probe = "import sys, struct; print(sys.executable) if sys.version_info[:2] == (3, 11) and struct.calcsize('P') == 8 else sys.exit(1)"
    if ($PythonPath) {
        if (!(Test-Path -LiteralPath $PythonPath -PathType Leaf)) { throw "Python executable not found: $PythonPath" }
        $full = (Resolve-Path -LiteralPath $PythonPath).Path
        & $full -c $versionCheck
        if ($LASTEXITCODE) { throw '-PythonPath must point to a 64-bit Python 3.11 executable.' }
        return $full
    }
    foreach ($name in @('py.exe', 'python.exe', 'python3.exe')) {
        $command = Get-Command $name -ErrorAction SilentlyContinue | Select-Object -First 1
        if (!$command) { continue }
        $options = @()
        if ($name -eq 'py.exe') { $options += '-3.11' }
        try {
            $found = & $command.Source @options -c $probe 2>$null
            if ($LASTEXITCODE -eq 0 -and $found -and (Test-Path -LiteralPath $found -PathType Leaf)) { return $found }
        } catch { continue }
    }
    foreach ($candidate in @("$env:LOCALAPPDATA\Programs\Python\Python311\python.exe", "$env:ProgramFiles\Python311\python.exe")) {
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            & $candidate -c $versionCheck
            if ($LASTEXITCODE -eq 0) { return $candidate }
        }
    }
    throw 'Install 64-bit Python 3.11 for Windows (python.org), then reopen PowerShell. If already installed, pass -PythonPath "C:\path to\python.exe".'
}

try {
    if (!(Test-Path -LiteralPath $runtime -PathType Leaf)) {
        if (Test-Path -LiteralPath $venvDir) { throw 'An incomplete .venv already exists. Extract the kit to a new empty folder and run setup there.' }
        $base = Find-Python311
        Write-Host "Creating .venv using $base"
        & $base -m venv $venvDir
        if ($LASTEXITCODE) { throw 'Python could not create .venv. Check the Python installation and write access to this folder.' }
    }
    & $runtime -c $versionCheck
    if ($LASTEXITCODE) { throw 'The existing .venv needs 64-bit Python 3.11. Use a fresh kit folder with the correct Python version.' }
    & $runtime -B -X utf8 $helper packages
    $packageStatus = $LASTEXITCODE
    if ($packageStatus -eq 10) {
        Write-Host 'Installing the pinned Windows packages. The first setup needs internet access.'
        & $runtime -m pip --disable-pip-version-check install --retries 2 --timeout 30 -r $requirements
        if ($LASTEXITCODE) { throw 'Package installation failed. Check internet access to PyPI and rerun Setup-Demo.ps1.' }
        & $runtime -B -X utf8 $helper packages
        if ($LASTEXITCODE) { throw 'The installed packages do not match the experiment lock file.' }
    } elseif ($packageStatus -ne 0) { throw 'Could not check the pinned Python packages.' }
    & $runtime -B -X utf8 $helper retrieval
    if ($LASTEXITCODE) { throw 'Retrieval setup failed. Check the error above. First-time model downloads need access to Hugging Face.' }
    Write-Host 'Setup complete. From the kit root, start the local Qwen service in this window:'
    Write-Host '  powershell -NoProfile -ExecutionPolicy Bypass -File .\start_qwen.ps1'
    Write-Host 'Then open a second PowerShell in the kit root and run:'
    Write-Host '  powershell -NoProfile -ExecutionPolicy Bypass -File .\Demo.ps1'
} catch {
    Write-Host ("Setup stopped: " + $_.Exception.Message) -ForegroundColor Red
    exit 1
}
exit 0
