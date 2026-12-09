# Run a new prediction and grade it independently for one development question at a time.
[CmdletBinding()]
param(
    [ValidateSet('Amazon', 'Lockheed', 'Nike')]
    [string]$Case,
    [string]$ProjectRoot
)

$ErrorActionPreference = 'Stop'
if (!$ProjectRoot) { $ProjectRoot = $PSScriptRoot }
$ProjectRoot = (Resolve-Path -LiteralPath $ProjectRoot).Path
$python = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
$driver = Join-Path $PSScriptRoot 'classroom_demo.py'

function Invoke-DemoCase([string]$Name) {
    if (!(Test-Path -LiteralPath $python -PathType Leaf)) {
        throw 'Python environment missing. Run Setup-Demo.ps1 first.'
    }
    try {
        $health = Invoke-RestMethod 'http://127.0.0.1:18091/health' -TimeoutSec 3
        if ($health.status -ne 'ok') { throw 'Model still loading.' }
        $available = Invoke-RestMethod 'http://127.0.0.1:18091/v1/models' -TimeoutSec 3
        $ids = @($available.data | ForEach-Object { [IO.Path]::GetFileName($_.id) })
        if ($ids -notcontains 'qwen2.5-3b-instruct-q4_k_m.gguf') { throw 'Unexpected model on port 18091.' }
    } catch {
        throw "Check the local model window. Start from the project folder in another PowerShell: powershell -NoProfile -ExecutionPolicy Bypass -File .\start_qwen.ps1. Wait for it to be ready. ($($_.Exception.Message))"
    }
    $stamp = Get-Date -Format 'yyyyMMdd-HHmmssfff'
    $suffix = [guid]::NewGuid().ToString('N').Substring(0, 8)
    $output = Join-Path $PSScriptRoot ("results\classroom-" + $Name.ToLowerInvariant() + "-$stamp-$suffix")
    New-Item -ItemType Directory -Path $output -Force | Out-Null
    $log = Join-Path $output 'diagnostics.log'
    $previous = $ErrorActionPreference
    try {
        # Keep MCP progress chatter in a local log; leave the actual results on the shared screen.
        $ErrorActionPreference = 'Continue'
        & $python -u -B -X utf8 $driver --case $Name --project-root $ProjectRoot --out $output 2> $log
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previous
    }
    if ($code -ne 0) { throw "Case did not finish normally. Diagnostics: $log" }
}

if ($Case) {
    $canonicalCase = @('Amazon','Lockheed','Nike') | Where-Object { $_ -eq $Case }
    try { Invoke-DemoCase $canonicalCase; exit 0 } catch { Write-Host $_.Exception.Message; exit 1 }
}
while ($true) {
    Write-Host ""
    Write-Host 'LIVE DEVELOPMENT DEMOS'
    Write-Host '1  Amazon         FY2019 net income           B1'
    Write-Host '2  Lockheed       FY2021 working capital      B1 and Ours'
    Write-Host '3  Nike           FY2019 current assets       B2'
    Write-Host 'Q  Quit'
    $choice = Read-Host 'Choose'
    if (!$choice -or $choice -eq 'Q') { exit 0 }
    $name = @{'1'='Amazon'; '2'='Lockheed'; '3'='Nike'}[$choice.Trim()]
    if (!$name) { Write-Host 'Enter 1, 2, 3 or Q.'; continue }
    try { Invoke-DemoCase $name } catch { Write-Host $_.Exception.Message }
}
