# Live Lockheed Martin development demo, or an explicitly labeled saved-run replay.
[CmdletBinding()]
param(
    [string]$ProjectRoot,
    [string]$ShowRun
)

$ErrorActionPreference = 'Stop'
$systems = @('B1', 'B2', 'Ours')
$qid = 'financebench_id_03031'

function Read-JsonFile([string]$Path) {
    return ([IO.File]::ReadAllText($Path) | ConvertFrom-Json)
}

function Show-RunResults([string]$Folder) {
    $manifest = Read-JsonFile (Join-Path $Folder 'manifest.json')
    if ($manifest.mode -ne 'live' -or $manifest.question_ids -notcontains $qid) {
        throw "Select a genuine run containing $qid."
    }
    $scored = Read-JsonFile (Join-Path $Folder 'scores.json')
    $selected = @($systems | Where-Object { $manifest.systems -contains $_ })
    if (!$selected.Count) { throw 'The run contains none of B1, B2 or Ours.' }
    Write-Host ("Model: " + $manifest.model)
    foreach ($system in $selected) {
        $grade = @($scored.rows | Where-Object { $_.question_id -eq $qid -and $_.system -eq $system })
        if ($grade.Count -ne 1) { throw "Expected one saved grade for $system." }
        $grade = $grade[0]
        $file = Join-Path (Join-Path $Folder $system) "$qid.json"
        Write-Host ""
        if (!(Test-Path -LiteralPath $file -PathType Leaf)) {
            Write-Host "$system | missing prediction file | numeric: $($grade.outcome)"
            continue
        }
        try { $trace = Read-JsonFile $file } catch { Write-Host "$system | unreadable prediction file | $file"; continue }
        if ($trace.question_id -ne $qid -or $trace.system -ne $system -or $trace.model -ne $manifest.model) {
            throw "Trace metadata does not match the selected run: $file"
        }
        if ($manifest.run_sha256 -and $trace.run_sha256 -ne $manifest.run_sha256) { throw "Trace fingerprint mismatch: $file" }
        $value = switch ($trace.status) {
            'answered' { "$($trace.value) $($trace.unit)" }
            'refusal' { "refused ($($trace.explanation))" }
            'parse_error' { "format failure ($($trace.failure_stage))" }
            default { "run issue ($($trace.status))" }
        }
        Write-Host "$system | $value"
        $cit = $grade.automatic_citation.status
        Write-Host "  Numeric: $($grade.outcome) | Citation: $cit | Calls: $($trace.model_calls) | Seconds: $($trace.elapsed_seconds)"
        if ($system -eq 'B1' -and $trace.retrieved_chunks) {
            $baselineComparison = $grade.numeric_comparison
            $first = $trace.retrieved_chunks[0]
            Write-Host "  First retrieval: $($first.chunk_id) | PDF page $($first.pdf_page)"
            # Display lines from the actual top passage, only when also present in the model input.
            $lines = $first.text -split '\r?\n'
            foreach ($line in $lines) {
                if ($line -match '^\s*(\(in millions|20\d{2}\s+20\d{2}|Total current (assets|liabilities)\s)' -and $trace.context.Contains($line)) {
                    Write-Host ("    " + $line.Trim())
                }
            }
            if ($trace.citations) { Write-Host ("  First submitted citation: " + $trace.citations[0].chunk_id) }
        }
        if ($system -eq 'B2') {
            $tools = @($trace.steps | Where-Object { $_.tool_call } | ForEach-Object { $_.tool_call.name })
            if ($tools.Count) { Write-Host ("  Tools: " + ($tools -join ' -> ')) }
        }
        if ($system -eq 'Ours') {
            $roles = @($trace.graph_events | Where-Object { $_.event -eq 'node' } | ForEach-Object { $_.role })
            if ($roles.Count) { Write-Host ("  Roles: " + ($roles -join ' -> ')) }
            if ($trace.end_reason) { Write-Host ("  Stopped: " + $trace.end_reason) }
        }
    }
    # Read the reference after all prediction calls have finished and the evaluator has scored them.
    $reference = Read-JsonFile (Join-Path $ProjectRoot "data/evaluation/$qid.json")
    Write-Host ""
    Write-Host "Evaluator reference: $($reference.official_answer) ($($reference.unit)), PDF page $($reference.pdf_page)."
    if ($baselineComparison.gold_unit -eq 'USD') {
        $errorMillions = [decimal]$baselineComparison.absolute_error / 1000000
        $limitMillions = [decimal]$baselineComparison.allowed_absolute_error / 1000000
        Write-Host ('B1 absolute error: {0:0.####} million USD | Allowed: {1:0.####} million USD' -f $errorMillions, $limitMillions)
    }
    Write-Host "Saved predictions: $Folder\<system>\$qid.json"
    Write-Host "Saved grades: $Folder\scores.json"
}

try {
    # Windows PowerShell 5.1 resolves the script directory after parameter binding.
    if (!$ProjectRoot) { $ProjectRoot = [IO.Path]::GetDirectoryName($PSScriptRoot) }
    $ProjectRoot = (Resolve-Path -LiteralPath $ProjectRoot).Path
    $question = [IO.File]::ReadLines((Join-Path $ProjectRoot 'data/questions.jsonl')) |
        ForEach-Object { $_ | ConvertFrom-Json } | Where-Object { $_.question_id -eq $qid } | Select-Object -First 1
    if (!$question) { throw "The project question list lacks $qid." }
    if ($ShowRun) {
        if (![IO.Path]::IsPathRooted($ShowRun)) { $ShowRun = Join-Path $ProjectRoot $ShowRun }
        $folder = (Resolve-Path -LiteralPath $ShowRun).Path
        Write-Host 'SAVED RUN REPLAY | no model calls'
    } else {
        Write-Host 'LIVE PREDICTION | B1, B2 and Ours | development question'
    }
    Write-Host "$qid | $($question.doc_name)"
    Write-Host $question.question
    if (!$ShowRun) {
        $py = Join-Path $ProjectRoot '.venv/Scripts/python.exe'
        if (!(Test-Path -LiteralPath $py -PathType Leaf)) { throw 'Set up the project virtual environment using README.md.' }
        try {
            $health = Invoke-RestMethod -Uri 'http://127.0.0.1:18091/health' -TimeoutSec 3
            if ($health.status -ne 'ok') { throw 'Model still loading' }
        } catch {
            throw ("Local Qwen is unavailable. From the project root in a second PowerShell, run:" +
                [Environment]::NewLine + "powershell -NoProfile -ExecutionPolicy Bypass -File .\start_qwen.ps1" +
                [Environment]::NewLine + "Wait until the server is ready, then retry. For offline replay use -ShowRun results/hybrid-dev.")
        }
        $stamp = Get-Date -Format 'yyyyMMdd-HHmmssfff'
        $suffix = [Guid]::NewGuid().ToString('N').Substring(0, 8)
        $folder = Join-Path $ProjectRoot "results/class-demo-$stamp-$suffix"
        $log = Join-Path ([IO.Path]::GetTempPath()) "filing-qa-$stamp-$suffix.log"
        Write-Host "Running new predictions. B1 uses BM25; B2 and Ours use hybrid search."
        Write-Host "Each system reports its status below when it finishes."
        # Keep the runner's progress on the projector and retain MCP diagnostics in a separate file.
        $priorPreference = $ErrorActionPreference
        try {
            $ErrorActionPreference = 'Continue'
            & $py -u -B -X utf8 (Join-Path $ProjectRoot 'run_comparison.py') --scope demo --retrieval hybrid --systems B1 B2 Ours --out $folder 2> $log
            $predictionExit = $LASTEXITCODE
        } finally {
            $ErrorActionPreference = $priorPreference
        }
        if ($predictionExit -ne 0) { throw "Prediction stopped. See $log and any files in $folder." }
        if (Test-Path -LiteralPath $log -PathType Leaf) {
            Move-Item -LiteralPath $log -Destination (Join-Path $folder 'runner.log')
        }
        Write-Host 'Scoring the saved predictions...'
        & $py -B -X utf8 (Join-Path $ProjectRoot 'evaluate.py') --run $folder | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "Scoring failed. Predictions are available in $folder." }
    }
    Show-RunResults $folder
} catch {
    Write-Host ("Demo stopped: " + $_.Exception.Message) -ForegroundColor Red
    exit 1
}
