[CmdletBinding()]
param(
    [string[]]$TestFiles
)

$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$pythonPath = Join-Path $projectRoot "venv\Scripts\python.exe"
$testsPath = Join-Path $projectRoot "tests"
$resultsPath = Join-Path $projectRoot "test_results"

if (-not (Test-Path -LiteralPath $pythonPath -PathType Leaf)) {
    throw "Project virtual-environment Python was not found: $pythonPath"
}
if (-not (Test-Path -LiteralPath $testsPath -PathType Container)) {
    throw "Tests directory was not found: $testsPath"
}

if (-not (Test-Path -LiteralPath $resultsPath -PathType Container)) {
    New-Item -ItemType Directory -Path $resultsPath | Out-Null
}

$discoveredTestFiles = @(
    Get-ChildItem -LiteralPath $testsPath -Filter "test_*.py" -File |
        Sort-Object -Property Name
)
if ($PSBoundParameters.ContainsKey("TestFiles")) {
    foreach ($requestedFile in $TestFiles) {
        $fileName = [System.IO.Path]::GetFileName($requestedFile)
        if (
            $fileName -ne $requestedFile -or
            $fileName -notmatch "^test_.+\.py$"
        ) {
            throw "Test selection must use a test filename such as test_metrics.py: $requestedFile"
        }
    }

    $availableNames = @($discoveredTestFiles | ForEach-Object { $_.Name })
    $missingNames = @(
        $TestFiles | Where-Object { $_ -notin $availableNames }
    )
    if ($missingNames.Count -gt 0) {
        throw "Selected test file(s) were not found: $($missingNames -join ', ')"
    }
    $selectedTestFiles = @(
        $discoveredTestFiles |
            Where-Object { $_.Name -in $TestFiles }
    )
}
else {
    $selectedTestFiles = $discoveredTestFiles
}
if ($selectedTestFiles.Count -eq 0) {
    Write-Error "No Python test files matching tests\test_*.py were found."
    exit 1
}

function Get-TestCount {
    param(
        [string]$Summary,
        [string]$Outcome
    )

    $pattern = "(?i)(?<![\w])(?<count>\d+)\s+$Outcome\b"
    $match = [regex]::Match($Summary, $pattern)
    if (-not $match.Success) {
        return 0
    }

    $count = 0
    if ([int]::TryParse($match.Groups["count"].Value, [ref]$count)) {
        return $count
    }
    return 0
}

function Get-PytestSummary {
    param(
        [string]$StandardOutput,
        [string]$StandardError
    )

    $summaryPattern = [regex]::new(
        "(?m)^\s*(?<summary>.*\b(?:passed|failed|skipped|errors?|xfailed|xpassed|no tests ran)\b.*\bin\s+\d+(?:\.\d+)?s.*)$"
    )
    $matches = $summaryPattern.Matches($StandardOutput)
    if ($matches.Count -eq 0) {
        $matches = $summaryPattern.Matches($StandardError)
    }

    $summary = ""
    if ($matches.Count -gt 0) {
        $summary = $matches[$matches.Count - 1].Groups["summary"].Value.Trim()
    }

    return [pscustomobject]@{
        Text = $summary
        Passed = Get-TestCount -Summary $summary -Outcome "passed"
        Failed = Get-TestCount -Summary $summary -Outcome "failed"
        Skipped = Get-TestCount -Summary $summary -Outcome "skipped"
        Errors = Get-TestCount -Summary $summary -Outcome "errors?"
    }
}

$overallStopwatch = [System.Diagnostics.Stopwatch]::StartNew()
$results = [System.Collections.Generic.List[object]]::new()

foreach ($testFile in $selectedTestFiles) {
    $relativeTestPath = Join-Path "tests" $testFile.Name
    $reportPath = Join-Path $resultsPath ($testFile.BaseName + ".txt")
    $executionDate = Get-Date -Format "yyyy-MM-dd HH:mm:ss zzz"
    $quotedTestPath = '"' + $relativeTestPath.Replace('"', '\"') + '"'
    $commandText = 'venv\Scripts\python.exe -m pytest ' + $quotedTestPath
    $arguments = '-m pytest ' + $quotedTestPath
    $standardOutput = ""
    $standardError = ""
    $pytestExitCode = $null
    $launchError = $null

    $stopwatch = [System.Diagnostics.Stopwatch]::StartNew()
    $process = New-Object System.Diagnostics.Process
    try {
        $startInfo = New-Object System.Diagnostics.ProcessStartInfo
        $startInfo.FileName = $pythonPath
        $startInfo.Arguments = $arguments
        $startInfo.WorkingDirectory = $projectRoot
        $startInfo.UseShellExecute = $false
        $startInfo.CreateNoWindow = $true
        $startInfo.RedirectStandardOutput = $true
        $startInfo.RedirectStandardError = $true
        $process.StartInfo = $startInfo

        if (-not $process.Start()) {
            throw "Could not start pytest for $relativeTestPath."
        }

        $stdoutTask = $process.StandardOutput.ReadToEndAsync()
        $stderrTask = $process.StandardError.ReadToEndAsync()
        $process.WaitForExit()
        $standardOutput = $stdoutTask.GetAwaiter().GetResult()
        $standardError = $stderrTask.GetAwaiter().GetResult()
        $pytestExitCode = $process.ExitCode
    }
    catch {
        $launchError = $_.Exception.Message
        if ($standardError) {
            $standardError += [Environment]::NewLine
        }
        $standardError += "Pytest launch/collection process error: $launchError"
    }
    finally {
        $stopwatch.Stop()
        $process.Dispose()
    }

    $summary = Get-PytestSummary `
        -StandardOutput $standardOutput `
        -StandardError $standardError
    $status = if ($null -ne $pytestExitCode -and $pytestExitCode -eq 0) {
        "PASSED"
    }
    else {
        "FAILED"
    }
    $exitCodeText = if ($null -eq $pytestExitCode) {
        "Not available (pytest process did not start or complete)"
    }
    else {
        [string]$pytestExitCode
    }
    $durationText = "{0:0.000} seconds" -f $stopwatch.Elapsed.TotalSeconds
    $reportLines = @(
        "Test file: $relativeTestPath"
        "Execution date and time: $executionDate"
        "Python/pytest command: $commandText"
        "Pytest exit code: $exitCodeText"
        "Tests passed: $($summary.Passed)"
        "Tests failed: $($summary.Failed)"
        "Tests skipped: $($summary.Skipped)"
        "Errors: $($summary.Errors)"
        "Execution duration: $durationText"
        "Final test status: $status"
        ""
        "==================== COMPLETE PYTEST OUTPUT: STDOUT ===================="
        $standardOutput
        "==================== COMPLETE PYTEST OUTPUT: STDERR ===================="
        $standardError
    )

    $reportError = $null
    try {
        $reportEncoding = [System.Text.UTF8Encoding]::new($false)
        [System.IO.File]::WriteAllText(
            $reportPath,
            ($reportLines -join [Environment]::NewLine) + [Environment]::NewLine,
            $reportEncoding
        )
    }
    catch {
        $reportError = $_.Exception.Message
        Write-Warning "Could not write test report '$reportPath': $reportError"
    }

    $results.Add([pscustomobject]@{
        TestFile = $testFile.Name
        ExitCode = $pytestExitCode
        Passed = $summary.Passed
        Failed = $summary.Failed
        Skipped = $summary.Skipped
        Errors = $summary.Errors
        DurationSeconds = $stopwatch.Elapsed.TotalSeconds
        Status = $status
        ReportError = $reportError
    })
    Write-Host ("{0}: {1} (exit code: {2}; {3})" -f `
        $testFile.Name, $status, $exitCodeText, $durationText)
}

$overallStopwatch.Stop()
$passedFiles = @($results | Where-Object { $_.Status -eq "PASSED" }).Count
$failedFiles = @($results | Where-Object { $_.Status -eq "FAILED" }).Count
$reportErrors = @($results | Where-Object { $_.ReportError }).Count
$totalPassed = ($results | Measure-Object -Property Passed -Sum).Sum
$totalFailed = ($results | Measure-Object -Property Failed -Sum).Sum
$totalSkipped = ($results | Measure-Object -Property Skipped -Sum).Sum
if ($null -eq $totalPassed) { $totalPassed = 0 }
if ($null -eq $totalFailed) { $totalFailed = 0 }
if ($null -eq $totalSkipped) { $totalSkipped = 0 }

Write-Host ""
Write-Host "Total test files: $($results.Count)"
Write-Host "Passed test files: $passedFiles"
Write-Host "Failed test files: $failedFiles"
Write-Host "Total tests passed: $totalPassed"
Write-Host "Total tests failed: $totalFailed"
Write-Host "Total tests skipped: $totalSkipped"
Write-Host ("Total execution time: {0:0.000} seconds" -f $overallStopwatch.Elapsed.TotalSeconds)
Write-Host ""
Write-Host "Failed test filenames:"
$failedNames = @($results | Where-Object { $_.Status -eq "FAILED" })
if ($failedNames.Count -eq 0) {
    Write-Host "None"
}
else {
    foreach ($failed in $failedNames) {
        Write-Host "- $($failed.TestFile)"
    }
}

if ($reportErrors -gt 0) {
    Write-Warning "$reportErrors test report(s) could not be written."
}
if ($failedFiles -gt 0 -or $reportErrors -gt 0) {
    exit 1
}
exit 0
