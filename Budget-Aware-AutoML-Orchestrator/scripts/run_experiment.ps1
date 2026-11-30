[CmdletBinding()]
param(
    [ValidateSet("adult_income", "auto_mpg", "california_housing", "iris")]
    [string]$Dataset = "adult_income",

    [ValidateRange(0, 4294967295)]
    [long]$Seed = 42,

    [ValidateRange(1, 86400)]
    [int]$TimeBudgetSeconds = 120
)

$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$pythonPath = Join-Path $projectRoot "venv\Scripts\python.exe"
$runnerPath = Join-Path $projectRoot "scripts\run_research_experiments.py"
$reportGeneratorPath = Join-Path $projectRoot "scripts\generate_experiment_reports.py"
$researchRoot = Join-Path $projectRoot "research_runs"

$datasetSettings = @{
    adult_income = @{
        display_name = "Adult Income"
        path = "..\datasets\adult_income.csv"
        target_column = "target"
    }
    auto_mpg = @{
        display_name = "Auto MPG"
        path = "..\datasets\auto_mpg.csv"
        target_column = "mpg"
    }
    california_housing = @{
        display_name = "California Housing"
        path = "..\datasets\california_housing.csv"
        target_column = "median_house_value"
    }
    iris = @{
        display_name = "Iris"
        path = "..\datasets\iris.csv"
        target_column = "target"
    }
}

function Get-ObjectValue {
    param(
        [object]$Object,
        [string]$Name
    )

    if ($null -eq $Object) {
        return $null
    }

    $property = $Object.PSObject.Properties[$Name]
    if ($null -eq $property) {
        return $null
    }

    return $property.Value
}

function Get-OptionalNumber {
    param(
        [object]$Object,
        [string]$Name
    )

    $value = Get-ObjectValue -Object $Object -Name $Name
    if ($null -eq $value -or $value -is [bool]) {
        return $null
    }

    $number = 0.0
    if (-not [double]::TryParse([string]$value, [ref]$number)) {
        return $null
    }
    if ([double]::IsNaN($number) -or [double]::IsInfinity($number)) {
        return $null
    }

    return $number
}

function Get-FirstNumber {
    param(
        [object]$Object,
        [string[]]$Names
    )

    foreach ($name in $Names) {
        $number = Get-OptionalNumber -Object $Object -Name $name
        if ($null -ne $number) {
            return $number
        }
    }

    return $null
}

function Get-ObjectText {
    param(
        [object]$Object,
        [string]$Name
    )

    $value = Get-ObjectValue -Object $Object -Name $Name
    if ($null -eq $value -or [string]::IsNullOrWhiteSpace([string]$value)) {
        return $null
    }

    return [string]$value
}

function Format-DisplayName {
    param([string]$Value)

    if ([string]::IsNullOrWhiteSpace($Value)) {
        return "N/A"
    }

    $words = ($Value -replace "[_-]+", " ").ToLowerInvariant()
    return [Globalization.CultureInfo]::CurrentCulture.TextInfo.ToTitleCase($words)
}

function Get-ScoreMetric {
    param(
        [object]$Result,
        [string]$Kind
    )

    $field = if ($Kind -eq "Validation") { "validation_metric" } else { "test_metric" }
    $metric = Get-ObjectText -Object $Result -Name $field
    if ($null -eq $metric) {
        $metric = Get-ObjectText -Object $Result -Name "metric_used"
    }

    return $metric
}

function Format-Score {
    param(
        [object]$Result,
        [string]$Field,
        [string]$Kind
    )

    $score = Get-OptionalNumber -Object $Result -Name $Field
    if ($null -eq $score) {
        return "N/A"
    }

    $taskType = Get-ObjectText -Object $Result -Name "resolved_task_type"
    if ($null -eq $taskType) {
        $taskType = Get-ObjectText -Object $Result -Name "task_type"
    }
    $metric = Get-ScoreMetric -Result $Result -Kind $Kind
    $metricKey = ([string]$metric).ToLowerInvariant() -replace "[^a-z0-9]", ""
    $percentageMetrics = @(
        "accuracy",
        "balancedaccuracy",
        "f1",
        "f1score",
        "precision",
        "recall",
        "rocauc",
        "auc"
    )

    if (
        $taskType -eq "classification" -and
        $metricKey -in $percentageMetrics
    ) {
        return "{0:P2}" -f $score
    }

    return "{0:0.0000}" -f $score
}

function Get-ScoreRowLabel {
    param(
        [object]$BaselineResult,
        [object]$ProposedResult,
        [string]$Kind
    )

    $baselineMetric = Get-ScoreMetric -Result $BaselineResult -Kind $Kind
    $proposedMetric = Get-ScoreMetric -Result $ProposedResult -Kind $Kind
    if (
        $baselineMetric -and $proposedMetric -and
        $baselineMetric -ne $proposedMetric
    ) {
        return "$Kind Score (metrics differ)"
    }

    $metric = if ($baselineMetric) { $baselineMetric } else { $proposedMetric }
    $resultForTask = if ($null -ne $BaselineResult) {
        $BaselineResult
    }
    else {
        $ProposedResult
    }
    $taskType = Get-ObjectText -Object $resultForTask -Name "resolved_task_type"
    if ($null -eq $taskType) {
        $taskType = Get-ObjectText -Object $resultForTask -Name "task_type"
    }
    $metricKey = ([string]$metric).ToLowerInvariant() -replace "[^a-z0-9]", ""

    if ($metricKey -eq "accuracy" -and $taskType -eq "classification") {
        return "$Kind Accuracy"
    }
    if ($metricKey -in @("r2", "r2score", "rsquared")) {
        return "$Kind Score (R2)"
    }
    if ($metric) {
        return "$Kind Score ($metric)"
    }

    return "$Kind Score"
}

function Get-ConditionReportData {
    param(
        [string]$StudyDirectory,
        [object[]]$Attempts,
        [string]$Mode
    )

    $matchingAttempts = @(
        $Attempts |
            Where-Object { (Get-ObjectText -Object $_ -Name "mode") -eq $Mode } |
            Sort-Object -Property execution_order
    )
    $attempt = if ($matchingAttempts.Count -gt 0) {
        $matchingAttempts[-1]
    }
    else {
        $null
    }
    $statusText = Get-ObjectText -Object $attempt -Name "status"
    $status = "No record"
    if ($statusText) {
        switch ($statusText.ToLowerInvariant()) {
            { $_ -in @("completed", "success") } { $status = "Completed"; break }
            { $_ -in @("failed", "failure") } { $status = "Failed"; break }
            { $_ -in @("interrupted", "running") } { $status = Format-DisplayName $statusText; break }
            default { $status = $statusText }
        }
    }

    $result = $null
    $readIssue = $null
    $conditionId = Get-ObjectText -Object $attempt -Name "condition_id"
    if ($conditionId) {
        $resultPath = Join-Path (
            Join-Path $StudyDirectory "conditions"
        ) (Join-Path $conditionId "result.json")
        if (Test-Path -LiteralPath $resultPath -PathType Leaf) {
            try {
                $document = Get-Content -LiteralPath $resultPath -Raw |
                    ConvertFrom-Json
                $resultProperty = $document.PSObject.Properties["result"]
                $result = if ($null -ne $resultProperty) {
                    $resultProperty.Value
                }
                else {
                    $document
                }
            }
            catch {
                $readIssue = "Could not read $Mode result JSON: $($_.Exception.Message)"
            }
        }
        elseif ($status -eq "Completed") {
            $readIssue = "$Mode result JSON was not found."
        }
    }

    return [pscustomobject]@{
        Mode = $Mode
        Status = $status
        Result = $result
        ReadIssue = $readIssue
    }
}

function Get-RunEnergyInfo {
    param([object]$Result)

    $telemetry = Get-ObjectValue -Object $Result -Name "resource_telemetry"
    $status = Get-ObjectText -Object $telemetry -Name "energy_status"
    $value = Get-OptionalNumber -Object $telemetry -Name "energy_wh"
    $source = Get-ObjectText -Object $telemetry -Name "energy_source"
    $scope = Get-ObjectText -Object $telemetry -Name "energy_scope"
    if (
        $status -notin @("measured", "calculated", "estimated") -or
        $null -eq $value -or
        $source -eq "none"
    ) {
        $value = $null
    }

    return [pscustomobject]@{
        Value = $value
        Status = $status
        Source = $source
        Scope = $scope
    }
}

function Get-RunCarbonInfo {
    param([object]$Result)

    $carbon = Get-ObjectValue -Object $Result -Name "carbon"
    $runLevel = Get-ObjectValue -Object $carbon -Name "run_level"
    $status = Get-ObjectText -Object $runLevel -Name "carbon_status"
    $value = Get-OptionalNumber -Object $runLevel -Name "carbon_gco2e"
    if (
        $status -notin @("calculated", "estimated", "measured") -or
        $null -eq $value
    ) {
        $value = $null
    }

    return [pscustomobject]@{
        Value = $value
        Status = $status
        EnergySource = Get-ObjectText -Object $runLevel -Name "energy_source"
        EnergyScope = Get-ObjectText -Object $runLevel -Name "energy_scope"
        Intensity = Get-OptionalNumber -Object $runLevel -Name "carbon_intensity_gco2e_per_kwh"
        IntensityUnit = Get-ObjectText -Object $runLevel -Name "carbon_intensity_unit"
        IntensitySource = Get-ObjectText -Object $runLevel -Name "carbon_intensity_source"
        IntensityRegion = Get-ObjectText -Object $runLevel -Name "carbon_intensity_region"
    }
}

function Format-ModelName {
    param([object]$Result)

    $model = Get-ObjectText -Object $Result -Name "final_model_name"
    if ($null -eq $model) {
        $model = Get-ObjectText -Object $Result -Name "best_model_name"
    }
    if ($null -eq $model) {
        $model = Get-ObjectText -Object $Result -Name "final_model_family"
    }
    if ($null -eq $model) {
        return "N/A"
    }

    switch ($model.ToLowerInvariant()) {
        { $_ -in @("lgbm", "lightgbm") } { return "LightGBM" }
        { $_ -in @("xgb", "xgboost") } { return "XGBoost" }
        "catboost" { return "CatBoost" }
        default { return $model }
    }
}

function Format-NumberValue {
    param(
        [object]$Number,
        [string]$Format,
        [string]$Unit
    )

    if ($null -eq $Number) {
        return "N/A"
    }

    $formatString = "{0:" + $Format + "} {1}"
    return ($formatString -f [double]$Number, $Unit).Trim()
}

function Get-MetricDirection {
    param([string]$Metric)

    $metricKey = $Metric.ToLowerInvariant() -replace "[^a-z0-9]", ""
    if ($metricKey -in @(
        "accuracy", "balancedaccuracy", "f1", "f1score", "precision",
        "recall", "rocauc", "auc", "r2", "r2score", "rsquared"
    )) {
        return "higher"
    }
    if ($metricKey -in @(
        "mae", "meanabsoluteerror", "mse", "meansquarederror",
        "rmse", "rootsquarederror", "logloss", "error"
    )) {
        return "lower"
    }

    return $null
}

function Format-SignedNumber {
    param(
        [double]$Number,
        [string]$Format
    )

    $formatString = "{0:" + $Format + "}"
    $formatted = $formatString -f [Math]::Abs($Number)
    if ($Number -gt 0) {
        return "+$formatted"
    }
    if ($Number -lt 0) {
        return "-$formatted"
    }

    return $formatted
}

function Get-ComparisonOutcome {
    param(
        [string]$Label,
        [double]$Baseline,
        [double]$Proposed,
        [bool]$HigherIsBetter,
        [string]$PreferredDescription,
        [string]$DifferenceFormat,
        [string]$DifferenceUnit,
        [double]$DifferenceMultiplier = 1.0
    )

    $difference = $Proposed - $Baseline
    if ($difference -eq 0) {
        $winner = "Tie"
        $outcome = "Tie"
    }
    elseif (
        ($HigherIsBetter -and $difference -gt 0) -or
        (-not $HigherIsBetter -and $difference -lt 0)
    ) {
        $winner = "Proposed"
        $outcome = "Proposed $PreferredDescription"
    }
    else {
        $winner = "Baseline"
        $outcome = "Baseline $PreferredDescription"
    }

    $differenceText = Format-SignedNumber `
        -Number ($difference * $DifferenceMultiplier) `
        -Format $DifferenceFormat
    if ($Baseline -gt 0) {
        $changeText = (Format-SignedNumber -Number (($difference / $Baseline) * 100) -Format "0.00") + "%"
    }
    else {
        $changeText = "N/A (baseline is zero or negative)"
    }

    return [pscustomobject]@{
        Label = $Label
        Winner = $winner
        Line = "$Label`: $outcome; difference (Proposed - Baseline) = $differenceText $DifferenceUnit; change vs Baseline = $changeText."
    }
}

function Format-StudyComparison {
    param(
        [object]$Baseline,
        [object]$Proposed,
        [string]$JournalIssue
    )

    $lines = [System.Collections.Generic.List[string]]::new()
    if ($JournalIssue) {
        $lines.Add("Warning: $JournalIssue")
    }
    foreach ($condition in @($Baseline, $Proposed)) {
        if ($condition.ReadIssue) {
            $lines.Add("Warning: $($condition.ReadIssue)")
        }
    }

    $baselineResult = $Baseline.Result
    $proposedResult = $Proposed.Result
    $baselineDataset = Get-ObjectText -Object $baselineResult -Name "dataset_name"
    $proposedDataset = Get-ObjectText -Object $proposedResult -Name "dataset_name"
    $baselineTask = Get-ObjectText -Object $baselineResult -Name "resolved_task_type"
    if ($null -eq $baselineTask) {
        $baselineTask = Get-ObjectText -Object $baselineResult -Name "task_type"
    }
    $proposedTask = Get-ObjectText -Object $proposedResult -Name "resolved_task_type"
    if ($null -eq $proposedTask) {
        $proposedTask = Get-ObjectText -Object $proposedResult -Name "task_type"
    }

    $baselineEnergy = Get-RunEnergyInfo -Result $baselineResult
    $proposedEnergy = Get-RunEnergyInfo -Result $proposedResult
    $baselineCarbon = Get-RunCarbonInfo -Result $baselineResult
    $proposedCarbon = Get-RunCarbonInfo -Result $proposedResult
    $baselineEnergySource = if ($baselineEnergy.Value -eq $null) {
        "N/A"
    }
    else {
        switch ($baselineEnergy.Source) {
            "windows_emi_v2" { "Windows EMI" }
            "calibrated_process_cpu" { "Calibrated process CPU" }
            default { $baselineEnergy.Source }
        }
    }
    $proposedEnergySource = if ($proposedEnergy.Value -eq $null) {
        "N/A"
    }
    else {
        switch ($proposedEnergy.Source) {
            "windows_emi_v2" { "Windows EMI" }
            "calibrated_process_cpu" { "Calibrated process CPU" }
            default { $proposedEnergy.Source }
        }
    }

    $validationLabel = Get-ScoreRowLabel `
        -BaselineResult $baselineResult `
        -ProposedResult $proposedResult `
        -Kind "Validation"
    $testLabel = Get-ScoreRowLabel `
        -BaselineResult $baselineResult `
        -ProposedResult $proposedResult `
        -Kind "Test"
    $baselineValidation = Format-Score -Result $baselineResult -Field "validation_score" -Kind "Validation"
    $proposedValidation = Format-Score -Result $proposedResult -Field "validation_score" -Kind "Validation"
    $baselineTest = Format-Score -Result $baselineResult -Field "test_score" -Kind "Test"
    $proposedTest = Format-Score -Result $proposedResult -Field "test_score" -Kind "Test"

    $baselineOptuna = [string][char]0x2014
    if ($Baseline.Mode -ne "baseline") {
        $baselineOptuna = Format-NumberValue `
            -Number (Get-OptionalNumber -Object $baselineResult -Name "optuna_time") `
            -Format "0.00" `
            -Unit "sec"
    }
    $proposedOptuna = [string][char]0x2014
    if ($Proposed.Mode -ne "baseline") {
        $proposedOptuna = Format-NumberValue `
            -Number (Get-OptionalNumber -Object $proposedResult -Name "optuna_time") `
            -Format "0.00" `
            -Unit "sec"
    }

    $lines.Add("")
    $lines.Add("Baseline vs Proposed Comparison")
    $lines.Add(("{0,-34} | {1,-30} | {2,-30}" -f "Metric", "Baseline", "Proposed"))
    $lines.Add(("{0} | {1} | {2}" -f ("-" * 34), ("-" * 30), ("-" * 30)))
    $lines.Add(("{0,-34} | {1,-30} | {2,-30}" -f "Dataset", (Format-DisplayName $baselineDataset), (Format-DisplayName $proposedDataset)))
    $lines.Add(("{0,-34} | {1,-30} | {2,-30}" -f "Task Type", (Format-DisplayName $baselineTask), (Format-DisplayName $proposedTask)))
    $lines.Add(("{0,-34} | {1,-30} | {2,-30}" -f "Selected Model", (Format-ModelName $baselineResult), (Format-ModelName $proposedResult)))
    $lines.Add(("{0,-34} | {1,-30} | {2,-30}" -f $validationLabel, $baselineValidation, $proposedValidation))
    $lines.Add(("{0,-34} | {1,-30} | {2,-30}" -f $testLabel, $baselineTest, $proposedTest))
    $lines.Add(("{0,-34} | {1,-30} | {2,-30}" -f "Training Compute Time", (Format-NumberValue -Number (Get-FirstNumber $baselineResult @("training_compute_time", "training_time")) -Format "0.00" -Unit "sec"), (Format-NumberValue -Number (Get-FirstNumber $proposedResult @("training_compute_time", "training_time")) -Format "0.00" -Unit "sec")))
    $lines.Add(("{0,-34} | {1,-30} | {2,-30}" -f "Total Elapsed Time", (Format-NumberValue -Number (Get-FirstNumber $baselineResult @("total_elapsed_time", "end_to_end_elapsed_time")) -Format "0.00" -Unit "sec"), (Format-NumberValue -Number (Get-FirstNumber $proposedResult @("total_elapsed_time", "end_to_end_elapsed_time")) -Format "0.00" -Unit "sec")))
    $lines.Add(("{0,-34} | {1,-30} | {2,-30}" -f "FLAML Search Time", (Format-NumberValue -Number (Get-FirstNumber $baselineResult @("flaml_search_time", "search_time")) -Format "0.00" -Unit "sec"), (Format-NumberValue -Number (Get-FirstNumber $proposedResult @("flaml_search_time", "search_time")) -Format "0.00" -Unit "sec")))
    $lines.Add(("{0,-34} | {1,-30} | {2,-30}" -f "Optuna Tuning Time", $baselineOptuna, $proposedOptuna))
    $lines.Add(("{0,-34} | {1,-30} | {2,-30}" -f "Final Refit Time", (Format-NumberValue -Number (Get-OptionalNumber $baselineResult "final_training_time") -Format "0.00" -Unit "sec"), (Format-NumberValue -Number (Get-OptionalNumber $proposedResult "final_training_time") -Format "0.00" -Unit "sec")))
    $lines.Add(("{0,-34} | {1,-30} | {2,-30}" -f "Whole-Run Energy", (Format-NumberValue -Number $baselineEnergy.Value -Format "0.0000" -Unit "Wh"), (Format-NumberValue -Number $proposedEnergy.Value -Format "0.0000" -Unit "Wh")))
    $lines.Add(("{0,-34} | {1,-30} | {2,-30}" -f "Run-Level Carbon Emissions", (Format-NumberValue -Number $baselineCarbon.Value -Format "0.000000" -Unit "gCO2e"), (Format-NumberValue -Number $proposedCarbon.Value -Format "0.000000" -Unit "gCO2e")))
    $lines.Add(("{0,-34} | {1,-30} | {2,-30}" -f "Energy Source", $baselineEnergySource, $proposedEnergySource))
    $lines.Add(("{0,-34} | {1,-30} | {2,-30}" -f "Experiment Status", $Baseline.Status, $Proposed.Status))
    $lines.Add("Baseline energy scope: $(if ($baselineEnergy.Scope) { $baselineEnergy.Scope } else { 'N/A' })")
    $lines.Add("Proposed energy scope: $(if ($proposedEnergy.Scope) { $proposedEnergy.Scope } else { 'N/A' })")
    $lines.Add("Energy and carbon use saved whole-run records; candidate-stage energy is not used.")

    $lines.Add("")
    $lines.Add("Comparison Summary")
    if ($Baseline.Status -ne "Completed" -or $Proposed.Status -ne "Completed") {
        $lines.Add("Rankings are omitted because one or both conditions did not complete; available saved metrics remain shown above.")
        return $lines.ToArray()
    }

    $baselineTestMetric = Get-ScoreMetric -Result $baselineResult -Kind "Test"
    $proposedTestMetric = Get-ScoreMetric -Result $proposedResult -Kind "Test"
    $baselineTestScore = Get-OptionalNumber -Object $baselineResult -Name "test_score"
    $proposedTestScore = Get-OptionalNumber -Object $proposedResult -Name "test_score"
    $baselineTaskKey = ([string]$baselineTask).ToLowerInvariant()
    $proposedTaskKey = ([string]$proposedTask).ToLowerInvariant()
    $testComparison = $null
    if (
        $null -ne $baselineTestScore -and
        $null -ne $proposedTestScore -and
        $baselineTestMetric -and
        $baselineTestMetric -eq $proposedTestMetric -and
        $baselineTaskKey -eq $proposedTaskKey
    ) {
        $direction = Get-MetricDirection -Metric $baselineTestMetric
        if ($direction) {
            $isProportion = (
                $baselineTaskKey -eq "classification" -and
                ([string]$baselineTestMetric).ToLowerInvariant() -in @(
                    "accuracy", "balanced_accuracy", "f1", "f1_score",
                    "precision", "recall", "roc_auc", "auc"
                )
            )
            $testComparison = Get-ComparisonOutcome `
                -Label "Test Performance" `
                -Baseline $baselineTestScore `
                -Proposed $proposedTestScore `
                -HigherIsBetter ($direction -eq "higher") `
                -PreferredDescription "had better test performance" `
                -DifferenceFormat $(if ($isProportion) { "0.00" } else { "0.0000" }) `
                -DifferenceUnit $(if ($isProportion) { "percentage points" } else { "score units" }) `
                -DifferenceMultiplier $(if ($isProportion) { 100.0 } else { 1.0 })
            $lines.Add($testComparison.Line)
        }
        else {
            $lines.Add("Test Performance: Cannot rank the saved metric '$baselineTestMetric' because its direction is unknown.")
        }
    }
    else {
        $lines.Add("Test Performance: N/A (a score, task type, or matching metric is unavailable).")
    }

    $baselineElapsed = Get-FirstNumber -Object $baselineResult -Names @("total_elapsed_time", "end_to_end_elapsed_time")
    $proposedElapsed = Get-FirstNumber -Object $proposedResult -Names @("total_elapsed_time", "end_to_end_elapsed_time")
    $timeComparison = $null
    if ($null -ne $baselineElapsed -and $null -ne $proposedElapsed) {
        $timeComparison = Get-ComparisonOutcome `
            -Label "Total Elapsed Time" `
            -Baseline $baselineElapsed `
            -Proposed $proposedElapsed `
            -HigherIsBetter $false `
            -PreferredDescription "was faster" `
            -DifferenceFormat "0.00" `
            -DifferenceUnit "sec"
        $lines.Add($timeComparison.Line)
    }
    else {
        $lines.Add("Total Elapsed Time: N/A (a saved time value is unavailable).")
    }

    $energyComparison = $null
    if ($null -eq $baselineEnergy.Value -or $null -eq $proposedEnergy.Value) {
        $lines.Add("Energy Consumption: N/A (a whole-run energy measurement is unavailable).")
    }
    elseif (
        -not $baselineEnergy.Source -or
        -not $baselineEnergy.Scope -or
        $baselineEnergy.Source -cne $proposedEnergy.Source -or
        $baselineEnergy.Scope -cne $proposedEnergy.Scope
    ) {
        $lines.Add("Energy Consumption: Not directly comparable (energy source or scope differs).")
    }
    else {
        $energyComparison = Get-ComparisonOutcome `
            -Label "Energy Consumption" `
            -Baseline $baselineEnergy.Value `
            -Proposed $proposedEnergy.Value `
            -HigherIsBetter $false `
            -PreferredDescription "used less energy" `
            -DifferenceFormat "0.0000" `
            -DifferenceUnit "Wh"
        $lines.Add($energyComparison.Line)
    }

    $carbonComparison = $null
    if ($null -eq $baselineCarbon.Value -or $null -eq $proposedCarbon.Value) {
        $lines.Add("Carbon Emissions: N/A (a run-level carbon value is unavailable).")
    }
    elseif (
        -not $baselineCarbon.EnergySource -or
        -not $baselineCarbon.EnergyScope -or
        -not $baselineCarbon.IntensitySource -or
        $baselineCarbon.EnergySource -cne $proposedCarbon.EnergySource -or
        $baselineCarbon.EnergyScope -cne $proposedCarbon.EnergyScope -or
        $baselineCarbon.IntensitySource -cne $proposedCarbon.IntensitySource -or
        $baselineCarbon.IntensityUnit -cne $proposedCarbon.IntensityUnit -or
        $baselineCarbon.IntensityRegion -cne $proposedCarbon.IntensityRegion -or
        $null -eq $baselineCarbon.Intensity -or
        $null -eq $proposedCarbon.Intensity -or
        [Math]::Abs($baselineCarbon.Intensity - $proposedCarbon.Intensity) -gt 1e-12
    ) {
        $lines.Add("Carbon Emissions: Not directly comparable (underlying energy or carbon-intensity metadata differs).")
    }
    else {
        $carbonComparison = Get-ComparisonOutcome `
            -Label "Carbon Emissions" `
            -Baseline $baselineCarbon.Value `
            -Proposed $proposedCarbon.Value `
            -HigherIsBetter $false `
            -PreferredDescription "had lower estimated carbon emissions" `
            -DifferenceFormat "0.000000" `
            -DifferenceUnit "gCO2e"
        $lines.Add($carbonComparison.Line)
    }

    $resourceWinners = @()
    if (
        $null -ne $testComparison -and
        $testComparison.Winner -in @("Baseline", "Proposed")
    ) {
        foreach ($comparison in @($timeComparison, $energyComparison, $carbonComparison)) {
            if (
                $null -ne $comparison -and
                $comparison.Winner -in @("Baseline", "Proposed") -and
                $comparison.Winner -ne $testComparison.Winner
            ) {
                switch ($comparison.Label) {
                    "Total Elapsed Time" {
                        $resourceWinners += "$($comparison.Winner) was faster (total elapsed time)"
                    }
                    "Energy Consumption" {
                        $resourceWinners += "$($comparison.Winner) used less energy"
                    }
                    "Carbon Emissions" {
                        $resourceWinners += "$($comparison.Winner) had lower carbon emissions"
                    }
                }
            }
        }
    }
    if ($null -ne $testComparison -and $resourceWinners.Count -gt 0) {
        $lines.Add("Trade-off: $($testComparison.Winner) had better test performance, while $($resourceWinners -join ' and ').")
    }
    $lines.Add("No overall winner is inferred; consider test performance and resource outcomes separately.")
    return $lines.ToArray()
}

function Get-StudyComparisonOutput {
    param([string]$StudyDirectory)

    $attemptsPath = Join-Path $StudyDirectory "attempts.json"
    $attempts = @()
    $journalIssue = $null
    if (Test-Path -LiteralPath $attemptsPath -PathType Leaf) {
        try {
            $journal = Get-Content -LiteralPath $attemptsPath -Raw | ConvertFrom-Json
            $attempts = @($journal.attempts)
        }
        catch {
            $journalIssue = "Could not read attempts.json: $($_.Exception.Message)"
        }
    }
    else {
        $journalIssue = "attempts.json was not found."
    }

    $baseline = Get-ConditionReportData `
        -StudyDirectory $StudyDirectory `
        -Attempts $attempts `
        -Mode "baseline"
    $proposed = Get-ConditionReportData `
        -StudyDirectory $StudyDirectory `
        -Attempts $attempts `
        -Mode "contribution"
    return Format-StudyComparison `
        -Baseline $baseline `
        -Proposed $proposed `
        -JournalIssue $journalIssue
}

if (-not (Test-Path -LiteralPath $pythonPath -PathType Leaf)) {
    throw "Project virtual-environment Python was not found: $pythonPath"
}
if (-not (Test-Path -LiteralPath $runnerPath -PathType Leaf)) {
    throw "Research runner was not found: $runnerPath"
}
if (-not (Test-Path -LiteralPath $reportGeneratorPath -PathType Leaf)) {
    throw "Experiment report generator was not found: $reportGeneratorPath"
}
if (-not (Test-Path -LiteralPath $researchRoot -PathType Container)) {
    throw "Research output root was not found: $researchRoot"
}

$selectedDataset = $datasetSettings[$Dataset]
$datasetPath = Join-Path $researchRoot $selectedDataset.path
if (-not (Test-Path -LiteralPath $datasetPath -PathType Leaf)) {
    throw "Dataset was not found: $datasetPath"
}

$timestamp = [DateTime]::UtcNow.ToString("yyyyMMddTHHmmssfffZ")
$studyId = "manual_{0}_seed{1}_{2}s_{3}" -f $Dataset, $Seed, $TimeBudgetSeconds, $timestamp
$configPath = Join-Path $researchRoot "$studyId.config.json"
$outputPath = Join-Path $researchRoot $studyId
$exitCodeCapturePath = Join-Path $researchRoot "$studyId.exitcode.capture"
$runnerBootstrapPath = Join-Path $researchRoot "$studyId.runner.cmd"

if (Test-Path -LiteralPath $configPath) {
    throw "Refusing to overwrite an existing configuration: $configPath"
}
if (Test-Path -LiteralPath $outputPath) {
    throw "Refusing to reuse an existing study output: $outputPath"
}
if (
    (Test-Path -LiteralPath $exitCodeCapturePath) -or
    (Test-Path -LiteralPath $runnerBootstrapPath)
) {
    throw "Refusing to overwrite existing runner status files for study: $studyId"
}

$configuration = [ordered]@{
    study_id = $studyId
    output_dir = $studyId
    datasets = @(
        [ordered]@{
            path = $selectedDataset.path
            target_column = $selectedDataset.target_column
            dataset_name = $Dataset
        }
    )
    modes = @("baseline", "contribution")
    seeds = @($Seed)
    requested_budgets = @($TimeBudgetSeconds)
    repetitions = 1
}
$json = ConvertTo-Json -InputObject $configuration -Depth 5
$encoding = [System.Text.UTF8Encoding]::new($false)
$bytes = $encoding.GetBytes($json + [Environment]::NewLine)
$stream = [System.IO.File]::Open(
    $configPath,
    [System.IO.FileMode]::CreateNew,
    [System.IO.FileAccess]::Write,
    [System.IO.FileShare]::None
)
try {
    $stream.Write($bytes, 0, $bytes.Length)
}
finally {
    $stream.Dispose()
}

$carbonEnvironment = [ordered]@{
    CARBON_INTENSITY_VALUE = "351.64249532643004"
    CARBON_INTENSITY_UNIT = "gCO2e/kWh"
    CARBON_INTENSITY_SOURCE = "US EPA 2025 GHG Emission Factors Hub, Table 6 (EPA eGRID2023 US Average; AR5 GWPs)"
    CARBON_INTENSITY_REGION = "US Average (2023 eGRID)"
}
$previousCarbonEnvironment = @{}
foreach ($name in $carbonEnvironment.Keys) {
    $previousCarbonEnvironment[$name] = [Environment]::GetEnvironmentVariable(
        $name,
        [EnvironmentVariableTarget]::Process
    )
    [Environment]::SetEnvironmentVariable(
        $name,
        $carbonEnvironment[$name],
        [EnvironmentVariableTarget]::Process
    )
}

$optunaOverrides = @(
    "OPTUNA_N_TRIALS",
    "OPTUNA_MIN_REMAINING_SECONDS"
) | Where-Object { Test-Path -LiteralPath "Env:$_" }
if ($optunaOverrides.Count -gt 0) {
    Write-Warning ((
        "The current shell sets Optuna overrides ({0}); they will be inherited. " +
        "Clear them if you want the runner's default Optuna settings."
    ) -f ($optunaOverrides -join ", "))
}

Write-Host "Dataset: $($selectedDataset.display_name)"
Write-Host "Seed: $Seed"
Write-Host "Budget: $TimeBudgetSeconds seconds per condition"
Write-Host "Study: $studyId"
Write-Host "Carbon factor: EPA eGRID2023 US average (recorded benchmark)"
Write-Host "Results will be saved at: $outputPath"

$runnerExitCode = $null
try {
    Push-Location $projectRoot
    try {
        $batchSafePythonPath = $pythonPath.Replace("%", "%%")
        $batchSafeRunnerPath = $runnerPath.Replace("%", "%%")
        $batchSafeConfigPath = $configPath.Replace("%", "%%")
        $batchSafeExitCodePath = $exitCodeCapturePath.Replace("%", "%%")
        $runnerCommand = '"{0}" "{1}" --config "{2}"' -f `
            $batchSafePythonPath,
            $batchSafeRunnerPath,
            $batchSafeConfigPath
        $runnerBootstrap = @(
            "@echo off"
            "setlocal"
            $runnerCommand
            'set "runner_exit_code=%errorlevel%"'
            ('>"{0}" echo %runner_exit_code%' -f $batchSafeExitCodePath)
            "exit /b %runner_exit_code%"
        ) -join "`r`n"
        $bootstrapBytes = [System.Text.Encoding]::Default.GetBytes(
            $runnerBootstrap + "`r`n"
        )
        $bootstrapStream = [System.IO.File]::Open(
            $runnerBootstrapPath,
            [System.IO.FileMode]::CreateNew,
            [System.IO.FileAccess]::Write,
            [System.IO.FileShare]::None
        )
        try {
            $bootstrapStream.Write($bootstrapBytes, 0, $bootstrapBytes.Length)
        }
        finally {
            $bootstrapStream.Dispose()
        }

        $process = Start-Process `
            -FilePath $env:ComSpec `
            -ArgumentList "/d /c `"$runnerBootstrapPath`"" `
            -WorkingDirectory $projectRoot `
            -NoNewWindow `
            -PassThru

        while (-not $process.HasExited) {
            Start-Sleep -Milliseconds 500
            $process.Refresh()
        }

        $process.WaitForExit()
        $process.Refresh()
        if (-not $process.HasExited) {
            throw "Python runner command file did not exit after waiting (PID: $($process.Id))."
        }
        if (-not (Test-Path -LiteralPath $exitCodeCapturePath -PathType Leaf)) {
            throw "Python runner command file exited without reporting the runner exit code (PID: $($process.Id))."
        }
        $exitCodeText = (Get-Content -LiteralPath $exitCodeCapturePath -Raw).Trim()
        if ([string]::IsNullOrWhiteSpace($exitCodeText)) {
            throw "Python runner command file exited but wrote no runner exit code."
        }
        $parsedExitCode = 0
        if (-not [int]::TryParse($exitCodeText, [ref]$parsedExitCode)) {
            throw "Python runner reported a non-integer exit code: '$exitCodeText'."
        }
        $runnerExitCode = $parsedExitCode
        Remove-Item -LiteralPath $exitCodeCapturePath
        Remove-Item -LiteralPath $runnerBootstrapPath
    }
    finally {
        Pop-Location
    }
}
finally {
    foreach ($name in $carbonEnvironment.Keys) {
        [Environment]::SetEnvironmentVariable(
            $name,
            $previousCarbonEnvironment[$name],
            [EnvironmentVariableTarget]::Process
        )
    }
}

Write-Host "Runner exit code: $runnerExitCode"
$reportGeneratorExitCode = $null
try {
    & $pythonPath $reportGeneratorPath --study $outputPath
    $reportGeneratorExitCode = $LASTEXITCODE
    if ($reportGeneratorExitCode -ne 0) {
        Write-Warning "Could not generate the experiment text report (report generator exit code: $reportGeneratorExitCode). Saved experiment results were preserved."
    }
}
catch {
    Write-Warning "Could not generate the experiment text report: $($_.Exception.Message). Saved experiment results were preserved."
}

$comparisonLines = @(Get-StudyComparisonOutput -StudyDirectory $outputPath)
foreach ($line in $comparisonLines) {
    Write-Host $line
}

if ($runnerExitCode -ne 0) {
    throw "Research study did not complete successfully (runner exit code: $runnerExitCode). Review the research runner output and study records."
}
