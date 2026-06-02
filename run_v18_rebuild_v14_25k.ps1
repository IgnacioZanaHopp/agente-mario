# run_v18_rebuild_v14_25k.ps1
# Launcher preparado para v18_rebuild_v14_25k. No se ejecuta automaticamente.
# Reconstruye una configuracion tipo v14 desde evidencia CSV, manteniendo DQN vanilla.

param(
    [string]$EnvName = "SuperMarioBros-1-1-v0",
    [int[]]$Seeds = @(42),
    [int]$Episodes = 25000,
    [int]$StageEpisodes = 0,
    [int]$EvalEpisodes = 50,
    [double]$Epsilon = 0.0,
    [string]$Version = "v18_rebuild_v14_25k",
    [string]$DecisionCsv = "analysis\v18_rebuild_v14_25k_decisions_seed{seed}_{timestamp}.csv",
    [string]$ResumeFrom = "",
    [int]$ResumeEpisodeOffset = 0
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ProjectRoot = $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($ProjectRoot)) {
    $ProjectRoot = (Get-Location).Path
}
Set-Location -Path $ProjectRoot

$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -Path $PythonExe -PathType Leaf)) {
    $PythonExe = "python"
}

function Get-LevelId {
    param([Parameter(Mandatory = $true)][string]$Name)
    if ($Name -match "SuperMarioBros-(\d+)-(\d+)-v\d+") {
        return "$($Matches[1])-$($Matches[2])"
    }
    return $Name
}

function Set-RebuildV14Environment {
    param(
        [Parameter(Mandatory = $true)][string]$RunEnvName,
        [Parameter(Mandatory = $true)][string]$LevelId,
        [Parameter(Mandatory = $true)][int]$Seed,
        [Parameter(Mandatory = $true)][string]$Timestamp,
        [Parameter(Mandatory = $true)][string]$ResultsDir,
        [Parameter(Mandatory = $true)][string]$ModelDir,
        [Parameter(Mandatory = $true)][string]$RunVersion,
        [Parameter(Mandatory = $true)][int]$RunEpisodes
    )

    $env:DQN_TRAINING_VERSION = $RunVersion
    $env:DQN_ENV_NAME = $RunEnvName
    $env:DQN_LEVEL_ID = $LevelId
    $env:DQN_SEED = [string]$Seed
    $env:DQN_EPISODES = [string]$RunEpisodes
    $env:DQN_RUN_TIMESTAMP = $Timestamp
    $env:DQN_RESULTS_DIR = $ResultsDir
    $env:DQN_MODEL_OUTPUT_DIR = $ModelDir

    # v18_rebuild_v14_25k: reconstruccion desde evidencia CSV v14.
    # Epsilon cae a 0.05 alrededor de 15000 episodios y se evitan castigos
    # negativos agresivos que no aparecen reflejados en los CSV v14.
    $env:DQN_LEARNING_RATE = "5e-5"
    $env:DQN_EPSILON_MIN = "0.05"
    $env:DQN_EPSILON_DECAY_EPISODES = "15000"
    $env:DQN_CURRICULUM_SWITCH_AVG_MAX_X = "500.0"
    $env:DQN_DEATH_PENALTY = "0.0"
    $env:DQN_TRAIN_DEATH_PENALTY = "0.0"
    $env:DQN_STAGNATION_PENALTY = "0.0"
    $env:DQN_X_POSITION_REWARD_SCALE = "0.1"
    $env:DQN_SAVE_COMPLETED_CHECKPOINTS = "0"
    $env:DQN_MODEL_CHECKPOINT_EVERY = "5000"
}

function Get-StageThreshold {
    param([Parameter(Mandatory = $true)][int]$StageEpisodes)
    if ($StageEpisodes -eq 25000) { return 0.40 }
    if ($StageEpisodes -eq 30000) { return 0.45 }
    if ($StageEpisodes -eq 40000) { return 0.50 }
    return $null
}

function Get-Decision {
    param(
        [Parameter(Mandatory = $true)][int]$StageEpisodes,
        [Parameter(Mandatory = $true)][double]$BestCompletionRate
    )

    $Threshold = Get-StageThreshold -StageEpisodes $StageEpisodes
    if ($StageEpisodes -eq 50000) {
        return [PSCustomObject]@{
            Decision = "FINAL_REPORT"
            Reason = "Hito final; se reporta resultado."
            ShouldStop = $false
        }
    }
    if ($null -eq $Threshold) {
        return [PSCustomObject]@{
            Decision = "REPORT_UNDEFINED_STAGE"
            Reason = "No hay regla de corte definida para este numero de episodios."
            ShouldStop = $false
        }
    }
    if ($BestCompletionRate -lt $Threshold) {
        return [PSCustomObject]@{
            Decision = "STOP"
            Reason = "completion_rate $BestCompletionRate < umbral $Threshold para $StageEpisodes episodios."
            ShouldStop = $true
        }
    }

    return [PSCustomObject]@{
        Decision = "PASS_MANUAL_NEXT_STAGE"
        Reason = "completion_rate $BestCompletionRate >= umbral $Threshold. Puede continuarse con -ResumeFrom si se decide extender."
        ShouldStop = $false
    }
}

function Add-DecisionRow {
    param(
        [Parameter(Mandatory = $true)][string]$CsvPath,
        [Parameter(Mandatory = $true)][string]$RunEnvName,
        [Parameter(Mandatory = $true)][int]$Seed,
        [Parameter(Mandatory = $true)][int]$StageEpisodes,
        [Parameter(Mandatory = $true)][string]$BestCheckpoint,
        [Parameter(Mandatory = $true)][double]$BestCompletionRate,
        [Parameter(Mandatory = $true)][string]$Decision,
        [Parameter(Mandatory = $true)][string]$Reason
    )

    $FullPath = Join-Path $ProjectRoot $CsvPath
    $Parent = Split-Path -Parent $FullPath
    if (-not [string]::IsNullOrWhiteSpace($Parent)) {
        New-Item -ItemType Directory -Path $Parent -Force | Out-Null
    }

    $Row = [PSCustomObject]@{
        env_name = $RunEnvName
        seed = $Seed
        stage_episodes = $StageEpisodes
        best_checkpoint = $BestCheckpoint
        best_completion_rate = $BestCompletionRate
        decision = $Decision
        reason = $Reason
    }

    if (Test-Path -Path $FullPath -PathType Leaf) {
        $Row | Export-Csv -Path $FullPath -NoTypeInformation -Append -Encoding UTF8
    }
    else {
        $Row | Export-Csv -Path $FullPath -NoTypeInformation -Encoding UTF8
    }
}

function Get-DecisionCsvForSeed {
    param(
        [Parameter(Mandatory = $true)][string]$CsvPattern,
        [Parameter(Mandatory = $true)][int]$Seed,
        [Parameter(Mandatory = $true)][string]$Timestamp
    )

    $ResolvedPath = $CsvPattern.Replace("{seed}", [string]$Seed).Replace("{timestamp}", $Timestamp)
    if ($ResolvedPath -ne $CsvPattern) {
        return $ResolvedPath
    }

    $Parent = Split-Path -Parent $CsvPattern
    $Leaf = Split-Path -Leaf $CsvPattern
    $BaseName = [System.IO.Path]::GetFileNameWithoutExtension($Leaf)
    $Extension = [System.IO.Path]::GetExtension($Leaf)
    if ([string]::IsNullOrWhiteSpace($Parent)) {
        $Parent = "analysis"
    }
    if ([string]::IsNullOrWhiteSpace($BaseName)) {
        $BaseName = "v18_rebuild_v14_25k_decisions"
    }
    if ([string]::IsNullOrWhiteSpace($Extension)) {
        $Extension = ".csv"
    }

    return (Join-Path $Parent ("{0}_seed{1}_{2}{3}" -f $BaseName, $Seed, $Timestamp, $Extension))
}

function Set-ObjectProperty {
    param(
        [Parameter(Mandatory = $true)][object]$Object,
        [Parameter(Mandatory = $true)][string]$Name,
        [AllowNull()][object]$Value
    )

    $Object | Add-Member -NotePropertyName $Name -NotePropertyValue $Value -Force
}

$LevelId = Get-LevelId -Name $EnvName
$EffectiveStageEpisodes = $StageEpisodes
if ($EffectiveStageEpisodes -le 0) {
    $EffectiveStageEpisodes = $ResumeEpisodeOffset + $Episodes
}

foreach ($Seed in $Seeds) {
    $Timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $ResultsDir = Join-Path $ProjectRoot ("results_$Version\$LevelId\seed$Seed\$Timestamp")
    $ModelDir = Join-Path $ProjectRoot ("models\$Version\$LevelId\seed$Seed\$Timestamp")
    $EvalCsv = Join-Path $ResultsDir "checkpoint_evaluation.csv"
    $DecisionCsvForSeed = Get-DecisionCsvForSeed -CsvPattern $DecisionCsv -Seed $Seed -Timestamp $Timestamp

    if (Test-Path -Path $ResultsDir) {
        throw "No se sobrescribe results_dir existente: $ResultsDir"
    }
    if (Test-Path -Path $ModelDir) {
        throw "No se sobrescribe model_dir existente: $ModelDir"
    }

    New-Item -ItemType Directory -Path $ResultsDir -Force | Out-Null
    New-Item -ItemType Directory -Path $ModelDir -Force | Out-Null

    Set-RebuildV14Environment `
        -RunEnvName $EnvName `
        -LevelId $LevelId `
        -Seed $Seed `
        -Timestamp $Timestamp `
        -ResultsDir $ResultsDir `
        -ModelDir $ModelDir `
        -RunVersion $Version `
        -RunEpisodes $Episodes

    Write-Host ""
    Write-Host "=== v18_rebuild_v14_25k | env=$EnvName | seed=$Seed | episodes=$Episodes | stage=$EffectiveStageEpisodes | timestamp=$Timestamp ===" -ForegroundColor Cyan
    Write-Host "Results: $ResultsDir"
    Write-Host "Models:  $ModelDir"
    Write-Host "Decision CSV: $DecisionCsvForSeed"
    if (-not [string]::IsNullOrWhiteSpace($ResumeFrom)) {
        Write-Host "ResumeFrom: $ResumeFrom"
        Write-Host "ResumeEpisodeOffset: $ResumeEpisodeOffset"
    }

    $TrainArgs = @(
        "train.py",
        "--seed", [string]$Seed,
        "--episodes", [string]$Episodes,
        "--output", $ResultsDir
    )
    if (-not [string]::IsNullOrWhiteSpace($ResumeFrom)) {
        $TrainArgs += @(
            "--resume_from", $ResumeFrom,
            "--resume_episode_offset", [string]$ResumeEpisodeOffset
        )
    }

    & $PythonExe @TrainArgs
    if ($LASTEXITCODE -ne 0) {
        throw "train.py fallo para seed $Seed con codigo $LASTEXITCODE"
    }

    & $PythonExe evaluate_checkpoints.py `
        --env_name $EnvName `
        --model_dir $ModelDir `
        --results_dir $ResultsDir `
        --seed $Seed `
        --episodes $EvalEpisodes `
        --epsilon $Epsilon `
        --output_csv $EvalCsv
    if ($LASTEXITCODE -ne 0) {
        throw "evaluate_checkpoints.py fallo para seed $Seed con codigo $LASTEXITCODE"
    }

    $Best = Import-Csv -Path $EvalCsv | Select-Object -First 1
    if ($null -eq $Best) {
        throw "No hay filas de evaluacion en $EvalCsv"
    }

    $BestCompletionRate = [double]$Best.completion_rate
    $DecisionInfo = Get-Decision -StageEpisodes $EffectiveStageEpisodes -BestCompletionRate $BestCompletionRate

    Add-DecisionRow `
        -CsvPath $DecisionCsvForSeed `
        -RunEnvName $EnvName `
        -Seed $Seed `
        -StageEpisodes $EffectiveStageEpisodes `
        -BestCheckpoint $Best.checkpoint_path `
        -BestCompletionRate $BestCompletionRate `
        -Decision $DecisionInfo.Decision `
        -Reason $DecisionInfo.Reason

    $ManifestPath = Join-Path $ResultsDir "manifest.json"
    if (Test-Path -Path $ManifestPath -PathType Leaf) {
        $Manifest = Get-Content -Path $ManifestPath -Raw | ConvertFrom-Json
        Set-ObjectProperty -Object $Manifest -Name "best_checkpoint" -Value $Best.checkpoint_path
        Set-ObjectProperty -Object $Manifest -Name "best_completion_rate" -Value $BestCompletionRate
        Set-ObjectProperty -Object $Manifest -Name "checkpoint_evaluation_csv" -Value $EvalCsv
        Set-ObjectProperty -Object $Manifest -Name "rebuild_v14_stage_episodes" -Value $EffectiveStageEpisodes
        Set-ObjectProperty -Object $Manifest -Name "rebuild_v14_stage_additional_episodes" -Value $Episodes
        Set-ObjectProperty -Object $Manifest -Name "rebuild_v14_resume_from" -Value $ResumeFrom
        Set-ObjectProperty -Object $Manifest -Name "rebuild_v14_resume_episode_offset" -Value $ResumeEpisodeOffset
        Set-ObjectProperty -Object $Manifest -Name "rebuild_v14_decision" -Value $DecisionInfo.Decision
        Set-ObjectProperty -Object $Manifest -Name "rebuild_v14_decision_reason" -Value $DecisionInfo.Reason
        Set-ObjectProperty -Object $Manifest -Name "rebuild_v14_evidence_source" -Value "CSVs v14 historicos de 25000 episodios para seeds 42, 123 y 456"
        if ($null -ne $Manifest.hyperparameters) {
            Set-ObjectProperty -Object $Manifest.hyperparameters -Name "success_replay_repeat" -Value 3
            Set-ObjectProperty -Object $Manifest.hyperparameters -Name "v18_config_file" -Value "config_v18_rebuild_v14_25k.json"
        }
        $Manifest | ConvertTo-Json -Depth 8 | Set-Content -Path $ManifestPath -Encoding UTF8
    }

    Write-Host "Mejor checkpoint: $($Best.checkpoint_path)"
    Write-Host "Completion rate: $BestCompletionRate"
    Write-Host "Decision: $($DecisionInfo.Decision)"
    Write-Host "Reason: $($DecisionInfo.Reason)"

    if ($DecisionInfo.ShouldStop) {
        Write-Host "STOP: $($DecisionInfo.Reason)" -ForegroundColor Red
        exit 2
    }
}

exit 0
