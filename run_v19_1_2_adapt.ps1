# run_v19_1_2_adapt.ps1
# Launcher preparado para v19_1_2_adapt. No se ejecuta automaticamente.
# Mantiene DQN vanilla y RIGHT_ONLY; usa DQN_* env vars soportadas por config.py.

param(
    [string]$EnvName = "SuperMarioBros-1-2-v0",
    [int[]]$Seeds = @(42),
    [int]$Episodes = 25000,
    [int]$EvalEpisodes = 50,
    [Alias("Epsilon")]
    [double]$EvalEpsilon = 0.05,
    [string]$Version = "v19_1_2_adapt",
    [string]$DecisionCsv = "analysis\v19_1_2_adapt_decisions_seed{seed}_{timestamp}.csv",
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

function Set-V19Environment {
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

    # v19_1_2_adapt: World 1-2 adaptation with vanilla DQN and RIGHT_ONLY.
    $env:DQN_LEARNING_RATE = "5e-5"
    $env:DQN_EPSILON_MIN = "0.05"
    $env:DQN_EPSILON_DECAY_EPISODES = "20000"
    $env:DQN_CURRICULUM_SWITCH_AVG_MAX_X = "350.0"
    $env:DQN_CURRICULUM_PHASE1_X_TARGET = "1000"
    $env:DQN_DEATH_PENALTY = "0.0"
    $env:DQN_TRAIN_DEATH_PENALTY = "0.0"
    $env:DQN_STAGNATION_PENALTY = "0.0"
    $env:DQN_X_POSITION_REWARD_SCALE = "0.1"
    $env:DQN_SAVE_COMPLETED_CHECKPOINTS = "0"
    $env:DQN_MODEL_CHECKPOINT_EVERY = "5000"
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
        $BaseName = "v19_1_2_adapt_decisions"
    }
    if ([string]::IsNullOrWhiteSpace($Extension)) {
        $Extension = ".csv"
    }

    return (Join-Path $Parent ("{0}_seed{1}_{2}{3}" -f $BaseName, $Seed, $Timestamp, $Extension))
}

function Add-DecisionRow {
    param(
        [Parameter(Mandatory = $true)][string]$CsvPath,
        [Parameter(Mandatory = $true)][string]$RunEnvName,
        [Parameter(Mandatory = $true)][int]$Seed,
        [Parameter(Mandatory = $true)][int]$Episodes,
        [Parameter(Mandatory = $true)][string]$Timestamp,
        [Parameter(Mandatory = $true)][string]$ResultsDir,
        [Parameter(Mandatory = $true)][string]$ModelDir,
        [Parameter(Mandatory = $true)][string]$BestCheckpoint,
        [Parameter(Mandatory = $true)][double]$BestCompletionRate,
        [Parameter(Mandatory = $true)][double]$BestAvgX,
        [Parameter(Mandatory = $true)][double]$EvalEpsilon,
        [Parameter(Mandatory = $true)][string]$ResumeFrom,
        [Parameter(Mandatory = $true)][int]$ResumeEpisodeOffset
    )

    $FullPath = Join-Path $ProjectRoot $CsvPath
    $Parent = Split-Path -Parent $FullPath
    if (-not [string]::IsNullOrWhiteSpace($Parent)) {
        New-Item -ItemType Directory -Path $Parent -Force | Out-Null
    }

    $Row = [PSCustomObject]@{
        training_version = "v19_1_2_adapt"
        env_name = $RunEnvName
        seed = $Seed
        episodes = $Episodes
        timestamp = $Timestamp
        results_dir = $ResultsDir
        model_dir = $ModelDir
        best_checkpoint = $BestCheckpoint
        best_completion_rate = $BestCompletionRate
        best_avg_x_pos = $BestAvgX
        eval_epsilon = $EvalEpsilon
        resume_from = $ResumeFrom
        resume_episode_offset = $ResumeEpisodeOffset
        decision = "REPORT_ONLY"
        reason = "v19_1_2_adapt registra evaluacion; no aplica corte automatico."
    }

    if (Test-Path -Path $FullPath -PathType Leaf) {
        $Row | Export-Csv -Path $FullPath -NoTypeInformation -Append -Encoding UTF8
    }
    else {
        $Row | Export-Csv -Path $FullPath -NoTypeInformation -Encoding UTF8
    }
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

    Set-V19Environment `
        -RunEnvName $EnvName `
        -LevelId $LevelId `
        -Seed $Seed `
        -Timestamp $Timestamp `
        -ResultsDir $ResultsDir `
        -ModelDir $ModelDir `
        -RunVersion $Version `
        -RunEpisodes $Episodes

    Write-Host ""
    Write-Host "=== v19_1_2_adapt | env=$EnvName | seed=$Seed | episodes=$Episodes | timestamp=$Timestamp ===" -ForegroundColor Cyan
    Write-Host "Results: $ResultsDir"
    Write-Host "Models:  $ModelDir"
    Write-Host "Decision CSV: $DecisionCsvForSeed"
    Write-Host "Evaluation epsilon: $EvalEpsilon"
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
        --epsilon $EvalEpsilon `
        --output_csv $EvalCsv
    if ($LASTEXITCODE -ne 0) {
        throw "evaluate_checkpoints.py fallo para seed $Seed con codigo $LASTEXITCODE"
    }

    $Best = Import-Csv -Path $EvalCsv | Select-Object -First 1
    if ($null -eq $Best) {
        throw "No hay filas de evaluacion en $EvalCsv"
    }

    $BestCompletionRate = [double]$Best.completion_rate
    $BestAvgX = [double]$Best.avg_x_pos

    Add-DecisionRow `
        -CsvPath $DecisionCsvForSeed `
        -RunEnvName $EnvName `
        -Seed $Seed `
        -Episodes $Episodes `
        -Timestamp $Timestamp `
        -ResultsDir $ResultsDir `
        -ModelDir $ModelDir `
        -BestCheckpoint $Best.checkpoint_path `
        -BestCompletionRate $BestCompletionRate `
        -BestAvgX $BestAvgX `
        -EvalEpsilon $EvalEpsilon `
        -ResumeFrom $ResumeFrom `
        -ResumeEpisodeOffset $ResumeEpisodeOffset

    $ManifestPath = Join-Path $ResultsDir "manifest.json"
    if (Test-Path -Path $ManifestPath -PathType Leaf) {
        $Manifest = Get-Content -Path $ManifestPath -Raw | ConvertFrom-Json
        Set-ObjectProperty -Object $Manifest -Name "best_checkpoint" -Value $Best.checkpoint_path
        Set-ObjectProperty -Object $Manifest -Name "best_completion_rate" -Value $BestCompletionRate
        Set-ObjectProperty -Object $Manifest -Name "best_avg_x_pos_eval" -Value $BestAvgX
        Set-ObjectProperty -Object $Manifest -Name "checkpoint_evaluation_csv" -Value $EvalCsv
        Set-ObjectProperty -Object $Manifest -Name "v19_config_file" -Value "config_v19_1_2_adapt.json"
        Set-ObjectProperty -Object $Manifest -Name "v19_eval_epsilon" -Value $EvalEpsilon
        Set-ObjectProperty -Object $Manifest -Name "v19_action_space" -Value "RIGHT_ONLY"
        Set-ObjectProperty -Object $Manifest -Name "v19_curriculum_note" -Value "CURRICULUM_PHASE1_X_TARGET=1000 y CURRICULUM_SWITCH_AVG_MAX_X=350.0 para evitar el anclaje en x aprox 500."
        Set-ObjectProperty -Object $Manifest -Name "v19_decision_csv" -Value $DecisionCsvForSeed
        if ($null -ne $Manifest.hyperparameters) {
            Set-ObjectProperty -Object $Manifest.hyperparameters -Name "epsilon_end" -Value 0.05
            Set-ObjectProperty -Object $Manifest.hyperparameters -Name "success_replay_repeat" -Value 3
            Set-ObjectProperty -Object $Manifest.hyperparameters -Name "v19_config_file" -Value "config_v19_1_2_adapt.json"
        }
        $Manifest | ConvertTo-Json -Depth 8 | Set-Content -Path $ManifestPath -Encoding UTF8
    }

    Write-Host "Mejor checkpoint: $($Best.checkpoint_path)"
    Write-Host "Completion rate: $BestCompletionRate"
    Write-Host "Avg x pos: $BestAvgX"
}

exit 0
