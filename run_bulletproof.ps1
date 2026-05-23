# run_bulletproof.ps1
# Cola desatendida y tolerante a fallos para entrenar/evaluar DQN por mundo y semilla.

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# Raiz del proyecto: el directorio donde vive este script.
$ProjectRoot = $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($ProjectRoot)) {
    $ProjectRoot = (Get-Location).Path
}
Set-Location -Path $ProjectRoot

$ConfigPath = Join-Path -Path $ProjectRoot -ChildPath "config.py"
$ErrorLogPath = Join-Path -Path $ProjectRoot -ChildPath "error_log.txt"
$StopAfterCurrentSeedFlagPath = Join-Path -Path $ProjectRoot -ChildPath "STOP_AFTER_CURRENT_SEED.flag"

# Crear error_log.txt vacio al inicio.
New-Item -Path $ErrorLogPath -ItemType File -Force | Out-Null
Clear-Content -Path $ErrorLogPath -ErrorAction Stop

if (-not (Test-Path -Path $ConfigPath -PathType Leaf)) {
    throw "No se encontro config.py en la raiz del proyecto: $ConfigPath"
}

$Worlds = @(
    [PSCustomObject]@{
        EnvName    = "SuperMarioBros-1-1-v0"
        LevelId    = "1-1"
        ResultsDir = "results_v15/1-1"
    },
    [PSCustomObject]@{
        EnvName    = "SuperMarioBros-1-2-v0"
        LevelId    = "1-2"
        ResultsDir = "results_v15/1-2"
    }
)

$Seeds = @(42, 123, 456)

function Write-RunFailure {
    param(
        [Parameter(Mandatory = $true)][string]$World,
        [Parameter(Mandatory = $true)][int]$Seed,
        [Parameter(Mandatory = $true)][string]$Stage,
        [Parameter(Mandatory = $true)][int]$ExitCode,
        [Parameter(Mandatory = $true)][string]$Message
    )

    $Timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $LogLine = "$Timestamp | world=$World | seed=$Seed | stage=$Stage | exit_code=$ExitCode | $Message"

    Add-Content -Path $ErrorLogPath -Value $LogLine -ErrorAction Stop
    Write-Host "WARNING: $LogLine" -ForegroundColor Red
}

function Stop-AfterCurrentSeedIfRequested {
    if (Test-Path -Path $StopAfterCurrentSeedFlagPath -PathType Leaf) {
        Write-Host "STOP_AFTER_CURRENT_SEED.flag detectado. Deteniendo cola después de la seed actual."
        exit 0
    }
}

function Update-ConfigForWorld {
    param(
        [Parameter(Mandatory = $true)][string]$EnvName,
        [Parameter(Mandatory = $true)][string]$ResultsDir
    )

    # Edicion dinamica estricta con Get-Content y -replace.
    $Content = Get-Content -Path $ConfigPath -Raw -ErrorAction Stop

    $EnvPattern = '(?m)^ENV_NAME\s*=\s*".*"\s*$'
    $ResultsPattern = '(?m)^RESULTS_DIR\s*=\s*".*"\s*$'

    if ($Content -notmatch $EnvPattern) {
        throw "No se encontro una linea ENV_NAME reemplazable en config.py"
    }
    if ($Content -notmatch $ResultsPattern) {
        throw "No se encontro una linea RESULTS_DIR reemplazable en config.py"
    }

    $Content = $Content -replace $EnvPattern, "ENV_NAME = `"$EnvName`""
    $Content = $Content -replace $ResultsPattern, "RESULTS_DIR = `"$ResultsDir`""

    Set-Content -Path $ConfigPath -Value $Content -NoNewline -Encoding UTF8 -ErrorAction Stop
}

foreach ($World in $Worlds) {
    foreach ($Seed in $Seeds) {
        Write-Host ""
        Write-Host "=== Mundo $($World.EnvName) | Seed $Seed | Preparando config.py ===" -ForegroundColor Cyan

        try {
            Update-ConfigForWorld -EnvName $World.EnvName -ResultsDir $World.ResultsDir
        }
        catch {
            Write-RunFailure `
                -World $World.EnvName `
                -Seed $Seed `
                -Stage "config_patch" `
                -ExitCode -1 `
                -Message $_.Exception.Message
            continue
        }

        Write-Host "=== Mundo $($World.EnvName) | Seed $Seed | Entrenamiento iniciado ===" -ForegroundColor Cyan

        & python train.py --seed $Seed
        $TrainExitCode = $LASTEXITCODE

        # Comprobar inmediatamente el codigo de salida del entrenamiento.
        if ($TrainExitCode -ne 0) {
            Write-RunFailure `
                -World $World.EnvName `
                -Seed $Seed `
                -Stage "train" `
                -ExitCode $TrainExitCode `
                -Message "python train.py --seed $Seed fallo"
            continue
        }

        $ModelDir = Join-Path -Path $ProjectRoot -ChildPath ("models\v15\" + $World.LevelId)

        if (-not (Test-Path -Path $ModelDir -PathType Container)) {
            Write-RunFailure `
                -World $World.EnvName `
                -Seed $Seed `
                -Stage "model_discovery" `
                -ExitCode -1 `
                -Message "No existe el directorio de modelos: $ModelDir"
            continue
        }

        $LatestModel = Get-ChildItem -Path $ModelDir -Filter "*.pth" -File -ErrorAction Stop |
            Sort-Object -Property LastWriteTime -Descending |
            Select-Object -First 1

        if ($null -eq $LatestModel) {
            Write-RunFailure `
                -World $World.EnvName `
                -Seed $Seed `
                -Stage "model_discovery" `
                -ExitCode -1 `
                -Message "No se encontro ningun .pth en: $ModelDir"
            continue
        }

        Write-Host "=== Mundo $($World.EnvName) | Seed $Seed | Evaluando $($LatestModel.FullName) ===" -ForegroundColor Green

        & python evaluation.py --model_path $LatestModel.FullName --episodes 10 --epsilon 0.05
        $EvalExitCode = $LASTEXITCODE

        if ($EvalExitCode -ne 0) {
            Write-RunFailure `
                -World $World.EnvName `
                -Seed $Seed `
                -Stage "evaluation" `
                -ExitCode $EvalExitCode `
                -Message "python evaluation.py fallo con el modelo: $($LatestModel.FullName)"
            Stop-AfterCurrentSeedIfRequested
            continue
        }

        Write-Host "=== Mundo $($World.EnvName) | Seed $Seed | OK ===" -ForegroundColor Green
        Stop-AfterCurrentSeedIfRequested
    }
}

Write-Host ""
Write-Host "Cola finalizada. Revisa error_log.txt para fallos registrados." -ForegroundColor Cyan
