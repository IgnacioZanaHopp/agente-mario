# run_experiments.ps1
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ProjectRoot = $PSScriptRoot
Set-Location $ProjectRoot

$ModelDirV15 = Join-Path $ProjectRoot "models\v15\1-1"
$ModelDirV11 = Join-Path $ProjectRoot "models\v11"

# 1. Limpiar modelos previos
if (Test-Path $ModelDirV15) {
    Get-ChildItem -Path $ModelDirV15 -Filter "*.pth" -File -ErrorAction Stop |
        Remove-Item -Force -ErrorAction Stop
}

if (Test-Path $ModelDirV11) {
    Remove-Item -Path $ModelDirV11 -Recurse -Force -ErrorAction Stop
}

# 2. Definir semillas
$Seeds = @(42, 123, 456)
$Failures = @()

# 3. Entrenar y evaluar por semilla
foreach ($Seed in $Seeds) {
    Write-Host "=== Seed ${Seed}: entrenamiento iniciado ==="

    try {
        # a) Ejecutar entrenamiento
        & python train.py --seed $Seed

        if ($LASTEXITCODE -ne 0) {
            throw "train.py fallo para seed $Seed con codigo de salida $LASTEXITCODE"
        }

        # b) Buscar el .pth mas reciente
        if (-not (Test-Path $ModelDirV15)) {
            throw "No existe el directorio de modelos: $ModelDirV15"
        }

        $LatestModel = Get-ChildItem -Path $ModelDirV15 -Filter "*.pth" -File -ErrorAction Stop |
            Sort-Object LastWriteTime -Descending |
            Select-Object -First 1

        if (-not $LatestModel) {
            throw "No se encontro ningun archivo .pth despues del entrenamiento de seed $Seed"
        }

        Write-Host "Modelo encontrado: $($LatestModel.FullName)"
        Write-Host "=== Seed ${Seed}: evaluacion iniciada ==="

        # c) Evaluar inmediatamente
        & python evaluation.py --model_path $LatestModel.FullName --episodes 10 --epsilon 0.05

        if ($LASTEXITCODE -ne 0) {
            throw "evaluation.py fallo para seed $Seed con codigo de salida $LASTEXITCODE"
        }

        Write-Host "=== Seed ${Seed}: completada correctamente ==="
    }
    catch {
        Write-Error "Seed ${Seed} fallo: $($_.Exception.Message)"
        $Failures += $Seed
        continue
    }
}

if ($Failures.Count -gt 0) {
    Write-Error "Experimentos finalizados con fallos en seeds: $($Failures -join ', ')"
    exit 1
}

Write-Host "Todos los experimentos finalizaron correctamente."
exit 0