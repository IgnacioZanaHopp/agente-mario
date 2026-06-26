# Proyecto DQN Mario

Framework experimental de Inteligencia Artificial para evaluar agentes
autonomos en Super Mario Bros. El proyecto implementa un agente Deep
Q-Network (DQN) con PyTorch y lo compara contra un baseline tradicional basado
en reglas fijas (LBR, linea base de reglas).

La tesis del proyecto es simple: un agente que aprende por experiencia puede
superar la rigidez de un sistema deterministico de reglas cuando enfrenta
escenarios con obstaculos y dinamicas variables.

Estado actual del repositorio: 2026-06-17.

## Resumen ejecutivo

- Se entrenaron y evaluaron agentes en `SuperMarioBros-1-1-v0` y
  `SuperMarioBros-1-2-v0`.
- DQN usa aprendizaje por refuerzo profundo con una CNN y replay buffer.
- LBR no aprende: camina hacia la derecha y salta ocasionalmente con reglas
  fijas.
- La evidencia historica esta en CSV y tambien consolidada en SQLite.
- El dashboard en Streamlit muestra KPIs, curvas de aprendizaje, ranking de
  semillas, comparacion DQN vs LBR y modo demo.
- El layout de `results/` ya esta ordenado por mundo, agente y semilla.

## Advertencia de compatibilidad

Este proyecto usa la API antigua de Gym:

```python
state = env.reset()
state, reward, done, info = env.step(action)
```

No usa Gymnasium ni la API `terminated/truncated`. No migrar a Gymnasium sin
adaptar wrappers, entrenamiento, evaluacion y play.

## Stack tecnico

- Python 3.11
- PyTorch
- gym 0.23.1
- gym-super-mario-bros 7.4.0
- nes-py 8.2.1
- NumPy 1.26.4
- Pandas
- SQLite
- Streamlit
- Altair
- OpenCV
- Pytest

Dependencias exactas/base en `requirements.txt`.

## Estructura del repositorio

```text
dqnMario_clean/
|-- agent.py
|-- config.py
|-- dashboard.py
|-- database.py
|-- environment.py
|-- evaluation.py
|-- fsm_agent.py
|-- ingest_history.py
|-- play.py
|-- train.py
|-- requirements.txt
|-- README.md
|-- mario_analytics.db
|-- models/
|-- results/
|-- tests/
`-- Archivo_Historico/
```

Archivos principales:

- `agent.py`: red neuronal DQN, replay buffer, politica epsilon-greedy,
  entrenamiento, guardado y carga de pesos.
- `environment.py`: creacion del entorno Mario, `JoypadSpace`,
  preprocesamiento de frames a escala de grises 84x84, frame stack y reward
  shaping.
- `train.py`: entrenamiento DQN o ejecucion LBR, logging episodio a episodio,
  CSVs, manifests y checkpoints.
- `fsm_agent.py`: agente LBR standalone. Importante: este script standalone
  apunta a `SuperMarioBros-1-2-v0`; para LBR en 1-1 conviene usar `train.py`
  con variables de entorno.
- `evaluation.py`: evaluacion de checkpoints DQN.
- `database.py`: esquema SQLite y funciones de persistencia.
- `ingest_history.py`: importa CSVs historicos a `mario_analytics.db`.
- `dashboard.py`: dashboard ejecutivo en Streamlit.
- `play.py`: reproduce un checkpoint DQN entrenado.
- `tests/`: pruebas automatizadas del esquema e ingestion.

`Archivo_Historico/` contiene material historico, backups y artefactos que no
forman parte del layout principal. Las carpetas raras/temporales removidas de
`results/` quedaron archivadas ahi.

## Layout actual de resultados

El layout limpio de evidencia es:

```text
results/
|-- mundo_1_1/
|   |-- dqn/
|   |   |-- semilla_42/
|   |   |-- semilla_123/
|   |   `-- semilla_456/
|   `-- fsm/
|       |-- semilla_42/
|       |-- semilla_123/
|       `-- semilla_456/
`-- mundo_1_2/
    |-- dqn/
    |   |-- semilla_42/
    |   |-- semilla_123/
    |   `-- semilla_456/
    `-- fsm/
        |-- semilla_42/
        |-- semilla_123/
        `-- semilla_456/
```

Ejemplos:

- `results/mundo_1_1/dqn/semilla_42/...`
- `results/mundo_1_1/fsm/semilla_42/...`
- `results/mundo_1_2/dqn/semilla_123/...`
- `results/mundo_1_2/fsm/semilla_123/...`

Los nuevos experimentos deberian guardarse explicitamente con `--output` para
mantener este formato. Ejemplo:

```bash
python train.py --agent dqn --episodes 1000 --seed 42 --output results/mundo_1_1/dqn/semilla_42/NUEVO_TIMESTAMP
```

En Windows, para cambiar de nivel antes de entrenar:

```powershell
$env:DQN_ENV_NAME="SuperMarioBros-1-1-v0"
$env:DQN_LEVEL_ID="1-1"
$env:DQN_WORLD_NAME="Mundo 1-1"
python train.py --agent dqn --episodes 1000 --seed 42 --output results/mundo_1_1/dqn/semilla_42/NUEVO_TIMESTAMP
```

## Evidencia disponible en SQLite

La base local `mario_analytics.db` contiene 20 corridas historicas importadas.

| Mundo | Agente | Runs | Episodios | Completitud historica | Max X | X promedio | Reward promedio |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mundo 1-1 | DQN | 5 | 95.000 | 16,54% | 3161 | 1368,04 | 8,1309 |
| Mundo 1-1 | LBR | 3 | 3.000 | 0,00% | 898 | 426,98 | 1,6290 |
| Mundo 1-2 | DQN | 9 | 160.000 | 5,80% | 3161 | 1219,01 | 6,2688 |
| Mundo 1-2 | LBR | 3 | 3.000 | 0,00% | 898 | 426,98 | No registrado |

Interpretacion:

- La completitud historica de DQN incluye toda la fase de entrenamiento, con
  exploracion, fallos iniciales y cambios de politica.
- La evaluacion formal de checkpoints es el KPI principal para reportar el
  rendimiento final.
- LBR se usa como baseline de reglas: no tiene curva de aprendizaje y no
  entrena red neuronal.
- Los CSV historicos antiguos de LBR de 1-2 no registran reward, por eso el
  dashboard muestra esa recompensa como ausencia de senal, no como recompensa
  real calculada.

## Mejores evaluaciones formales DQN

Estos son los mejores resultados formales encontrados en los CSV
`checkpoint_evaluation*.csv`:

| Mundo | Seed | Checkpoint | Episodios evaluacion | Completados | Tasa exito | Avg reward | Avg max X |
|---|---:|---|---:|---:|---:|---:|---:|
| Mundo 1-1 | 42 | `dqn_mario_episode_5000.pth` | 50 | 34 | 68% | 20,3421 | 3161 |
| Mundo 1-2 | 123 | `dqn_mario_episode_5000.pth` | 50 | 18 | 36% | 13,5777 | 3161 |

Tambien existen pesos finales reportados en:

```text
models/final_reported/
|-- mundo_1_1/
`-- mundo_1_2/
```

## Instalacion

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Linux/macOS:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Verificacion rapida:

```bash
python -m pytest -q
```

Estado validado al 2026-06-17:

```text
7 passed
```

## Base de datos

Inicializar o asegurar esquema:

```bash
python database.py
```

Importar CSVs historicos:

```bash
python ingest_history.py --results-dir results
```

El importador:

- detecta CSVs DQN y LBR bajo `results/`;
- crea una corrida por CSV historico;
- inserta metricas episodio a episodio;
- evita duplicados con `runs.source_file`;
- mantiene trazabilidad desde SQLite hacia el CSV original.

Validacion reciente:

```text
CSVs historicos encontrados: 20
Filas importadas: 0
Filas omitidas: 0
```

Eso significa que todos los CSV actuales ya estaban importados y no se
duplicaron datos.

## Dashboard Streamlit

Levantar dashboard:

```bash
streamlit run dashboard.py
```

Abrir:

```text
http://localhost:8501
```

El dashboard esta pensado para una comision evaluadora no necesariamente
especialista en IA. Separa:

- KPI principal: tasa de exito del mejor modelo segun evaluacion formal.
- KPI secundario: completitud promedio historica de entrenamiento.
- Curvas de aprendizaje: reward, completitud, loss y epsilon suavizados.
- Ranking de semillas.
- Comparacion DQN vs LBR mediante barras ejecutivas.
- Modo demo para ejecutar `play.py` con un checkpoint.

La comparacion DQN vs LBR se muestra con barras porque LBR no aprende en el
tiempo. Graficarlo como serie temporal de aprendizaje seria conceptualmente
incorrecto.

Validacion reciente del frontend:

```text
streamlit run dashboard.py: health 200, pagina 200
Streamlit AppTest: 0 excepciones
Render esperado: Panel Ejecutivo, tabs, dataframes y comparacion DQN vs LBR
```

## Entrenar DQN

Entrenamiento por defecto:

```bash
python train.py
```

Prueba corta:

```bash
python train.py --episodes 5
```

Con render visual:

```bash
python train.py --render
```

Ejemplo ordenado para Mundo 1-1, seed 42:

```powershell
$env:DQN_ENV_NAME="SuperMarioBros-1-1-v0"
$env:DQN_LEVEL_ID="1-1"
$env:DQN_WORLD_NAME="Mundo 1-1"
python train.py --agent dqn --episodes 1000 --seed 42 --output results/mundo_1_1/dqn/semilla_42/NUEVO_TIMESTAMP
```

Ejemplo ordenado para Mundo 1-2, seed 123:

```powershell
$env:DQN_ENV_NAME="SuperMarioBros-1-2-v0"
$env:DQN_LEVEL_ID="1-2"
$env:DQN_WORLD_NAME="Mundo 1-2"
python train.py --agent dqn --episodes 1000 --seed 123 --output results/mundo_1_2/dqn/semilla_123/NUEVO_TIMESTAMP
```

## Ejecutar LBR

LBR (linea base de reglas) no aprende ni guarda modelo. Es la linea base de
reglas fijas. Nota: internamente la LBR se identifica como `fsm`, por eso los
comandos usan `--agent fsm` y las carpetas son `results/.../fsm/...`.

Ejemplo para Mundo 1-1:

```powershell
$env:DQN_ENV_NAME="SuperMarioBros-1-1-v0"
$env:DQN_LEVEL_ID="1-1"
$env:DQN_WORLD_NAME="Mundo 1-1"
python train.py --agent fsm --episodes 1000 --seed 42 --output results/mundo_1_1/fsm/semilla_42/NUEVO_TIMESTAMP
```

Ejemplo para Mundo 1-2:

```powershell
$env:DQN_ENV_NAME="SuperMarioBros-1-2-v0"
$env:DQN_LEVEL_ID="1-2"
$env:DQN_WORLD_NAME="Mundo 1-2"
python train.py --agent fsm --episodes 1000 --seed 42 --output results/mundo_1_2/fsm/semilla_42/NUEVO_TIMESTAMP
```

Nota: `fsm_agent.py` standalone existe, pero fija internamente
`SuperMarioBros-1-2-v0`. Para mantener manifests y carpetas consistentes se
recomienda usar `train.py --agent fsm`.

## Ejecutar un checkpoint

Demo por defecto:

```bash
python play.py
```

Con modelo especifico:

```bash
python play.py --model models/final_reported/mundo_1_1/mundo_1_1_seed42_total30k_eps005_68pct.pth --episodes 3
```

El dashboard usa `play.py` para el modo demo.

## Configuracion relevante

Los hiperparametros principales estan en `config.py`:

- `DQN_ENV_NAME`: entorno Gym, por ejemplo `SuperMarioBros-1-1-v0`.
- `DQN_LEVEL_ID`: etiqueta corta, por ejemplo `1-1`.
- `DQN_WORLD_NAME`: nombre mostrado, por ejemplo `Mundo 1-1`.
- `DQN_RESULTS_DIR`: carpeta de resultados por defecto.
- `DQN_MODEL_OUTPUT_DIR`: carpeta de checkpoints por defecto.
- `DQN_EPSILON_MIN`
- `DQN_EPSILON_DECAY_EPISODES`
- `DQN_X_POSITION_REWARD_SCALE`
- `DQN_DEATH_PENALTY`
- `DQN_STAGNATION_*`
- `DQN_CURRICULUM_PHASE1_X_TARGET`
- `DQN_CURRICULUM_SWITCH_AVG_MAX_X`

Parametros importantes hardcodeados o por defecto:

- `FRAME_SIZE = 84`
- `FRAME_STACK = 4`
- `FRAME_SKIP = 4`
- `MAX_STEPS_PER_EPISODE = 5000`
- `BATCH_SIZE = 64`
- `REPLAY_BUFFER_SIZE = 100000`
- `MIN_REPLAY_SIZE = 20000`
- `GAMMA = 0.995`
- `LEVEL_COMPLETE_REWARD = 100.0`
- `REQUIRE_CUDA_BY_DEFAULT = True`

Si no hay CUDA disponible y solo se quiere correr LBR o pruebas pequenas, puede
ser necesario ajustar `REQUIRE_CUDA_BY_DEFAULT` o el flujo de ejecucion.

## Tests y validaciones recomendadas

Despues de mover archivos, agregar corridas o tocar el dashboard:

```bash
python -m pytest -q
python ingest_history.py --results-dir results
streamlit run dashboard.py
```

Validacion mas fuerte del dashboard sin navegador:

```python
from streamlit.testing.v1 import AppTest

at = AppTest.from_file("dashboard.py")
at.run(timeout=30)
assert len(at.exception) == 0
```

## Notas de Git

Despues del reordenamiento de `results/`, Git puede mostrar muchas rutas viejas
como `D` y las rutas nuevas como `??`. Eso es esperable. Para registrar los
movimientos correctamente:

```bash
git add -A
git status
```

No usar `git reset --hard` si hay cambios locales que se quieren conservar.


## Enfoque de presentacion

La narrativa recomendada para defensa o entrega es:

1. Se construyo un framework de aprendizaje por refuerzo profundo para Mario.
2. DQN aprende una politica a partir de experiencia, mientras LBR aplica reglas
   fijas.
3. La evidencia se registra en CSV, se consolida en SQLite y se presenta en
   Streamlit.
4. Los resultados finales se reportan desde evaluacion formal de checkpoints,
   no desde promedios brutos de entrenamiento.
5. En ambos mundos, DQN logra progreso y completitud que LBR no alcanza.
