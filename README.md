# Proyecto DQN Mario

Framework experimental de Inteligencia Artificial para evaluar agentes autonomos
en Super Mario Bros. El proyecto implementa un agente Deep Q-Network (DQN) con
PyTorch y lo compara contra un baseline tradicional basado en reglas (FSM).

El objetivo no es solamente "jugar Mario", sino demostrar con evidencia
empirica que un agente de aprendizaje por refuerzo profundo puede superar la
rigidez de una estrategia deterministica cuando enfrenta layouts dinamicos.

El proyecto usa la API antigua de Gym:

```python
state = env.reset()
state, reward, done, info = env.step(action)
```

No usa Gymnasium ni la API `terminated/truncated`.

## Estructura

```text
proyecto-dqn-mario/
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
|-- models/
|-- results/
|-- tests/
`-- Archivo_Historico/
```

Archivos principales:

- `agent.py`: red neuronal DQN, replay buffer, seleccion de acciones y guardado/carga de checkpoints.
- `environment.py`: wrapper de Super Mario Bros, preprocesamiento de frames y reward shaping.
- `train.py`: entrenamiento de DQN o ejecucion FSM, generacion de CSVs y checkpoints.
- `fsm_agent.py`: baseline tradicional basado en reglas fijas.
- `database.py`: capa relacional SQLite para persistir corridas y metricas.
- `ingest_history.py`: migracion retroactiva de CSVs historicos a SQLite.
- `dashboard.py`: dashboard ejecutivo en Streamlit para KPIs, comparacion y demo.
- `play.py`: ejecucion visual de un checkpoint DQN entrenado.

`Archivo_Historico/` contiene material historico o auxiliar que no forma parte
de la estructura principal descrita en el documento del proyecto.

## Instalacion

Se recomienda usar un entorno virtual con Python 3.11.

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
pip install --upgrade pip
pip install -r requirements.txt
```

Versiones base de compatibilidad:

- `Python 3.11`
- `gym==0.23.1`
- `numpy==1.26.4`
- `pandas>=2.0.0`
- `streamlit>=1.35.0`
- `gym-super-mario-bros==7.4.0`
- `nes-py==8.2.1`

## Entrenar agentes

Entrenar DQN con configuracion por defecto:

```bash
python train.py
```

Prueba corta:

```bash
python train.py --episodes 5
```

Entrenar mostrando la ventana del juego:

```bash
python train.py --render
```

Fijar semilla, elegir agente y carpeta de salida:

```bash
python train.py --agent dqn --episodes 50 --seed 42 --output results
python train.py --agent fsm --episodes 50 --seed 42 --output results
```

El agente FSM no aprende ni guarda modelo porque no usa red neuronal. Sirve como
baseline de software tradicional: reglas fijas, sin ajuste por experiencia.

## Evidencia historica

En el repo limpio, la evidencia final queda organizada asi:

- `results/mundo_1_1/`: resultados finales del Mundo 1-1.
- `results/mundo_1_2/`: resultados finales del Mundo 1-2.
- `results/baseline/`: metricas del agente FSM.
- `models/mundo_1_1/`: checkpoints DQN del Mundo 1-1.
- `models/mundo_1_2/`: checkpoints DQN del Mundo 1-2.
- `models/final_reported/`: pesos finales citados en el documento.

Hay dos tipos de evidencia y no deben mezclarse:

- **Entrenamiento historico**: CSVs episodio-a-episodio generados durante el
  aprendizaje. Incluyen exploracion, fallos iniciales, epsilon alto y pruebas
  intermedias. Sirven para ver tendencia.
- **Evaluacion formal de inferencia**: `checkpoint_evaluation.csv`, donde se
  mide un checkpoint entrenado en episodios controlados. Este es el resultado
  final que se debe usar como KPI principal de desempeno.

Ejemplo: para `DQN / Mundo 1-1 / seed 42`, el entrenamiento historico completo
puede mostrar una completitud promedio menor porque incluye toda la fase de
aprendizaje. La evaluacion formal del mejor checkpoint alcanza `68%` de exito
en 50 episodios controlados.

## Base de datos SQLite

Inicializar la base local:

```bash
python database.py
```

Esto crea `mario_analytics.db` con tablas relacionales:

- `agents`
- `environments`
- `runs`
- `episode_metrics`

La base se ignora en Git porque es un artefacto generado localmente.

Migrar todos los CSVs historicos a SQLite:

```bash
python ingest_history.py
```

El importador:

- detecta CSVs DQN y FSM en `results/`;
- crea una corrida por archivo historico;
- inserta metricas por episodio en lotes;
- evita duplicados usando `source_file`;
- mantiene trazabilidad desde SQLite hacia el CSV original.

## Dashboard ejecutivo

Levantar el dashboard:

```bash
streamlit run dashboard.py
```

Abrir:

```text
http://localhost:8501
```

El dashboard esta pensado para una comision evaluadora no necesariamente
especialista en IA. Por eso separa claramente:

- **KPI principal**: Tasa de Exito del Mejor Modelo (Evaluacion Formal).
- **KPI secundario**: Completitud Promedio Historica (Fase de Entrenamiento).
- **Curvas de aprendizaje**: reward, loss y completitud suavizados con media movil.
- **Ranking de semillas**: mejores experimentos por seed.
- **Comparacion DQN vs FSM**: barras ejecutivas, no series temporales.
- **Modo Demo**: boton para ejecutar `play.py` con el mejor checkpoint disponible.

La comparacion DQN vs FSM se presenta con barras porque FSM no aprende en el
tiempo. Graficarlo como curva temporal seria conceptualmente incorrecto: FSM es
un algoritmo de reglas fijas, mientras que DQN optimiza una politica mediante
experiencia.

## Ejecutar un checkpoint entrenado

```bash
python play.py
```

Tambien se puede indicar otro archivo de modelo:

```bash
python play.py --model models/mundo_1_2/1-2/seed123/20260529_132239/dqn_mario_latest.pth --episodes 3
```

El dashboard usa este mismo mecanismo en el boton de inferencia en vivo.

## Ejecutar agente FSM

```bash
python fsm_agent.py
```

El agente FSM no aprende. Sirve como linea base simple: camina a la derecha y
salta ocasionalmente. Su utilidad principal es evidenciar la diferencia entre
software tradicional basado en reglas y una politica aprendida por DQN.

## Configuracion

Los hiperparametros principales estan centralizados en `config.py`:

- learning rate
- gamma
- epsilon inicial, minimo y decaimiento
- batch size
- episodios
- dispositivo `cpu` o `cuda`
- entorno/nivel mediante `DQN_ENV_NAME`
- carpeta de resultados mediante `DQN_RESULTS_DIR`
- curriculum mediante `DQN_CURRICULUM_PHASE1_X_TARGET` y `DQN_CURRICULUM_SWITCH_AVG_MAX_X`

Para el entrenamiento actual en `SuperMarioBros-1-2-v0`, el paso a fase 2 usa
por defecto `DQN_CURRICULUM_SWITCH_AVG_MAX_X=400.0`, de forma que el curriculum
no quede bloqueado por exigir una media cercana al limite artificial de la fase 1.

Los checkpoints por cada episodio completado estan desactivados por defecto para
no llenar el disco. Si se necesitan, se pueden reactivar con:

```bash
set DQN_SAVE_COMPLETED_CHECKPOINTS=1
```

## Enfoque de presentacion

La lectura recomendada del proyecto es:

1. **Que se hizo:** framework de aprendizaje por refuerzo profundo con DQN.
2. **Para que:** comparar empiricamente IA adaptativa contra reglas fijas.
3. **Como:** frames procesados por CNN, telemetria persistida en SQLite y KPIs
   visualizados en Streamlit.
4. **Resultado:** el mejor modelo se reporta desde evaluacion formal de
   inferencia, no desde el promedio bruto de entrenamiento.

El codigo prioriza claridad, trazabilidad y separacion de responsabilidades por
sobre optimizaciones avanzadas.
