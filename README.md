# Proyecto DQN Mario

Prototipo funcional de un agente Deep Q-Network (DQN) para jugar Super Mario Bros con `gym-super-mario-bros`.

El proyecto usa la API antigua de Gym:

```python
state = env.reset()
state, reward, done, info = env.step(action)
```

No usa Gymnasium ni la API `terminated/truncated`.

## Estructura

```text
proyecto-dqn-mario/
├── environment.py
├── agent.py
├── fsm_agent.py
├── train.py
├── evaluation.py
├── config.py
├── play.py
├── requirements.txt
├── README.md
├── results/
└── models/
```

## Instalacion

Se recomienda usar un entorno virtual con Python 3.11.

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
- `gym-super-mario-bros==7.4.0`
- `nes-py==8.2.1`

## Entrenar el agente DQN

```bash
python train.py
```

Para probar con pocos episodios:

```bash
python train.py --episodes 5
```

Para entrenar mostrando la ventana del juego:

```bash
python train.py --render
```

Tambien se puede fijar una semilla, elegir el agente y cambiar la carpeta
de salida:

```bash
python train.py --agent dqn --episodes 50 --seed 42 --output results
python train.py --agent fsm --episodes 50 --seed 42 --output results
```

Durante el entrenamiento se generan:

- `results_v15/<nivel>/dqn_seed42_episodes50.csv`: metricas por episodio para una ejecucion DQN.
- `results/fsm_seed42_episodes50.csv`: metricas por episodio para una ejecucion FSM.
- `models/v15/<nivel>/dqn_mario_latest.pth`: ultimo checkpoint del modelo.
- `models/v15/<nivel>/dqn_mario_best_max_x.pth`: mejor checkpoint por progreso horizontal.
- `models/v15/<nivel>/best_eval_model_seed_<seed>.pth`: mejor modelo segun evaluacion periodica.

El agente FSM no guarda modelo porque no usa red neuronal.

## Visualizar resultados

Despues de entrenar, generar el grafico con:

```bash
python evaluation.py
```

El grafico se guarda en:

```text
results/training_rewards.png
```

## Ejecutar el agente entrenado

```bash
python play.py
```

Tambien se puede indicar otro archivo de modelo:

```bash
python play.py --model models/v15/1-2/dqn_mario_latest.pth --episodes 3
```

## Ejecutar agente FSM

El agente FSM no aprende. Sirve como linea base simple: camina a la derecha y salta ocasionalmente.

```bash
python fsm_agent.py
```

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

Para el entrenamiento actual en `SuperMarioBros-1-2-v0`, el paso a fase 2 usa por defecto
`DQN_CURRICULUM_SWITCH_AVG_MAX_X=400.0`, de forma que el curriculum no quede bloqueado
por exigir una media cercana al limite artificial de la fase 1.

Los checkpoints por cada episodio completado estan desactivados por defecto para no llenar
el disco. Si se necesitan, se pueden reactivar con:

```bash
set DQN_SAVE_COMPLETED_CHECKPOINTS=1
```

El codigo prioriza claridad y separacion de responsabilidades por sobre optimizaciones avanzadas.
