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
|-- environment.py
|-- agent.py
|-- fsm_agent.py
|-- train.py
|-- evaluation.py
|-- config.py
|-- play.py
|-- requirements.txt
|-- README.md
|-- models/
|-- results/
|-- tests/
`-- Archivo_Historico/
```

`Archivo_Historico/` contiene material historico o auxiliar que no forma parte de la estructura principal descrita en el documento del proyecto.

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

Tambien se puede fijar una semilla, elegir el agente y cambiar la carpeta de salida:

```bash
python train.py --agent dqn --episodes 50 --seed 42 --output results
python train.py --agent fsm --episodes 50 --seed 42 --output results
```

En el repo limpio, la evidencia final queda organizada asi:

- `results/mundo_1_1/`: resultados finales del Mundo 1-1.
- `results/mundo_1_2/`: resultados finales del Mundo 1-2.
- `results/baseline/`: metricas del agente FSM.
- `models/mundo_1_1/`: checkpoints DQN del Mundo 1-1.
- `models/mundo_1_2/`: checkpoints DQN del Mundo 1-2.
- `models/final_reported/`: pesos finales citados en el documento.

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
python play.py --model models/mundo_1_2/1-2/seed123/20260529_132239/dqn_mario_latest.pth --episodes 3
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

Para el entrenamiento actual en `SuperMarioBros-1-2-v0`, el paso a fase 2 usa por defecto `DQN_CURRICULUM_SWITCH_AVG_MAX_X=400.0`, de forma que el curriculum no quede bloqueado por exigir una media cercana al limite artificial de la fase 1.

Los checkpoints por cada episodio completado estan desactivados por defecto para no llenar el disco. Si se necesitan, se pueden reactivar con:

```bash
set DQN_SAVE_COMPLETED_CHECKPOINTS=1
```

El codigo prioriza claridad y separacion de responsabilidades por sobre optimizaciones avanzadas.
