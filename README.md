# Agente que aprende a jugar Super Mario Bros.

![El agente jugando Super Mario Bros.](assets/agente.gif)

Desarrollé este agente como proyecto de título en la Universidad Andrés Bello.
No le digo cómo jugar: aprende probando acciones y recibiendo recompensas.
Comparé una red DQN con un agente de reglas fijas en los niveles 1-1 y 1-2.
Aquí dejo el código, los registros y dos modelos entrenados para probarlos.

## Resultados

| Agente | Nivel | Intentos completados | Éxito |
|---|---|---:|---:|
| DQN, mejor modelo evaluado | 1-1 | 34 de 50 | 68 % |
| DQN, mejor modelo evaluado | 1-2 | 18 de 50 | 36 % |
| Reglas fijas | 1-1 | 0 de 3.000 | 0 % |
| Reglas fijas | 1-2 | 0 de 3.000 | 0 % |

El entrenamiento DQN sumó 255.000 intentos. Los resultados de la tabla corresponden a evaluaciones separadas de los mejores modelos, con un 5 % de acciones aleatorias. Los registros están en [1-1](results/mundo_1_1/dqn/semilla_42/20260525_044839/checkpoint_evaluation.csv) y [1-2](results/mundo_1_2/dqn/semilla_123/20260529_132239/checkpoint_evaluation.csv). Una demostración puede dar otro resultado.

## Verlo jugar

Uso Python 3.11. Desde la raíz del repositorio, crea un entorno e instala las dependencias:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

En Windows PowerShell, usa `py -3.11 -m venv .venv` y `.\.venv\Scripts\Activate.ps1`; `nes-py` requiere Microsoft C++ Build Tools.

Con el entorno activo, ejecuta:

```bash
python play.py
```

Se abre una ventana con el nivel 1-1 y el agente hace tres intentos. Juega en las mismas condiciones de la evaluación, con un 5 % de acciones al azar, así que a veces pasa el nivel y a veces no. Basta con CPU.

Para ver el 1-2:

```bash
DQN_ENV_NAME=SuperMarioBros-1-2-v0 python play.py --model models/final_reported/mundo_1_2/mundo_1_2_seed123_total55k_eps005_36pct_avg2008.pth
```

En Windows, corre antes `$env:DQN_ENV_NAME="SuperMarioBros-1-2-v0"`. Si falla la instalación de Gym, revisa las notas de `requirements.txt`.

## Cómo funciona

La red recibe cuatro imágenes consecutivas del juego, en gris y de 84 × 84 píxeles. Tres capas convolucionales extraen información y dos capas lineales estiman el valor de cada acción. El agente elige entre las acciones de `RIGHT_ONLY`; durante el entrenamiento también toma acciones aleatorias, cada vez con menor frecuencia.

El entorno da recompensas por avanzar y llegar a la meta, con un pequeño costo por paso. El código también permite castigar las muertes y los momentos en que se queda pegado, pero en las corridas que están aquí dejé esos castigos en cero. Primero entrena en un tramo corto del nivel y pasa al nivel completo cuando ya avanza lo suficiente.

El agente guarda experiencias y aprende con muestras aleatorias de esa memoria. Usa una segunda red para calcular los objetivos y la actualiza periódicamente. También vuelve a insertar experiencias exitosas con un límite de proporción. El agente de reglas fijas, en cambio, corre hacia la derecha y salta con una probabilidad fija; no aprende.

## Ver el panel

El panel necesita `mario_analytics.db`. No incluyo esa base: se crea al importar los CSV con `ingest_history.py`. Desde la raíz, con el entorno activo:

```bash
python ingest_history.py
streamlit run dashboard.py
```

La importación reúne 20 corridas. El panel muestra las curvas, compara agentes, niveles y semillas, y también abre la demostración de los dos modelos incluidos.

## Archivos

| Ruta | Contenido |
|---|---|
| `agent.py`, `environment.py`, `config.py` | Red, memoria, entorno y parámetros. |
| `train.py`, `evaluation.py`, `fsm_agent.py` | Entrenamiento, evaluación y agente de reglas. |
| `play.py` | Reproducción de un modelo. |
| `models/final_reported/` | Pesos seleccionados de los niveles 1-1 y 1-2. |
| `results/` | CSV y manifiestos de cada corrida. Nombran modelos intermedios que no incluí por su peso. |
| `database.py`, `ingest_history.py`, `dashboard.py` | Base de datos, importación y panel. |
| `tests/` | Pruebas de datos; se ejecutan con `python -m pytest`. |
| `requirements.txt`, `.streamlit/`, `assets/` | Dependencias, tema del panel y clip. |
