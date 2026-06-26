"""
Executive Streamlit dashboard for Mario AI analytics.

Run with:
    streamlit run dashboard.py
"""

from __future__ import annotations

import sqlite3
import os
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator, Optional

import pandas as pd
import streamlit as st
import altair as alt


DB_PATH = Path("mario_analytics.db")
RESULTS_DIR = Path("results")
PLAY_SCRIPT = Path("play.py")
TRAIN_SCRIPT = Path("train.py")
INGEST_SCRIPT = Path("ingest_history.py")
ROLLING_WINDOW = 100
MAX_CHART_POINTS = 1400
ALL_SEEDS_LABEL = "Todas (Promedio Consolidado)"
FAVICON_PATH = Path(__file__).resolve().parent / "assets" / "favicon.png"
DEMO_PRESENTATION_CHECKPOINTS = {
    "SuperMarioBros-1-1-v0": Path(
        "models/mundo_1_1/1-1/seed123/20260526_012822/dqn_mario_latest.pth"
    ),
    "SuperMarioBros-1-2-v0": Path(
        "models/mundo_1_2/1-2/seed123/20260529_132239/dqn_mario_best_reward.pth"
    ),
}

# Etiquetas visibles de agentes. El identificador interno en SQLite sigue siendo
# "FSM" (no se toca la base ni las consultas); aqui solo se cambia el texto que
# se muestra en el frontend a "LBR" (linea base de reglas).
AGENT_DISPLAY_NAME = {"DQN": "DQN", "FSM": "LBR"}
AGENT_DISPLAY_DESC = {"DQN": "Deep Q-Network", "FSM": "Linea base de reglas"}


def agent_display(agent_id: object) -> str:
    return AGENT_DISPLAY_NAME.get(str(agent_id), str(agent_id))


st.set_page_config(
    page_title="Mario AI Analytics",
    page_icon=str(FAVICON_PATH),
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
    <style>
    :root {
        --bg: #080b10;
        --surface: #10151f;
        --surface-2: #151c29;
        --surface-3: #1d2736;
        --line: #2b3648;
        --text: #f8fafc;
        --muted: #9aa7b8;
        --soft: #cbd5e1;
        --red: #f43f5e;
        --blue: #38bdf8;
        --green: #34d399;
        --amber: #f59e0b;
    }
    html, body, [data-testid="stAppViewContainer"] {
        background: var(--bg);
        color: var(--text);
    }
    [data-testid="stHeader"] {
        background: rgba(8, 11, 16, 0.82);
        backdrop-filter: blur(10px);
    }
    .block-container {
        padding-top: 1.1rem;
        padding-bottom: 2rem;
        max-width: 1480px;
    }
    [data-testid="stSidebar"] {
        background: #111620;
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] p {
        color: var(--text);
    }
    div[data-baseweb="select"] > div {
        background: #0b1018;
        border: 1px solid #344154;
        border-radius: 8px;
        color: var(--text);
        min-height: 44px;
    }
    [data-testid="stTabs"] button {
        color: var(--soft);
        font-weight: 650;
    }
    [data-testid="stTabs"] button[aria-selected="true"] {
        color: var(--text);
    }
    [data-testid="stTabs"] [data-baseweb="tab-highlight"] {
        background-color: var(--red);
    }
    [data-testid="stMetric"] {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: 1rem 1rem 0.85rem 1rem;
    }
    [data-testid="stMetricValue"] {
        color: var(--text);
        font-size: 1.75rem;
        font-weight: 700;
    }
    [data-testid="stMetricLabel"] {
        color: var(--muted);
        font-weight: 650;
    }
    [data-testid="stDataFrame"],
    [data-testid="stTable"] {
        border: 1px solid var(--line);
        border-radius: 8px;
        overflow: hidden;
    }
    .hero-panel {
        border: 1px solid var(--line);
        border-radius: 8px;
        background:
            linear-gradient(110deg, rgba(244,63,94,0.16), rgba(56,189,248,0.08) 48%, rgba(52,211,153,0.08)),
            var(--surface);
        padding: 1.35rem 1.45rem;
        margin-bottom: 1rem;
    }
    .eyebrow {
        color: var(--blue);
        font-size: 0.78rem;
        font-weight: 800;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 0.35rem;
    }
    .hero-title {
        color: var(--text);
        font-size: 2rem;
        line-height: 1.1;
        font-weight: 800;
        margin: 0 0 0.45rem 0;
    }
    .hero-copy {
        color: var(--soft);
        font-size: 1rem;
        line-height: 1.45;
        margin: 0;
        max-width: 920px;
    }
    .context-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.55rem;
        margin-top: 1rem;
    }
    .pill {
        display: inline-flex;
        align-items: center;
        border: 1px solid var(--line);
        background: rgba(8, 11, 16, 0.72);
        border-radius: 999px;
        color: var(--soft);
        font-size: 0.84rem;
        font-weight: 700;
        padding: 0.38rem 0.68rem;
    }
    .evidence-strip {
        border-left: 4px solid var(--blue);
        border-radius: 8px;
        background: rgba(56,189,248,0.11);
        border-top: 1px solid rgba(56,189,248,0.22);
        border-right: 1px solid rgba(56,189,248,0.22);
        border-bottom: 1px solid rgba(56,189,248,0.22);
        color: var(--soft);
        padding: 0.95rem 1rem;
        margin: 0.5rem 0 1rem 0;
        line-height: 1.45;
    }
    .metric-card {
        min-height: 146px;
        border: 1px solid var(--line);
        border-radius: 8px;
        background: var(--surface);
        padding: 1rem 1.05rem;
        position: relative;
        overflow: hidden;
    }
    .metric-card::before {
        content: "";
        position: absolute;
        left: 0;
        right: 0;
        top: 0;
        height: 3px;
        background: var(--accent);
    }
    .metric-label {
        color: var(--muted);
        font-size: 0.82rem;
        font-weight: 750;
        line-height: 1.25;
        min-height: 2.1rem;
        margin-bottom: 0.7rem;
    }
    .metric-value {
        color: var(--text);
        font-size: 2rem;
        line-height: 1.05;
        font-weight: 850;
        margin-bottom: 0.65rem;
        overflow-wrap: anywhere;
    }
    .metric-caption {
        color: var(--muted);
        font-size: 0.78rem;
        line-height: 1.35;
    }
    .accent-red { --accent: var(--red); }
    .accent-blue { --accent: var(--blue); }
    .accent-green { --accent: var(--green); }
    .accent-amber { --accent: var(--amber); }
    .mini-card {
        border: 1px solid var(--line);
        border-radius: 8px;
        background: var(--surface-2);
        padding: 0.9rem 1rem;
        min-height: 102px;
    }
    .mini-label {
        color: var(--muted);
        font-size: 0.78rem;
        font-weight: 700;
        margin-bottom: 0.35rem;
    }
    .mini-value {
        color: var(--text);
        font-size: 1.35rem;
        font-weight: 800;
    }
    .section-copy {
        color: var(--muted);
        font-size: 0.95rem;
        line-height: 1.45;
    }
    .section-panel {
        border: 1px solid var(--line);
        border-radius: 8px;
        background: var(--surface);
        padding: 1.1rem 1.15rem;
        margin-bottom: 1rem;
    }
    .audit-note {
        color: var(--muted);
        font-size: 0.88rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# === Capa de estilo (restyle): tipografia, profundidad y micro-interacciones ===
# Se aplica DESPUES del bloque base para sobrescribir sin tocar la logica del panel.
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Sora:wght@600;700;800&display=swap');

    :root {
        --bg: #070a0f;
        --surface: #0f1520;
        --surface-2: #131b28;
        --radius: 16px;
        --shadow: 0 10px 30px rgba(0,0,0,0.40);
        --shadow-soft: 0 2px 12px rgba(0,0,0,0.28);
    }

    html, body, [data-testid="stAppViewContainer"], .stMarkdown,
    p, label, input, select, textarea {
        font-family: 'Inter', system-ui, -apple-system, Segoe UI, sans-serif !important;
    }
    .material-icons,
    .material-symbols-rounded,
    .material-symbols-outlined,
    .material-symbols-sharp {
        font-family: 'Material Symbols Rounded', 'Material Symbols Outlined', 'Material Icons' !important;
        font-weight: normal !important;
        font-style: normal !important;
        line-height: 1 !important;
        letter-spacing: normal !important;
        text-transform: none !important;
        white-space: nowrap !important;
        word-wrap: normal !important;
        direction: ltr !important;
        -webkit-font-feature-settings: 'liga' !important;
        -webkit-font-smoothing: antialiased !important;
        font-feature-settings: 'liga' !important;
    }
    h1, h2, h3, h4, .hero-title, .metric-value, .mini-value {
        font-family: 'Sora', 'Inter', sans-serif !important;
        letter-spacing: -0.012em;
    }

    /* Fondo con halo sutil */
    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(1200px 600px at 80% -10%, rgba(56,189,248,0.10), transparent 60%),
            radial-gradient(900px 520px at -5% 0%, rgba(244,63,94,0.08), transparent 55%),
            var(--bg) !important;
    }
    .block-container { max-width: 1520px; padding-top: 1.4rem; }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d121c, #0a0e16) !important;
        border-right: 1px solid rgba(255,255,255,0.06);
    }

    /* Hero */
    .hero-panel {
        border: 1px solid rgba(255,255,255,0.07) !important;
        border-radius: 20px !important;
        background:
            radial-gradient(720px 250px at 90% -45%, rgba(56,189,248,0.22), transparent 60%),
            linear-gradient(120deg, rgba(244,63,94,0.13), rgba(56,189,248,0.05) 52%, rgba(52,211,153,0.07)),
            var(--surface) !important;
        padding: 1.8rem 1.9rem !important;
        box-shadow: var(--shadow);
        position: relative; overflow: hidden;
    }
    .hero-title { font-size: 2.55rem !important; font-weight: 800 !important; }
    .eyebrow { letter-spacing: 0.16em !important; }
    .hero-copy { color: #d3dbe6 !important; }

    /* Pills */
    .pill {
        border: 1px solid rgba(255,255,255,0.08) !important;
        background: rgba(255,255,255,0.04) !important;
        backdrop-filter: blur(6px);
        border-radius: 999px !important;
        transition: all .15s ease;
    }
    .pill:hover { border-color: var(--blue) !important; color: var(--text) !important; }

    /* Tarjetas KPI / mini / paneles */
    .metric-card, .mini-card, .section-panel {
        border-radius: var(--radius) !important;
        border: 1px solid rgba(255,255,255,0.06) !important;
        background:
            linear-gradient(180deg, rgba(255,255,255,0.028), rgba(255,255,255,0)),
            var(--surface) !important;
        box-shadow: var(--shadow-soft);
        transition: transform .16s ease, box-shadow .16s ease, border-color .16s ease;
    }
    .metric-card { padding: 1.2rem 1.25rem !important; }
    .metric-card:hover, .mini-card:hover {
        transform: translateY(-2px);
        box-shadow: var(--shadow);
        border-color: rgba(255,255,255,0.13) !important;
    }
    .metric-card::before {
        height: 4px !important;
        background: linear-gradient(90deg, var(--accent), transparent 88%) !important;
    }
    .metric-value { font-size: 2.25rem !important; font-weight: 800 !important; font-variant-numeric: tabular-nums; }
    .metric-label { text-transform: uppercase; letter-spacing: 0.02em; font-size: 0.74rem !important; }
    .mini-value { font-variant-numeric: tabular-nums; }

    /* Tabs */
    [data-testid="stTabs"] [data-baseweb="tab-list"] { gap: 0.4rem; border-bottom: 1px solid rgba(255,255,255,0.07); }
    [data-testid="stTabs"] button { padding: 0.55rem 0.25rem; font-weight: 650; letter-spacing: 0.01em; }
    [data-testid="stTabs"] [data-baseweb="tab-highlight"] {
        height: 3px; border-radius: 3px;
        background: linear-gradient(90deg, var(--red), var(--blue)) !important;
    }

    /* Selects */
    div[data-baseweb="select"] > div {
        border-radius: 12px !important;
        background: #0a1019 !important;
        border: 1px solid #2a3850 !important;
        transition: border-color .15s ease, box-shadow .15s ease;
    }
    div[data-baseweb="select"] > div:hover { border-color: var(--blue) !important; }
    div[data-baseweb="select"] > div:focus-within {
        border-color: var(--blue) !important;
        box-shadow: 0 0 0 3px rgba(56,189,248,0.18) !important;
    }

    .evidence-strip { border-radius: 14px !important; }
    [data-testid="stDataFrame"], [data-testid="stTable"] {
        border-radius: 14px !important; box-shadow: var(--shadow-soft);
    }

    /* Scrollbar */
    ::-webkit-scrollbar { width: 10px; height: 10px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: #2a3850; border-radius: 999px; border: 2px solid var(--bg); }
    ::-webkit-scrollbar-thumb:hover { background: #38507a; }

    h2 { font-size: 1.55rem !important; margin-top: 0.4rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@contextmanager
def db_connection() -> Iterator[sqlite3.Connection]:
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
    finally:
        connection.close()


@st.cache_data(ttl=30)
def read_sql(query: str, params: tuple = ()) -> pd.DataFrame:
    with db_connection() as connection:
        return pd.read_sql_query(query, connection, params=params)


@st.cache_data(ttl=30)
def load_dimension_catalog() -> tuple[pd.DataFrame, pd.DataFrame]:
    agents = read_sql(
        """
        SELECT DISTINCT r.id_agent, a.name, a.description
        FROM runs r
        JOIN agents a ON a.id_agent = r.id_agent
        ORDER BY r.id_agent
        """
    )
    environments = read_sql(
        """
        SELECT DISTINCT r.id_env, e.world_name
        FROM runs r
        JOIN environments e ON e.id_env = r.id_env
        ORDER BY e.world_name
        """
    )
    return agents, environments


@st.cache_data(ttl=30)
def load_seed_options(id_agent: str, id_env: str) -> list[int]:
    seeds = read_sql(
        """
        SELECT DISTINCT seed
        FROM runs
        WHERE id_agent = ? AND id_env = ? AND seed IS NOT NULL
        ORDER BY seed
        """,
        (id_agent, id_env),
    )
    return [int(seed) for seed in seeds["seed"].tolist()]


@st.cache_data(ttl=30)
def load_run_catalog() -> pd.DataFrame:
    return read_sql(
        """
        SELECT
            r.id_run,
            r.id_agent,
            r.id_env,
            e.world_name,
            r.seed,
            r.episodes AS declared_episodes,
            r.training_version,
            r.run_name,
            r.source_file,
            COUNT(m.id_metric) AS metric_rows,
            ROUND(100.0 * AVG(m.completed), 2) AS completion_rate_pct,
            ROUND(AVG(m.reward), 4) AS avg_reward,
            MAX(m.max_x_pos) AS max_x_pos,
            ROUND(AVG(m.steps), 2) AS avg_steps
        FROM runs r
        JOIN environments e ON e.id_env = r.id_env
        LEFT JOIN episode_metrics m ON m.id_run = r.id_run
        GROUP BY r.id_run
        ORDER BY r.id_agent, e.world_name, r.seed, r.id_run
        """
    )


@st.cache_data(ttl=30)
def load_formal_evaluations() -> pd.DataFrame:
    frames = []
    for csv_path in RESULTS_DIR.rglob("checkpoint_evaluation*.csv"):
        try:
            frame = pd.read_csv(csv_path)
        except (OSError, pd.errors.ParserError):
            continue

        frame["source_file"] = str(csv_path)
        frames.append(frame)

    if not frames:
        return pd.DataFrame()

    evaluations = pd.concat(frames, ignore_index=True)
    numeric_columns = [
        "seed",
        "eval_episodes",
        "epsilon",
        "completion_rate",
        "completed_count",
        "avg_reward",
        "avg_steps",
        "avg_x_pos",
        "max_x_pos",
        "death_rate",
    ]
    for column in numeric_columns:
        if column in evaluations.columns:
            evaluations[column] = pd.to_numeric(evaluations[column], errors="coerce")

    evaluations["completion_rate_pct"] = evaluations["completion_rate"] * 100.0
    return evaluations


def filter_evaluations(
    evaluations: pd.DataFrame,
    id_agent: str,
    id_env: str,
    seed: Optional[int],
) -> pd.DataFrame:
    if evaluations.empty or id_agent != "DQN":
        return pd.DataFrame()

    filtered = evaluations[evaluations["env_name"] == id_env].copy()
    if seed is not None:
        filtered = filtered[filtered["seed"] == seed]
    return filtered


def best_formal_evaluation(evaluations: pd.DataFrame) -> Optional[pd.Series]:
    if evaluations.empty:
        return None

    ordered = evaluations.sort_values(
        ["completion_rate", "avg_reward", "avg_x_pos"],
        ascending=[False, False, False],
    )
    return ordered.iloc[0]


def resolve_checkpoint_path(checkpoint_path: object) -> Optional[Path]:
    if checkpoint_path is None or pd.isna(checkpoint_path):
        return None

    path = Path(str(checkpoint_path))
    if path.exists():
        return path

    relative_path = Path.cwd() / path
    if relative_path.exists():
        return relative_path

    # Some historical CSVs use absolute paths from this same workspace.
    try:
        parts = path.parts
        if "models" in parts:
            model_index = parts.index("models")
            workspace_path = Path.cwd().joinpath(*parts[model_index:])
            if workspace_path.exists():
                return workspace_path
    except ValueError:
        pass

    return path


def launch_inference(
    checkpoint_path: Path,
    id_env: str,
    episodes: int = 3,
    random_start: int = 0,
    epsilon: float = 0.0,
) -> int:
    env = os.environ.copy()
    env["DQN_ENV_NAME"] = id_env
    env["DQN_LEVEL_ID"] = id_env.replace("SuperMarioBros-", "").replace("-v0", "")

    command = [
        sys.executable,
        str(PLAY_SCRIPT),
        "--model",
        str(checkpoint_path),
        "--episodes",
        str(int(episodes)),
        "--random-start",
        str(int(random_start)),
        "--epsilon",
        str(float(epsilon)),
    ]
    creationflags = 0
    if os.name == "nt":
        creationflags = subprocess.CREATE_NEW_CONSOLE

    process = subprocess.Popen(
        command,
        cwd=Path.cwd(),
        env=env,
        creationflags=creationflags,
    )
    return int(process.pid)


def level_id_from_env(id_env: str) -> str:
    return id_env.replace("SuperMarioBros-", "").replace("-v0", "")


def safe_level_dir(level_id: str) -> str:
    return level_id.replace("-", "_")


def append_flag(command: list[str], enabled: bool, flag: str) -> None:
    if enabled:
        command.append(flag)


def launch_training_run(
    *,
    id_env: str,
    world_name: str,
    agent_name: str,
    episodes: int,
    seed: int,
    render: bool,
    require_cuda: bool,
    learning_rate: float,
    epsilon_min: float,
    epsilon_decay_episodes: int,
    x_reward_scale: float,
    train_death_penalty: float,
    model_checkpoint_every: int,
    evaluation_random_start_max: int,
    gamma: float = 0.995,
    batch_size: int = 64,
) -> dict[str, object]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    level_id = level_id_from_env(id_env)
    level_dir = safe_level_dir(level_id)
    agent_dir = agent_name.lower()
    seed_dir = f"semilla_{seed}"
    run_name = f"dashboard_{agent_dir}_seed{seed}_{timestamp}"
    output_dir = RESULTS_DIR / f"mundo_{level_dir}" / agent_dir / seed_dir / run_name
    model_output_dir = Path("models") / "dashboard_local" / level_id / f"seed{seed}" / timestamp
    log_dir = Path("logs") / "dashboard_training"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{run_name}.log"

    env = os.environ.copy()
    env.update(
        {
            "DQN_ENV_NAME": id_env,
            "DQN_LEVEL_ID": level_id,
            "DQN_WORLD_NAME": world_name,
            "DQN_RUN_NAME": run_name,
            "DQN_TRAINING_VERSION": "dashboard_local",
            "DQN_RUN_TIMESTAMP": timestamp,
            "DQN_RESULTS_DIR": str(output_dir),
            "DQN_MODEL_OUTPUT_DIR": str(model_output_dir),
            "DQN_EPISODES": str(episodes),
            "DQN_SEED": str(seed),
            "DQN_LEARNING_RATE": str(learning_rate),
            "DQN_GAMMA": str(gamma),
            "DQN_BATCH_SIZE": str(int(batch_size)),
            "DQN_EPSILON_MIN": str(epsilon_min),
            "DQN_EPSILON_DECAY_EPISODES": str(epsilon_decay_episodes),
            "DQN_X_POSITION_REWARD_SCALE": str(x_reward_scale),
            "DQN_TRAIN_DEATH_PENALTY": str(train_death_penalty),
            "DQN_MODEL_CHECKPOINT_EVERY": str(model_checkpoint_every),
            "DQN_EVALUATION_RANDOM_START_MAX": str(evaluation_random_start_max),
        }
    )

    command = [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--agent",
        agent_name.lower(),
        "--episodes",
        str(episodes),
        "--seed",
        str(seed),
        "--output",
        str(output_dir),
    ]
    append_flag(command, render, "--render")
    if require_cuda:
        command.append("--require_cuda")
    else:
        command.append("--no-require-cuda")

    creationflags = 0
    if os.name == "nt":
        creationflags = subprocess.CREATE_NEW_CONSOLE

    log_file = log_path.open("w", encoding="utf-8")
    try:
        process = subprocess.Popen(
            command,
            cwd=Path.cwd(),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
        )
    finally:
        log_file.close()

    return {
        "pid": int(process.pid),
        "command": " ".join(command),
        "output_dir": str(output_dir),
        "model_output_dir": str(model_output_dir),
        "log_path": str(log_path),
        "run_name": run_name,
    }


def import_completed_training_runs() -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(INGEST_SCRIPT), "--results-dir", str(RESULTS_DIR)],
        cwd=Path.cwd(),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def build_seed_ranking(
    evaluations: pd.DataFrame,
    runs: pd.DataFrame,
    id_agent: str,
    id_env: str,
) -> tuple[pd.DataFrame, str]:
    if not evaluations.empty and id_agent == "DQN":
        ranked = (
            evaluations.sort_values(
                ["completion_rate", "avg_reward", "avg_x_pos"],
                ascending=[False, False, False],
            )
            .groupby("seed", as_index=False)
            .first()
        )
        ranked = ranked.sort_values(
            ["completion_rate", "avg_reward", "avg_x_pos"],
            ascending=[False, False, False],
        )
        display = ranked[
            [
                "seed",
                "completion_rate_pct",
                "completed_count",
                "eval_episodes",
                "avg_reward",
                "avg_x_pos",
                "checkpoint_name",
            ]
        ].copy()
        display.columns = [
            "Seed",
            "Exito formal (%)",
            "Completados",
            "Episodios evaluacion",
            "Reward evaluacion",
            "Promedio eje X",
            "Checkpoint",
        ]
        return display, "evaluacion formal"

    filtered_runs = runs[
        (runs["id_agent"] == id_agent) & (runs["id_env"] == id_env)
    ].copy()
    if filtered_runs.empty:
        return pd.DataFrame(), "sin datos"

    ranked = (
        filtered_runs.sort_values(
            ["completion_rate_pct", "avg_reward", "max_x_pos"],
            ascending=[False, False, False],
        )
        .groupby("seed", as_index=False)
        .first()
    )
    display = ranked[
        ["seed", "completion_rate_pct", "avg_reward", "max_x_pos", "source_file"]
    ].copy()
    display.columns = [
        "Seed",
        "Completitud entrenamiento (%)",
        "Reward entrenamiento",
        "Maximo eje X",
        "Fuente CSV",
    ]
    return display, "entrenamiento historico"


def build_agent_benchmark(
    evaluations: pd.DataFrame,
    runs: pd.DataFrame,
    id_env: str,
    seed: Optional[int],
) -> tuple[pd.DataFrame, list[str]]:
    notes = []
    rows = []

    dqn_evaluations = filter_evaluations(evaluations, "DQN", id_env, seed)
    if not dqn_evaluations.empty:
        rows.extend(
            [
                {
                    "KPI": "Tasa de Completitud Maxima (%)",
                    "DQN": float(dqn_evaluations["completion_rate"].max()) * 100.0,
                    "Fuente DQN": "Evaluacion formal",
                },
                {
                    "KPI": "Distancia Horizontal Maxima (Eje X)",
                    "DQN": float(dqn_evaluations["max_x_pos"].max()),
                    "Fuente DQN": "Evaluacion formal",
                },
                {
                    "KPI": "Recompensa Maxima Obtenida",
                    "DQN": float(dqn_evaluations["avg_reward"].max()),
                    "Fuente DQN": "Evaluacion formal",
                },
            ]
        )
    else:
        dqn_runs = runs[(runs["id_agent"] == "DQN") & (runs["id_env"] == id_env)]
        if seed is not None:
            dqn_runs = dqn_runs[dqn_runs["seed"] == seed]
        rows.extend(
            [
                {
                    "KPI": "Tasa de Completitud Maxima (%)",
                    "DQN": float(dqn_runs["completion_rate_pct"].max())
                    if not dqn_runs.empty
                    else 0.0,
                    "Fuente DQN": "Entrenamiento historico",
                },
                {
                    "KPI": "Distancia Horizontal Maxima (Eje X)",
                    "DQN": float(dqn_runs["max_x_pos"].max())
                    if not dqn_runs.empty
                    else 0.0,
                    "Fuente DQN": "Entrenamiento historico",
                },
                {
                    "KPI": "Recompensa Maxima Obtenida",
                    "DQN": float(dqn_runs["avg_reward"].max())
                    if not dqn_runs.empty
                    else 0.0,
                    "Fuente DQN": "Entrenamiento historico",
                },
            ]
        )

    fsm_runs = runs[(runs["id_agent"] == "FSM") & (runs["id_env"] == id_env)]
    if seed is not None:
        fsm_runs = fsm_runs[fsm_runs["seed"] == seed]
    if fsm_runs.empty:
        notes.append(
            "No hay corridas de LBR historicas para esta seleccion; las barras de "
            "LBR quedan en 0 por ausencia de baseline comparable en la base de datos."
        )

    fsm_completion = (
        float(fsm_runs["completion_rate_pct"].mean()) if not fsm_runs.empty else 0.0
    )
    fsm_max_x = float(fsm_runs["max_x_pos"].max()) if not fsm_runs.empty else 0.0
    fsm_reward = None
    if not fsm_runs.empty and fsm_runs["avg_reward"].notna().any():
        fsm_reward = float(fsm_runs["avg_reward"].max())
    else:
        notes.append(
            "La linea base de reglas (LBR) historica no registra reward en sus CSV; "
            "la barra de recompensa de LBR se muestra como 0 por ausencia de senal, "
            "no como recompensa real calculada."
        )

    fsm_values = {
        "Tasa de Completitud Maxima (%)": fsm_completion,
        "Distancia Horizontal Maxima (Eje X)": fsm_max_x,
        "Recompensa Maxima Obtenida": fsm_reward if fsm_reward is not None else 0.0,
    }

    benchmark = pd.DataFrame(rows)
    benchmark["LBR"] = benchmark["KPI"].map(fsm_values)
    benchmark["Fuente LBR"] = "Historico baseline reglas"
    return benchmark, notes


def seed_clause(seed: Optional[int]) -> tuple[str, tuple]:
    if seed is None:
        return "", ()
    return " AND r.seed = ?", (seed,)


@st.cache_data(ttl=30)
def load_summary(id_agent: str, id_env: str, seed: Optional[int]) -> pd.DataFrame:
    extra_clause, extra_params = seed_clause(seed)
    return read_sql(
        f"""
        SELECT
            r.id_agent,
            r.id_env,
            e.world_name,
            COUNT(DISTINCT r.id_run) AS total_runs,
            COUNT(m.id_metric) AS total_episodes,
            SUM(m.completed) AS completed_episodes,
            ROUND(100.0 * AVG(m.completed), 2) AS avg_completion_rate_pct,
            ROUND(AVG(m.reward), 4) AS avg_reward,
            MAX(m.max_x_pos) AS max_x_pos,
            ROUND(AVG(m.max_x_pos), 2) AS avg_x_pos,
            ROUND(AVG(m.steps), 2) AS avg_steps,
            ROUND(AVG(m.duration_seconds), 3) AS avg_duration_seconds
        FROM runs r
        JOIN environments e ON e.id_env = r.id_env
        JOIN episode_metrics m ON m.id_run = r.id_run
        WHERE r.id_agent = ? AND r.id_env = ?{extra_clause}
        GROUP BY r.id_agent, r.id_env, e.world_name
        """,
        (id_agent, id_env, *extra_params),
    )


@st.cache_data(ttl=30)
def load_episode_series(id_agent: str, id_env: str, seed: Optional[int]) -> pd.DataFrame:
    extra_clause, extra_params = seed_clause(seed)
    return read_sql(
        f"""
        SELECT
            m.episode,
            COUNT(*) AS samples,
            AVG(m.reward) AS reward,
            AVG(m.loss) AS loss,
            AVG(m.epsilon) AS epsilon,
            AVG(m.completed) AS completed,
            AVG(m.max_x_pos) AS max_x_pos,
            AVG(m.steps) AS steps,
            AVG(m.duration_seconds) AS duration_seconds
        FROM episode_metrics m
        JOIN runs r ON r.id_run = m.id_run
        WHERE r.id_agent = ? AND r.id_env = ?{extra_clause}
        GROUP BY m.episode
        ORDER BY m.episode
        """,
        (id_agent, id_env, *extra_params),
    )


@st.cache_data(ttl=30)
def load_agent_comparison(id_env: str) -> pd.DataFrame:
    return read_sql(
        """
        SELECT
            r.id_agent,
            m.episode,
            AVG(m.completed) AS completed,
            AVG(m.max_x_pos) AS max_x_pos
        FROM episode_metrics m
        JOIN runs r ON r.id_run = m.id_run
        WHERE r.id_env = ?
        GROUP BY r.id_agent, m.episode
        ORDER BY r.id_agent, m.episode
        """,
        (id_env,),
    )


def apply_learning_smoothing(data: pd.DataFrame) -> pd.DataFrame:
    if data.empty:
        return data

    smoothed = data.sort_values("episode").copy()
    window = max(1, min(ROLLING_WINDOW, len(smoothed)))
    rolling_columns = ["reward", "loss", "completed"]
    for column in rolling_columns:
        smoothed[f"{column}_ma"] = (
            smoothed[column].rolling(window=window, min_periods=1).mean()
        )

    smoothed["completion_rate_pct_ma"] = smoothed["completed_ma"] * 100.0
    smoothed["max_x_pos_ma"] = (
        smoothed["max_x_pos"].rolling(window=window, min_periods=1).mean()
    )
    smoothed["steps_ma"] = smoothed["steps"].rolling(window=window, min_periods=1).mean()
    return smoothed


def apply_comparison_smoothing(data: pd.DataFrame) -> pd.DataFrame:
    if data.empty:
        return data

    frames = []
    for _, agent_data in data.groupby("id_agent"):
        ordered = agent_data.sort_values("episode").copy()
        window = max(1, min(ROLLING_WINDOW, len(ordered)))
        ordered["completed_ma"] = (
            ordered["completed"].rolling(window=window, min_periods=1).mean()
        )
        ordered["completion_rate_pct_ma"] = ordered["completed_ma"] * 100.0
        ordered["max_x_pos_ma"] = (
            ordered["max_x_pos"].rolling(window=window, min_periods=1).mean()
        )
        frames.append(ordered)

    return pd.concat(frames, ignore_index=True)


def downsample_by_episode(
    data: pd.DataFrame,
    max_points: int = MAX_CHART_POINTS,
    group_columns: Optional[list[str]] = None,
) -> pd.DataFrame:
    if data.empty or len(data) <= max_points:
        return data

    bucket_size = max(1, int(data["episode"].max()) // max_points)
    sampled = data.copy()
    sampled["episode_bucket"] = ((sampled["episode"] - 1) // bucket_size) * bucket_size + 1

    group_columns = group_columns or []
    numeric_columns = [
        column
        for column in sampled.select_dtypes(include="number").columns.tolist()
        if column != "episode_bucket"
    ]
    grouped = sampled.groupby(
        [*group_columns, "episode_bucket"],
        as_index=False,
    )[numeric_columns].mean()
    grouped["episode"] = grouped["episode_bucket"]
    return grouped


def format_number(value: float | int | None, decimals: int = 2) -> str:
    if value is None or pd.isna(value):
        return "-"
    if float(value).is_integer():
        return f"{int(value):,}".replace(",", ".")
    return f"{float(value):,.{decimals}f}"


def format_percent(value: float | int | None) -> str:
    if value is None or pd.isna(value):
        return "-"
    return f"{float(value):.2f}%"


def formal_percent(value: float | int | None) -> str:
    if value is None or pd.isna(value):
        return "-"
    return f"{float(value) * 100.0:.2f}%"


def render_metric_card(
    label: str,
    value: str,
    caption: str,
    accent: str = "accent-blue",
) -> None:
    st.markdown(
        f"""
        <div class="metric-card {accent}">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-caption">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_mini_card(label: str, value: str) -> None:
    st.markdown(
        f"""
        <div class="mini-card">
            <div class="mini-label">{label}</div>
            <div class="mini-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def chart_frame(data: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    if data.empty:
        return pd.DataFrame()
    return data.set_index("episode")[columns]


def styled_line_chart(
    data: pd.DataFrame,
    y_column: str,
    y_title: str,
    color: str = "#38bdf8",
    height: int = 290,
) -> None:
    if data.empty or y_column not in data.columns:
        st.info("No hay datos suficientes para este grafico.")
        return

    chart_data = data[["episode", y_column]].dropna().copy()
    chart = (
        alt.Chart(chart_data)
        .mark_line(color=color, strokeWidth=2.8)
        .encode(
            x=alt.X("episode:Q", title="Episodio"),
            y=alt.Y(f"{y_column}:Q", title=y_title),
            tooltip=[
                alt.Tooltip("episode:Q", title="Episodio", format=",.0f"),
                alt.Tooltip(f"{y_column}:Q", title=y_title, format=",.2f"),
            ],
        )
        .properties(height=height)
        .configure_axis(
            gridColor="#1e2940",
            domainColor="#3b4658",
            tickColor="#3b4658",
            labelColor="#cbd5e1",
            titleColor="#cbd5e1",
            labelFont="Inter",
            titleFont="Sora",
            labelFontSize=12,
            titleFontSize=13,
        )
        .configure_view(strokeWidth=0)
    )
    st.altair_chart(chart, width="stretch")


def styled_multi_line_chart(
    data: pd.DataFrame,
    columns: list[str],
    labels: dict[str, str],
    height: int = 290,
) -> None:
    if data.empty:
        st.info("No hay datos suficientes para este grafico.")
        return

    available_columns = [column for column in columns if column in data.columns]
    chart_data = data[["episode", *available_columns]].dropna(how="all").copy()
    melted = chart_data.melt(
        id_vars="episode",
        value_vars=available_columns,
        var_name="Metrica",
        value_name="Valor",
    )
    melted["Metrica"] = melted["Metrica"].map(labels).fillna(melted["Metrica"])
    chart = (
        alt.Chart(melted)
        .mark_line(strokeWidth=2.5)
        .encode(
            x=alt.X("episode:Q", title="Episodio"),
            y=alt.Y("Valor:Q", title="Valor"),
            color=alt.Color(
                "Metrica:N",
                scale=alt.Scale(range=["#38bdf8", "#34d399", "#f59e0b"]),
                legend=alt.Legend(orient="bottom", title=None),
            ),
            tooltip=[
                alt.Tooltip("episode:Q", title="Episodio", format=",.0f"),
                alt.Tooltip("Metrica:N", title="Metrica"),
                alt.Tooltip("Valor:Q", title="Valor", format=",.2f"),
            ],
        )
        .properties(height=height)
        .configure_axis(
            gridColor="#1e2940",
            domainColor="#3b4658",
            tickColor="#3b4658",
            labelColor="#cbd5e1",
            titleColor="#cbd5e1",
            labelFont="Inter",
            titleFont="Sora",
            labelFontSize=12,
            titleFontSize=13,
        )
        .configure_view(strokeWidth=0)
    )
    st.altair_chart(chart, width="stretch")


def styled_bar_chart(data: pd.DataFrame, height: int = 240) -> None:
    chart_data = data.reset_index().rename(columns={"index": "Agente"})
    chart = (
        alt.Chart(chart_data)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("Agente:N", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Valor:Q", title=None),
            color=alt.Color(
                "Agente:N",
                scale=alt.Scale(domain=["DQN", "LBR"], range=["#f43f5e", "#38bdf8"]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Agente:N"),
                alt.Tooltip("Valor:Q", format=",.2f"),
            ],
        )
        .properties(height=height)
        .configure_axis(
            gridColor="#1e2940",
            domainColor="#3b4658",
            tickColor="#3b4658",
            labelColor="#cbd5e1",
            titleColor="#cbd5e1",
            labelFont="Inter",
            titleFont="Sora",
            labelFontSize=12,
            titleFontSize=13,
        )
        .configure_view(strokeWidth=0)
    )
    st.altair_chart(chart, width="stretch")


def seed_label_to_value(seed_label: str) -> Optional[int]:
    if seed_label == ALL_SEEDS_LABEL:
        return None
    return int(seed_label.replace("Seed ", ""))


if not DB_PATH.exists():
    st.error(
        "No se encontro mario_analytics.db. Ejecuta primero "
        "`python database.py` y `python ingest_history.py`."
    )
    st.stop()

agents, environments = load_dimension_catalog()
if agents.empty or environments.empty:
    st.error("La base de datos no contiene datos historicos suficientes.")
    st.stop()

agent_labels = {
    f"{agent_display(row.id_agent)} - {AGENT_DISPLAY_DESC.get(row.id_agent, row.name)}": row.id_agent
    for row in agents.itertuples()
}
env_labels = {
    row.world_name: row.id_env for row in environments.itertuples()
}

st.sidebar.title("Panel Ejecutivo")
selected_agent_label = st.sidebar.selectbox(
    "Seleccione el Agente",
    options=list(agent_labels.keys()),
)
selected_env_label = st.sidebar.selectbox(
    "Seleccione el Entorno",
    options=list(env_labels.keys()),
)
selected_agent = agent_labels[selected_agent_label]
selected_env = env_labels[selected_env_label]

seed_values = load_seed_options(selected_agent, selected_env)
seed_options = [ALL_SEEDS_LABEL] + [f"Seed {seed}" for seed in seed_values]
selected_seed_label = st.sidebar.selectbox("Semilla (Seed)", options=seed_options)
selected_seed = seed_label_to_value(selected_seed_label)

st.sidebar.divider()
st.sidebar.caption("Opciones avanzadas")
audit_mode = st.sidebar.checkbox(
    "Activar modo auditoria (Ver desglose por corrida)",
    value=False,
)

st.sidebar.divider()
st.sidebar.caption(
    "Datos recuperados en vivo desde SQLite (`mario_analytics.db`)."
)

summary = load_summary(selected_agent, selected_env, selected_seed)
raw_metrics = load_episode_series(selected_agent, selected_env, selected_seed)
metrics = downsample_by_episode(apply_learning_smoothing(raw_metrics))
runs = load_run_catalog()
all_evaluations = load_formal_evaluations()
formal_evaluations = filter_evaluations(
    all_evaluations,
    selected_agent,
    selected_env,
    selected_seed,
)
best_dqn_evaluations_for_env = filter_evaluations(
    all_evaluations,
    "DQN",
    selected_env,
    None,
)
seed_ranking_evaluations = filter_evaluations(
    all_evaluations,
    selected_agent,
    selected_env,
    None,
)
best_eval = best_formal_evaluation(formal_evaluations)
best_dqn_eval_for_env = best_formal_evaluation(best_dqn_evaluations_for_env)
best_review_seed = None
if best_dqn_eval_for_env is not None and not pd.isna(best_dqn_eval_for_env["seed"]):
    best_review_seed = int(best_dqn_eval_for_env["seed"])
review_raw_metrics = (
    load_episode_series("DQN", selected_env, best_review_seed)
    if best_review_seed is not None
    else raw_metrics
)
review_metrics = downsample_by_episode(apply_learning_smoothing(review_raw_metrics))
benchmark, benchmark_notes = build_agent_benchmark(
    all_evaluations,
    runs,
    selected_env,
    selected_seed,
)

if summary.empty:
    st.warning("No hay datos historicos para la seleccion actual.")
    st.stop()

summary_row = summary.iloc[0]
world_name = str(summary_row["world_name"])
seed_context = "todas las semillas" if selected_seed is None else f"seed {selected_seed}"

header = st.container()
with header:
    st.markdown(
        f"""
        <div class="hero-panel">
            <div class="eyebrow">Observatorio RL Mario</div>
            <h1 class="hero-title">Panel de evidencia experimental</h1>
            <p class="hero-copy">
                Evaluacion ejecutiva de agentes autonomos: inferencia formal,
                aprendizaje historico y comparacion contra reglas deterministicas.
            </p>
            <div class="context-row">
                <span class="pill">Agente: {agent_display(selected_agent)}</span>
                <span class="pill">Entorno: {world_name}</span>
                <span class="pill">Muestra: {seed_context}</span>
                <span class="pill">Ventana MA: {ROLLING_WINDOW} episodios</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    evidence_message = (
        "Los KPIs principales usan evaluacion formal de inferencia. Las curvas "
        "inferiores muestran entrenamiento historico suavizado, para explicar "
        "el proceso sin confundirlo con el resultado final del modelo."
    )
    if selected_agent == "FSM":
        evidence_message = (
            "La LBR no genera checkpoints entrenados; sus KPIs se calculan desde "
            "las corridas historicas persistidas en SQLite."
        )
    st.markdown(
        f"""
        <div class="evidence-strip">
            {evidence_message}
        </div>
        """,
        unsafe_allow_html=True,
    )

kpi_area = st.container()
with kpi_area:
    kpi_cols = st.columns(4)
    has_formal_eval = best_eval is not None
    uses_lbr_history = selected_agent == "FSM" and not has_formal_eval

    if uses_lbr_history:
        success_label = "Tasa de Exito Historica"
        success_value = format_percent(summary_row["avg_completion_rate_pct"])
        success_caption = "Promedio historico de la linea base de reglas."
        x_label = "Maximo Eje X Historico"
        x_value = format_number(summary_row["max_x_pos"])
        x_caption = "Mayor distancia horizontal registrada por LBR."
        reward_label = "Reward Promedio Historico"
        reward_value = (
            format_number(summary_row["avg_reward"], decimals=2)
            if not pd.isna(summary_row["avg_reward"])
            else "Sin dato"
        )
        reward_caption = "El CSV historico de este mundo no incluye reward."
        checkpoint_value = "No aplica"
        eval_episodes_label = "Episodios historicos LBR"
        eval_episodes_value = format_number(summary_row["total_episodes"])
        completed_label = "Completados historicos"
        completed_value = format_number(summary_row["completed_episodes"])
    else:
        formal_success = best_eval["completion_rate"] if has_formal_eval else None
        formal_reward = best_eval["avg_reward"] if has_formal_eval else None
        success_label = "Tasa de Exito del Mejor Modelo"
        success_value = formal_percent(formal_success)
        success_caption = "Evaluacion formal de inferencia sobre checkpoint entrenado."
        x_label = "Maximo Eje X Evaluado"
        x_value = format_number(
            best_eval["max_x_pos"] if has_formal_eval else summary_row["max_x_pos"]
        )
        x_caption = "Mayor distancia horizontal alcanzada por el mejor modelo."
        reward_label = "Reward Promedio Evaluacion"
        reward_value = format_number(formal_reward, decimals=2)
        reward_caption = "Recompensa promedio registrada durante evaluacion formal."
        checkpoint_value = str(best_eval["checkpoint_name"]) if has_formal_eval else "-"
        eval_episodes_label = "Episodios evaluacion formal"
        eval_episodes_value = format_number(
            best_eval["eval_episodes"] if has_formal_eval else None
        )
        completed_label = "Completados en evaluacion"
        completed_value = format_number(
            best_eval["completed_count"] if has_formal_eval else None
        )

    with kpi_cols[0]:
        render_metric_card(
            success_label,
            success_value,
            success_caption,
            "accent-red",
        )
    with kpi_cols[1]:
        render_metric_card(
            "Completitud Historica",
            format_percent(summary_row["avg_completion_rate_pct"]),
            "Promedio de entrenamiento; incluye exploracion y fallos iniciales.",
            "accent-blue",
        )
    with kpi_cols[2]:
        render_metric_card(
            x_label,
            x_value,
            x_caption,
            "accent-green",
        )
    with kpi_cols[3]:
        render_metric_card(
            reward_label,
            reward_value,
            reward_caption,
            "accent-amber",
        )

eval_context_cols = st.columns([1, 1, 1])
with eval_context_cols[0]:
    render_mini_card("Checkpoint evaluado", checkpoint_value)
with eval_context_cols[1]:
    render_mini_card(eval_episodes_label, eval_episodes_value)
with eval_context_cols[2]:
    render_mini_card(completed_label, completed_value)

context_cols = st.columns([1, 1, 1])
with context_cols[0]:
    render_mini_card("Corridas entrenamiento", format_number(summary_row["total_runs"]))
with context_cols[1]:
    render_mini_card("Promedio eje X entrenamiento", format_number(summary_row["avg_x_pos"]))
with context_cols[2]:
    render_mini_card("Episodios historicos", format_number(summary_row["total_episodes"]))

if best_eval is None and selected_agent != "FSM":
    st.warning(
        "No se encontraron CSVs de evaluacion formal para esta seleccion. "
        "Los KPIs principales quedan sin resultado final y solo se muestran "
        "metricas historicas de entrenamiento."
    )

with st.expander("Fuente del KPI principal", expanded=False):
    if best_eval is not None:
        st.markdown(
            f"""
            - Fuente: `{best_eval['source_file']}`
            - Checkpoint: `{best_eval['checkpoint_name']}`
            - Tasa formal: `{formal_percent(best_eval['completion_rate'])}`
            - Evaluacion: `{format_number(best_eval['completed_count'])}` completados
              de `{format_number(best_eval['eval_episodes'])}` episodios
            """
        )
    else:
        if selected_agent == "FSM":
            reward_source = (
                format_number(summary_row["avg_reward"], decimals=2)
                if not pd.isna(summary_row["avg_reward"])
                else "No registrado en los CSV historicos"
            )
            st.markdown(
                f"""
                - Fuente: `mario_analytics.db`
                - Agente: `LBR - Linea base de reglas`
                - Corridas historicas: `{format_number(summary_row['total_runs'])}`
                - Episodios historicos: `{format_number(summary_row['total_episodes'])}`
                - Completados historicos: `{format_number(summary_row['completed_episodes'])}`
                - Reward historico: `{reward_source}`
                """
            )
        else:
            st.markdown("Sin evaluacion formal disponible para esta seleccion.")

training_cols = st.columns([1, 1, 1])
with training_cols[0]:
    render_mini_card(
        "Reward promedio entrenamiento",
        format_number(summary_row["avg_reward"], decimals=2),
    )
with training_cols[1]:
    render_mini_card("Maximo eje X entrenamiento", format_number(summary_row["max_x_pos"]))
with training_cols[2]:
    render_mini_card("Pasos promedio entrenamiento", format_number(summary_row["avg_steps"]))

with st.expander("Resumen funcional del sistema", expanded=False):
    st.markdown(
        """
        - **Arquitectura por capas:** el panel (presentacion) consume datos de
          SQLite (persistencia), que registran la actividad de los agentes sobre
          el entorno de simulacion. Las capas operan de forma desacoplada.
        - **Agentes:** un agente DQN (aprendizaje por refuerzo) y una linea base
          de reglas (LBR), comparables en *Comparacion DQN vs LBR* y *Modo Demo*.
        - **Persistencia:** los KPIs, curvas y tablas se recuperan desde
          `mario_analytics.db` (tablas `runs` y `episode_metrics`).
        - **Monitoreo:** KPIs ejecutivos, curvas de aprendizaje y comparacion de
          resultados en las pestanas siguientes.
        """
    )

overview_tab, learning_tab, comparison_tab, live_tab, training_tab = st.tabs(
    [
        "Resumen Ejecutivo",
        "Mejor Entrenamiento",
        "Comparacion DQN vs LBR",
        "Modo Demo",
        "Entrenamiento Local",
    ]
)

with overview_tab:
    st.caption(
        "Indicadores de desempeno y resultados comparativos."
    )
    left, right = st.columns([1.05, 0.95])
    with left:
        st.subheader("Lectura ejecutiva")
        st.markdown(
            """
            <div class="section-copy">
            Este panel traduce telemetria tecnica del entrenamiento en indicadores
            auditables: avance horizontal, recompensa, completitud y estabilidad.
            Las curvas usan media movil para que la comision observe tendencia
            real de aprendizaje, no variacion episodica de bajo nivel.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("")
        st.info(
            "Cuando seleccionas Todas, el sistema promedia primero las corridas "
            "historicas por episodio y luego aplica rolling average de 100 episodios."
        )
    with right:
        st.subheader("Datos consolidados")
        overview_data = pd.DataFrame(
            [
                {"Indicador": "Agente", "Valor": selected_agent},
                {"Indicador": "Entorno", "Valor": world_name},
                {"Indicador": "Semilla", "Valor": seed_context},
                {
                    "Indicador": "Corridas historicas",
                    "Valor": format_number(summary_row["total_runs"]),
                },
                {
                    "Indicador": "Episodios evaluados",
                    "Valor": format_number(summary_row["total_episodes"]),
                },
                {
                    "Indicador": "Progreso maximo",
                    "Valor": format_number(summary_row["max_x_pos"]),
                },
            ]
        )
        st.dataframe(overview_data, width="stretch", hide_index=True)

    st.subheader("Progreso horizontal suavizado")
    if metrics.empty:
        st.info("No hay metricas suficientes para graficar esta seleccion.")
    else:
        styled_line_chart(metrics, "max_x_pos_ma", "Eje X promedio", "#34d399")

    st.subheader("Top de Mejores Semillas")
    seed_ranking, ranking_source = build_seed_ranking(
        seed_ranking_evaluations,
        runs,
        selected_agent,
        selected_env,
    )
    if seed_ranking.empty:
        st.info("No hay informacion suficiente para construir ranking de semillas.")
    else:
        st.caption(f"Ranking basado en {ranking_source}.")
        st.dataframe(seed_ranking, width="stretch", hide_index=True)

with learning_tab:
    st.subheader("Mejor entrenamiento disponible para defensa")
    if best_dqn_eval_for_env is not None:
        best_cols = st.columns(4)
        with best_cols[0]:
            render_mini_card("Seed seleccionada", f"Seed {best_review_seed}")
        with best_cols[1]:
            render_mini_card(
                "Exito formal",
                formal_percent(best_dqn_eval_for_env["completion_rate"]),
            )
        with best_cols[2]:
            render_mini_card(
                "Completados",
                f"{format_number(best_dqn_eval_for_env['completed_count'])} / "
                f"{format_number(best_dqn_eval_for_env['eval_episodes'])}",
            )
        with best_cols[3]:
            render_mini_card("Checkpoint", str(best_dqn_eval_for_env["checkpoint_name"]))
        st.info(
            "Esta vista usa automaticamente el mejor DQN formal del mundo "
            "seleccionado. Asi puedes revisar una curva representativa y luego "
            "ejecutar el mismo checkpoint en Modo Demo."
        )
    else:
        st.warning(
            "No hay evaluacion formal DQN para este mundo. Se muestran las "
            "metricas disponibles segun los filtros laterales."
        )

    if review_metrics.empty:
        st.info("No hay metricas suficientes para graficar esta seleccion.")
    else:
        top_cols = st.columns([1, 1])
        with top_cols[0]:
            st.subheader("Reward - media movil 100")
            st.markdown(
                "<div class='section-copy'>Senal de desempeno suavizada. "
                "La pendiente permite evaluar si el agente mejora con la experiencia.</div>",
                unsafe_allow_html=True,
            )
            styled_line_chart(review_metrics, "reward_ma", "Reward MA100", "#f59e0b")
        with top_cols[1]:
            st.subheader("Completitud - media movil 100")
            st.markdown(
                "<div class='section-copy'>Porcentaje de exito reciente. "
                "Un valor de 80 equivale a 80% de episodios exitosos en la ventana.</div>",
                unsafe_allow_html=True,
            )
            styled_line_chart(
                review_metrics,
                "completion_rate_pct_ma",
                "Completitud MA100 (%)",
                "#38bdf8",
            )

        st.subheader("Optimizacion del modelo")
        opt_cols = st.columns([1, 1])
        with opt_cols[0]:
            styled_line_chart(review_metrics, "loss_ma", "Loss MA100", "#f43f5e")
            st.caption("Loss suavizado: estabilidad del ajuste de la red.")
        with opt_cols[1]:
            styled_line_chart(review_metrics, "epsilon", "Epsilon", "#38bdf8")
            st.caption("Epsilon sin suavizado severo: exploracion hacia explotacion.")

with comparison_tab:
    st.caption(
        "Aprendizaje por refuerzo (DQN) frente a linea base de reglas "
        "deterministas (LBR)."
    )
    st.subheader(f"Comparacion ejecutiva DQN vs LBR en {world_name}")
    st.info(
        "DQN optimiza su politica mediante experimentacion y Deep Learning, "
        "logrando superar obstaculos complejos. La LBR opera mediante reglas "
        "rigidas (If-Else), por lo que no aprende ni adapta su estrategia ante "
        "variaciones topograficas, estancandose estructuralmente."
    )

    if benchmark.empty:
        st.info("No hay datos suficientes para construir el benchmark comparativo.")
    else:
        st.markdown(
            "<div class='section-copy'>La comparacion usa el mejor resultado formal "
            "disponible para DQN y el resumen historico de la linea base de reglas "
            "(LBR). Se evita comparar ambos como series temporales porque la LBR no "
            "tiene proceso de aprendizaje.</div>",
            unsafe_allow_html=True,
        )

        bar_cols = st.columns(3)
        for index, row in benchmark.iterrows():
            chart_data = pd.DataFrame(
                {
                    "Agente": ["DQN", "LBR"],
                    "Valor": [row["DQN"], row["LBR"]],
                }
            ).set_index("Agente")
            with bar_cols[index]:
                st.subheader(row["KPI"])
                styled_bar_chart(chart_data)
                st.caption(
                    f"DQN: {row['Fuente DQN']} | LBR: {row['Fuente LBR']}"
                )

        if benchmark_notes:
            for note in benchmark_notes:
                st.warning(note)

        st.subheader("Tabla de benchmark")
        st.dataframe(benchmark, width="stretch", hide_index=True)

with live_tab:
    st.caption(
        "Ejecucion del agente DQN entrenado (inferencia) sobre el entorno de "
        "simulacion."
    )
    st.subheader("Modo Demo")
    demo_checkpoint = (
        resolve_checkpoint_path(DEMO_PRESENTATION_CHECKPOINTS.get(selected_env))
        or (
            resolve_checkpoint_path(best_dqn_eval_for_env["checkpoint_path"])
            if best_dqn_eval_for_env is not None
            else None
        )
    )
    demo_available = (
        demo_checkpoint is not None
        and demo_checkpoint.exists()
        and PLAY_SCRIPT.exists()
    )

    inf_cols = st.columns(3)
    with inf_cols[0]:
        inf_episodes = st.number_input(
            "Episodios a ejecutar",
            min_value=1,
            max_value=20,
            value=1,
            step=1,
            help=(
                "Para la demo de defensa, 1 usa la corrida determinista probada. "
                "Subelo si quieres ver varios intentos seguidos."
            ),
        )
    with inf_cols[1]:
        inf_random_start = st.number_input(
            "Arranque aleatorio (frames)",
            min_value=0,
            max_value=30,
            value=0,
            step=1,
            help=(
                "Frames de espera al inicio de cada episodio. Da variacion para "
                "que no se repita siempre la misma corrida. 0 = determinista."
            ),
        )
    with inf_cols[2]:
        inf_epsilon = st.number_input(
            "Epsilon (exploracion)",
            min_value=0.0,
            max_value=0.5,
            value=0.0,
            step=0.01,
            format="%.2f",
            help=(
                "Probabilidad de accion aleatoria durante el juego. 0 = juego "
                "limpio; 0.05 imita la evaluacion formal del 68%."
            ),
        )
    if st.button(
        "Ejecutar Demo Visual del DQN",
        disabled=not demo_available,
        type="primary",
    ):
        try:
            pid = launch_inference(
                demo_checkpoint,
                selected_env,
                episodes=int(inf_episodes),
                random_start=int(inf_random_start),
                epsilon=float(inf_epsilon),
            )
            st.success(
                f"Inferencia lanzada en proceso {pid} "
                f"({int(inf_episodes)} episodios). "
                "La ventana del juego deberia abrirse aparte y mostrar la corrida "
                "visual del mundo seleccionado."
            )
        except Exception as exc:
            st.error(f"No se pudo ejecutar la inferencia: {exc}")

    if not demo_available:
        if best_dqn_eval_for_env is None:
            st.info("No hay evaluacion formal DQN con checkpoint para este mundo.")
        elif demo_checkpoint is None or not demo_checkpoint.exists():
            st.warning("El checkpoint seleccionado no existe en disco.")
        elif not PLAY_SCRIPT.exists():
            st.warning("No se encontro play.py para ejecutar la inferencia.")

    demo_metrics = review_metrics if not review_metrics.empty else metrics
    if demo_metrics.empty:
        st.info("No hay metricas suficientes para activar el modo demo.")
    else:
        min_episode = int(demo_metrics["episode"].min())
        max_episode = int(demo_metrics["episode"].max())
        nav_cols = st.columns(2)
        with nav_cols[0]:
            current_episode = int(
                st.number_input(
                    "Episodio del mejor entrenamiento",
                    min_value=min_episode,
                    max_value=max_episode,
                    value=max_episode,
                    step=max(1, (max_episode - min_episode) // 50 or 1),
                    help=(
                        "Escribe el numero de episodio historico que quieres "
                        "inspeccionar (entre "
                        f"{min_episode} y {max_episode})."
                    ),
                )
            )
        with nav_cols[1]:
            window_size = int(
                st.number_input(
                    "Ventana visible (episodios)",
                    min_value=25,
                    max_value=750,
                    value=150,
                    step=25,
                    help="Cantidad de episodios previos mostrados en la curva.",
                )
            )
        live_window = demo_metrics[
            demo_metrics["episode"].between(
                max(min_episode, current_episode - window_size),
                current_episode,
            )
        ]
        current_row = demo_metrics[demo_metrics["episode"] <= current_episode].tail(1)

        live_cols = st.columns(4)
        if not current_row.empty:
            row = current_row.iloc[0]
            live_cols[0].metric("Reward MA100", format_number(row["reward_ma"]))
            live_cols[1].metric("Eje X MA100", format_number(row["max_x_pos_ma"]))
            live_cols[2].metric(
                "Completitud MA100",
                format_percent(row["completion_rate_pct_ma"]),
            )
            live_cols[3].metric("Muestras", format_number(row["samples"]))

        styled_multi_line_chart(
            live_window,
            ["reward_ma", "max_x_pos_ma", "completion_rate_pct_ma"],
            {
                "reward_ma": "Reward MA100",
                "max_x_pos_ma": "Eje X MA100",
                "completion_rate_pct_ma": "Completitud MA100",
            },
        )

with training_tab:
    st.caption(
        "El frontend lanza el backend de entrenamiento, que escribe resultados "
        "e importa metricas a SQLite."
    )
    st.subheader("Laboratorio de entrenamiento local")
    st.markdown(
        """
        <div class="section-copy">
        Lanza nuevas corridas desde el dashboard sin bloquear la interfaz.
        Cada ejecucion escribe CSV, manifest, checkpoints y un log local; cuando
        termine, puedes importarla a SQLite para que aparezca en los graficos.
        </div>
        """,
        unsafe_allow_html=True,
    )
    if "local_training_runs" not in st.session_state:
        st.session_state["local_training_runs"] = []

    with st.form("local_training_form"):
        run_cols = st.columns(4)
        with run_cols[0]:
            training_env_label = st.selectbox(
                "Mundo",
                options=list(env_labels.keys()),
                index=list(env_labels.keys()).index(selected_env_label),
            )
        with run_cols[1]:
            training_agent = st.selectbox(
                "Agente",
                options=["dqn", "fsm"],
                format_func=lambda a: {"dqn": "DQN", "fsm": "LBR"}.get(a, a),
            )
        with run_cols[2]:
            training_episodes = st.number_input(
                "Episodios",
                min_value=1,
                max_value=100000,
                value=5,
                step=1,
                help=(
                    "Para defensa en vivo usa un valor bajo y seguro "
                    "(1, 3, 5 o 10). Los resultados reales se muestran desde "
                    "SQLite, no se reentrenan en la demo."
                ),
            )
        with run_cols[3]:
            training_seed = st.number_input(
                "Seed",
                min_value=0,
                max_value=999999,
                value=42,
                step=1,
            )

        exec_cols = st.columns(2)
        with exec_cols[0]:
            training_render = st.checkbox(
                "Render visual",
                value=False,
                help="Muestra la ventana del emulador. Es mas lento.",
            )
        with exec_cols[1]:
            training_require_cuda = st.checkbox(
                "Exigir CUDA",
                value=False,
                help="Activalo solo si tienes GPU/CUDA disponible.",
            )

        with st.expander("Hiperparametros avanzados", expanded=False):
            hp_cols = st.columns(4)
            with hp_cols[0]:
                learning_rate = st.number_input(
                    "Learning rate",
                    min_value=0.000001,
                    max_value=0.01,
                    value=0.00005,
                    step=0.00001,
                    format="%.6f",
                )
            with hp_cols[1]:
                epsilon_min = st.number_input(
                    "Epsilon minimo",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.05,
                    step=0.01,
                    format="%.2f",
                )
            with hp_cols[2]:
                epsilon_decay_episodes = st.number_input(
                    "Epsilon decay episodios",
                    min_value=1,
                    max_value=100000,
                    value=max(50, int(training_episodes)),
                    step=50,
                )
            with hp_cols[3]:
                x_reward_scale = st.number_input(
                    "Reward escala eje X",
                    min_value=0.0,
                    max_value=2.0,
                    value=0.1,
                    step=0.05,
                    format="%.2f",
                )

            hp_cols_2 = st.columns(3)
            with hp_cols_2[0]:
                train_death_penalty = st.number_input(
                    "Penalizacion muerte",
                    min_value=0.0,
                    max_value=50.0,
                    value=6.0,
                    step=1.0,
                    format="%.1f",
                )
            with hp_cols_2[1]:
                model_checkpoint_every = st.number_input(
                    "Checkpoint cada N episodios",
                    min_value=0,
                    max_value=100000,
                    value=1000,
                    step=100,
                )
            with hp_cols_2[2]:
                evaluation_random_start_max = st.number_input(
                    "Random start evaluacion",
                    min_value=0,
                    max_value=60,
                    value=5,
                    step=1,
                )

            hp_cols_3 = st.columns(2)
            with hp_cols_3[0]:
                gamma = st.number_input(
                    "Gamma (factor de descuento)",
                    min_value=0.80,
                    max_value=0.9999,
                    value=0.995,
                    step=0.001,
                    format="%.4f",
                    help=(
                        "Peso de las recompensas futuras. Valores altos "
                        "(0.99-0.999) favorecen recompensas a largo plazo."
                    ),
                )
            with hp_cols_3[1]:
                batch_size = st.number_input(
                    "Batch size",
                    min_value=8,
                    max_value=1024,
                    value=64,
                    step=8,
                    help=(
                        "Tamano del lote muestreado del replay buffer en cada "
                        "actualizacion de la red."
                    ),
                )

        launch_training = st.form_submit_button(
            "Lanzar entrenamiento local",
            type="primary",
            disabled=not TRAIN_SCRIPT.exists(),
        )

    if launch_training:
        try:
            training_env = env_labels[training_env_label]
            launched_run = launch_training_run(
                id_env=training_env,
                world_name=training_env_label,
                agent_name=training_agent,
                episodes=int(training_episodes),
                seed=int(training_seed),
                render=bool(training_render),
                require_cuda=bool(training_require_cuda),
                learning_rate=float(learning_rate),
                epsilon_min=float(epsilon_min),
                epsilon_decay_episodes=int(epsilon_decay_episodes),
                x_reward_scale=float(x_reward_scale),
                train_death_penalty=float(train_death_penalty),
                model_checkpoint_every=int(model_checkpoint_every),
                evaluation_random_start_max=int(evaluation_random_start_max),
                gamma=float(gamma),
                batch_size=int(batch_size),
            )
            st.session_state["local_training_runs"].insert(0, launched_run)
            st.success(
                f"Entrenamiento lanzado en proceso {launched_run['pid']}. "
                "Puedes revisar el log mientras termina."
            )
        except Exception as exc:
            st.error(f"No se pudo lanzar el entrenamiento: {exc}")

    st.subheader("Corridas lanzadas desde este panel")
    if st.session_state["local_training_runs"]:
        st.dataframe(
            pd.DataFrame(st.session_state["local_training_runs"]),
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("Aun no hay corridas lanzadas en esta sesion del dashboard.")

    import_cols = st.columns([1, 2])
    with import_cols[0]:
        import_finished = st.button(
            "Importar resultados terminados",
            disabled=not INGEST_SCRIPT.exists(),
        )
    with import_cols[1]:
        st.caption(
            "Usa este boton cuando el proceso ya haya finalizado. Refresca la "
            "base SQLite con los CSV nuevos bajo results/."
        )

    if import_finished:
        try:
            result = import_completed_training_runs()
            st.cache_data.clear()
            if result.returncode == 0:
                st.success("Importacion ejecutada correctamente.")
            else:
                st.error(f"Importacion termino con codigo {result.returncode}.")
            output_text = "\n".join(
                text for text in [result.stdout, result.stderr] if text
            ).strip()
            if output_text:
                st.code(output_text[-5000:])
        except Exception as exc:
            st.error(f"No se pudo importar la evidencia nueva: {exc}")

if audit_mode:
    st.divider()
    st.subheader("Modo auditoria: desglose por corrida")
    st.markdown(
        "<div class='audit-note'>Vista secundaria para revisar el desglose por "
        "CSV importado, semilla y corrida individual.</div>",
        unsafe_allow_html=True,
    )
    audit_data = runs[
        (runs["id_agent"] == selected_agent) & (runs["id_env"] == selected_env)
    ]
    if selected_seed is not None:
        audit_data = audit_data[audit_data["seed"] == selected_seed]
    audit_data = audit_data.sort_values(
        ["completion_rate_pct", "max_x_pos"],
        ascending=[False, False],
    )
    audit_display = audit_data.copy()
    if "id_agent" in audit_display.columns:
        audit_display["id_agent"] = audit_display["id_agent"].map(agent_display)
    st.dataframe(audit_display, width="stretch", hide_index=True)
