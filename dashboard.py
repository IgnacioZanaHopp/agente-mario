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
from pathlib import Path
from typing import Iterator, Optional

import pandas as pd
import streamlit as st
import altair as alt


DB_PATH = Path("mario_analytics.db")
RESULTS_DIR = Path("results")
PLAY_SCRIPT = Path("play.py")
ROLLING_WINDOW = 100
MAX_CHART_POINTS = 1400
ALL_SEEDS_LABEL = "Todas (Promedio Consolidado)"


st.set_page_config(
    page_title="Mario AI Analytics",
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


def launch_inference(checkpoint_path: Path, id_env: str) -> int:
    env = os.environ.copy()
    env["DQN_ENV_NAME"] = id_env
    env["DQN_LEVEL_ID"] = id_env.replace("SuperMarioBros-", "").replace("-v0", "")

    command = [
        sys.executable,
        str(PLAY_SCRIPT),
        "--model",
        str(checkpoint_path),
        "--episodes",
        "3",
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
            "No hay corridas FSM historicas para esta seleccion; las barras FSM "
            "quedan en 0 por ausencia de baseline comparable en la base de datos."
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
            "El baseline FSM historico no registra reward en sus CSV; "
            "la barra de recompensa FSM se muestra como 0 por ausencia de senal, "
            "no como recompensa real calculada."
        )

    fsm_values = {
        "Tasa de Completitud Maxima (%)": fsm_completion,
        "Distancia Horizontal Maxima (Eje X)": fsm_max_x,
        "Recompensa Maxima Obtenida": fsm_reward if fsm_reward is not None else 0.0,
    }

    benchmark = pd.DataFrame(rows)
    benchmark["FSM"] = benchmark["KPI"].map(fsm_values)
    benchmark["Fuente FSM"] = "Historico baseline reglas"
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
            gridColor="#263244",
            domainColor="#3b4658",
            tickColor="#3b4658",
            labelColor="#cbd5e1",
            titleColor="#cbd5e1",
        )
        .configure_view(strokeWidth=0)
    )
    st.altair_chart(chart, use_container_width=True)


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
            gridColor="#263244",
            domainColor="#3b4658",
            tickColor="#3b4658",
            labelColor="#cbd5e1",
            titleColor="#cbd5e1",
        )
        .configure_view(strokeWidth=0)
    )
    st.altair_chart(chart, use_container_width=True)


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
                scale=alt.Scale(domain=["DQN", "FSM"], range=["#f43f5e", "#38bdf8"]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Agente:N"),
                alt.Tooltip("Valor:Q", format=",.2f"),
            ],
        )
        .properties(height=height)
        .configure_axis(
            gridColor="#263244",
            domainColor="#3b4658",
            tickColor="#3b4658",
            labelColor="#cbd5e1",
            titleColor="#cbd5e1",
        )
        .configure_view(strokeWidth=0)
    )
    st.altair_chart(chart, use_container_width=True)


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
    f"{row.id_agent} - {row.name}": row.id_agent for row in agents.itertuples()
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
seed_ranking_evaluations = filter_evaluations(
    all_evaluations,
    selected_agent,
    selected_env,
    None,
)
best_eval = best_formal_evaluation(formal_evaluations)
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
                <span class="pill">Agente: {selected_agent}</span>
                <span class="pill">Entorno: {world_name}</span>
                <span class="pill">Muestra: {seed_context}</span>
                <span class="pill">Ventana MA: {ROLLING_WINDOW} episodios</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="evidence-strip">
            Los KPIs principales usan evaluacion formal de inferencia. Las curvas
            inferiores muestran entrenamiento historico suavizado, para explicar
            el proceso sin confundirlo con el resultado final del modelo.
        </div>
        """,
        unsafe_allow_html=True,
    )

kpi_area = st.container()
with kpi_area:
    kpi_cols = st.columns(4)
    formal_success = best_eval["completion_rate"] if best_eval is not None else None
    formal_reward = best_eval["avg_reward"] if best_eval is not None else None
    formal_checkpoint = best_eval["checkpoint_name"] if best_eval is not None else "-"
    with kpi_cols[0]:
        render_metric_card(
            "Tasa de Exito del Mejor Modelo",
            formal_percent(formal_success),
            "Evaluacion formal de inferencia sobre checkpoint entrenado.",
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
            "Maximo Eje X Evaluado",
            format_number(
                best_eval["max_x_pos"]
                if best_eval is not None
                else summary_row["max_x_pos"]
            ),
            "Mayor distancia horizontal alcanzada por el mejor modelo.",
            "accent-green",
        )
    with kpi_cols[3]:
        render_metric_card(
            "Reward Promedio Evaluacion",
            format_number(formal_reward, decimals=2),
            "Recompensa promedio registrada durante evaluacion formal.",
            "accent-amber",
        )

eval_context_cols = st.columns([1, 1, 1])
with eval_context_cols[0]:
    render_mini_card("Checkpoint evaluado", str(formal_checkpoint))
with eval_context_cols[1]:
    render_mini_card(
        "Episodios evaluacion formal",
        format_number(best_eval["eval_episodes"] if best_eval is not None else None),
    )
with eval_context_cols[2]:
    render_mini_card(
        "Completados en evaluacion",
        format_number(best_eval["completed_count"] if best_eval is not None else None),
    )

context_cols = st.columns([1, 1, 1])
with context_cols[0]:
    render_mini_card("Corridas entrenamiento", format_number(summary_row["total_runs"]))
with context_cols[1]:
    render_mini_card("Promedio eje X entrenamiento", format_number(summary_row["avg_x_pos"]))
with context_cols[2]:
    render_mini_card("Episodios historicos", format_number(summary_row["total_episodes"]))

if best_eval is None:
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

overview_tab, learning_tab, comparison_tab, live_tab = st.tabs(
    [
        "Resumen Ejecutivo",
        "Aprendizaje Consolidado",
        "Comparacion DQN vs FSM",
        "Modo Demo",
    ]
)

with overview_tab:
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
    if metrics.empty:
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
            styled_line_chart(metrics, "reward_ma", "Reward MA100", "#f59e0b")
        with top_cols[1]:
            st.subheader("Completitud - media movil 100")
            st.markdown(
                "<div class='section-copy'>Porcentaje de exito reciente. "
                "Un valor de 80 equivale a 80% de episodios exitosos en la ventana.</div>",
                unsafe_allow_html=True,
            )
            styled_line_chart(metrics, "completion_rate_pct_ma", "Completitud MA100 (%)", "#38bdf8")

        if selected_agent == "DQN":
            st.subheader("Optimizacion del modelo")
            opt_cols = st.columns([1, 1])
            with opt_cols[0]:
                styled_line_chart(metrics, "loss_ma", "Loss MA100", "#f43f5e")
                st.caption("Loss suavizado: estabilidad del ajuste de la red.")
            with opt_cols[1]:
                styled_line_chart(metrics, "epsilon", "Epsilon", "#38bdf8")
                st.caption("Epsilon sin suavizado severo: exploracion hacia explotacion.")
        else:
            st.info(
                "El agente FSM no entrena una red neuronal; por eso no existen "
                "loss ni epsilon. Esta ausencia es parte de la comparacion: reglas "
                "fijas versus aprendizaje adaptativo."
            )

with comparison_tab:
    st.subheader(f"Comparacion ejecutiva DQN vs FSM en {world_name}")
    st.info(
        "DQN optimiza su politica mediante experimentacion y Deep Learning, "
        "logrando superar obstaculos complejos. FSM opera mediante reglas rigidas "
        "(If-Else), por lo que no aprende ni adapta su estrategia ante variaciones "
        "topograficas, estancandose estructuralmente."
    )

    if benchmark.empty:
        st.info("No hay datos suficientes para construir el benchmark comparativo.")
    else:
        st.markdown(
            "<div class='section-copy'>La comparacion usa el mejor resultado formal "
            "disponible para DQN y el resumen historico del baseline "
            "FSM. Se evita comparar ambos como series temporales porque FSM no tiene "
            "proceso de aprendizaje.</div>",
            unsafe_allow_html=True,
        )

        bar_cols = st.columns(3)
        for index, row in benchmark.iterrows():
            chart_data = pd.DataFrame(
                {
                    "Agente": ["DQN", "FSM"],
                    "Valor": [row["DQN"], row["FSM"]],
                }
            ).set_index("Agente")
            with bar_cols[index]:
                st.subheader(row["KPI"])
                styled_bar_chart(chart_data)
                st.caption(
                    f"DQN: {row['Fuente DQN']} | FSM: {row['Fuente FSM']}"
                )

        if benchmark_notes:
            for note in benchmark_notes:
                st.warning(note)

        st.subheader("Tabla de benchmark")
        st.dataframe(benchmark, width="stretch", hide_index=True)

with live_tab:
    st.subheader("Modo Demo")
    st.markdown(
        """
        <div class="section-copy">
        Simulacion de monitoreo operacional sobre la serie suavizada. Permite
        recorrer episodios historicos como si fueran una transmision en vivo.
        </div>
        """,
        unsafe_allow_html=True,
    )
    demo_checkpoint = (
        resolve_checkpoint_path(best_eval["checkpoint_path"])
        if best_eval is not None
        else None
    )
    demo_available = (
        selected_agent == "DQN"
        and best_eval is not None
        and demo_checkpoint is not None
        and demo_checkpoint.exists()
        and PLAY_SCRIPT.exists()
    )
    if st.button(
        "Ejecutar Mejor Agente en Vivo (Inferencia)",
        disabled=not demo_available,
        type="primary",
    ):
        try:
            pid = launch_inference(demo_checkpoint, selected_env)
            st.success(
                f"Inferencia lanzada en proceso {pid}. "
                "La ventana del juego deberia abrirse aparte."
            )
        except Exception as exc:
            st.error(f"No se pudo ejecutar la inferencia: {exc}")

    if not demo_available:
        if selected_agent != "DQN":
            st.info("La demo en vivo usa checkpoints .pth, disponibles para DQN.")
        elif best_eval is None:
            st.info("No hay evaluacion formal con checkpoint para esta seleccion.")
        elif demo_checkpoint is None or not demo_checkpoint.exists():
            st.warning("El checkpoint seleccionado no existe en disco.")
        elif not PLAY_SCRIPT.exists():
            st.warning("No se encontro play.py para ejecutar la inferencia.")

    if metrics.empty:
        st.info("No hay metricas suficientes para activar el modo demo.")
    else:
        min_episode = int(metrics["episode"].min())
        max_episode = int(metrics["episode"].max())
        current_episode = st.slider(
            "Episodio consolidado",
            min_value=min_episode,
            max_value=max_episode,
            value=max_episode,
        )
        window_size = st.slider("Ventana visible", 25, 750, 150, step=25)
        live_window = metrics[
            metrics["episode"].between(
                max(min_episode, current_episode - window_size),
                current_episode,
            )
        ]
        current_row = metrics[metrics["episode"] <= current_episode].tail(1)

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

if audit_mode:
    st.divider()
    st.subheader("Modo auditoria: desglose por corrida")
    st.markdown(
        "<div class='audit-note'>Vista secundaria para revisar trazabilidad por "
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
    st.dataframe(audit_data, width="stretch", hide_index=True)
