"""
SQLite persistence layer for the Mario AI analytics dashboard.

The module exposes small, explicit functions that can be reused by training,
historical CSV ingestion scripts, and Streamlit dashboards.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional


DEFAULT_DB_PATH = Path("mario_analytics.db")

DEFAULT_AGENTS = (
    (
        "DQN",
        "Deep Q-Network",
        "Agente de aprendizaje por refuerzo profundo basado en PyTorch.",
    ),
    (
        "FSM",
        "Finite State Machine",
        "Agente baseline basado en reglas deterministas sin aprendizaje.",
    ),
)

DEFAULT_ENVIRONMENTS = (
    ("SuperMarioBros-1-1-v0", "Mundo 1-1"),
    ("SuperMarioBros-1-2-v0", "Mundo 1-2"),
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_connection(db_path: Path | str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


@contextmanager
def db_session(db_path: Path | str = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    connection = get_connection(db_path)
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def init_db(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Create the relational schema and seed static catalog data."""
    with db_session(db_path) as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS agents (
                id_agent TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                description TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS environments (
                id_env TEXT PRIMARY KEY,
                world_name TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS runs (
                id_run INTEGER PRIMARY KEY AUTOINCREMENT,
                id_agent TEXT NOT NULL,
                id_env TEXT NOT NULL,
                seed INTEGER,
                date_started TEXT NOT NULL,
                training_version TEXT,
                run_name TEXT,
                episodes INTEGER CHECK (episodes IS NULL OR episodes >= 0),
                source_file TEXT,
                notes TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (id_agent) REFERENCES agents (id_agent),
                FOREIGN KEY (id_env) REFERENCES environments (id_env)
            );

            CREATE TABLE IF NOT EXISTS episode_metrics (
                id_metric INTEGER PRIMARY KEY AUTOINCREMENT,
                id_run INTEGER NOT NULL,
                episode INTEGER NOT NULL CHECK (episode > 0),
                steps INTEGER NOT NULL CHECK (steps >= 0),
                reward REAL,
                max_x_pos INTEGER CHECK (max_x_pos IS NULL OR max_x_pos >= 0),
                epsilon REAL CHECK (
                    epsilon IS NULL OR (epsilon >= 0.0 AND epsilon <= 1.0)
                ),
                loss REAL CHECK (loss IS NULL OR loss >= 0.0),
                completed INTEGER NOT NULL CHECK (completed IN (0, 1)),
                duration_seconds REAL CHECK (
                    duration_seconds IS NULL OR duration_seconds >= 0.0
                ),
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (id_run) REFERENCES runs (id_run) ON DELETE CASCADE,
                UNIQUE (id_run, episode)
            );

            CREATE INDEX IF NOT EXISTS idx_runs_agent ON runs (id_agent);
            CREATE INDEX IF NOT EXISTS idx_runs_environment ON runs (id_env);
            CREATE INDEX IF NOT EXISTS idx_runs_seed ON runs (seed);
            CREATE UNIQUE INDEX IF NOT EXISTS idx_runs_source_file_unique
                ON runs (source_file)
                WHERE source_file IS NOT NULL;
            CREATE INDEX IF NOT EXISTS idx_episode_metrics_run
                ON episode_metrics (id_run);
            CREATE INDEX IF NOT EXISTS idx_episode_metrics_run_episode
                ON episode_metrics (id_run, episode);
            CREATE INDEX IF NOT EXISTS idx_episode_metrics_completed
                ON episode_metrics (completed);
            """
        )
        connection.executemany(
            """
            INSERT OR IGNORE INTO agents (id_agent, name, description)
            VALUES (?, ?, ?)
            """,
            DEFAULT_AGENTS,
        )
        connection.executemany(
            """
            INSERT OR IGNORE INTO environments (id_env, world_name)
            VALUES (?, ?)
            """,
            DEFAULT_ENVIRONMENTS,
        )


def insert_run(
    id_agent: str,
    id_env: str,
    seed: Optional[int] = None,
    date_started: Optional[str] = None,
    training_version: Optional[str] = None,
    run_name: Optional[str] = None,
    episodes: Optional[int] = None,
    source_file: Optional[str] = None,
    notes: Optional[str] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """Insert a training/evaluation run and return its generated id_run."""
    if episodes is not None and episodes < 0:
        raise ValueError("episodes must be greater than or equal to zero")

    init_db(db_path)
    with db_session(db_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO runs (
                id_agent,
                id_env,
                seed,
                date_started,
                training_version,
                run_name,
                episodes,
                source_file,
                notes
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                id_agent,
                id_env,
                seed,
                date_started or _utc_now_iso(),
                training_version,
                run_name,
                episodes,
                source_file,
                notes,
            ),
        )
        return int(cursor.lastrowid)


def insert_episode_metric(
    id_run: int,
    episode: int,
    steps: int,
    reward: Optional[float],
    max_x_pos: Optional[int],
    completed: int | bool,
    epsilon: Optional[float] = None,
    loss: Optional[float] = None,
    duration_seconds: Optional[float] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """Insert one episode telemetry row and return its generated id_metric."""
    if episode <= 0:
        raise ValueError("episode must be greater than zero")
    if steps < 0:
        raise ValueError("steps must be greater than or equal to zero")
    if max_x_pos is not None and max_x_pos < 0:
        raise ValueError("max_x_pos must be greater than or equal to zero")
    if epsilon is not None and not 0.0 <= epsilon <= 1.0:
        raise ValueError("epsilon must be between 0.0 and 1.0")
    if loss is not None and loss < 0.0:
        raise ValueError("loss must be greater than or equal to zero")
    if duration_seconds is not None and duration_seconds < 0.0:
        raise ValueError("duration_seconds must be greater than or equal to zero")

    completed_value = int(bool(completed))

    init_db(db_path)
    with db_session(db_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO episode_metrics (
                id_run,
                episode,
                steps,
                reward,
                max_x_pos,
                epsilon,
                loss,
                completed,
                duration_seconds
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                id_run,
                episode,
                steps,
                reward,
                max_x_pos,
                epsilon,
                loss,
                completed_value,
                duration_seconds,
            ),
        )
        return int(cursor.lastrowid)


if __name__ == "__main__":
    init_db()
    print(f"Base de datos inicializada en {DEFAULT_DB_PATH}")
