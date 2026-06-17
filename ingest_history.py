"""
Retroactive CSV ingestion for Mario AI historical metrics.

Imports DQN and FSM episode-level CSV files into mario_analytics.db while
preserving one SQLite run per source CSV file.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

import database


DEFAULT_RESULTS_DIR = Path("results")
CSV_NAME_PATTERN = re.compile(
    r"^(?P<agent>dqn|fsm)_seed(?P<seed>none|-?\d+)_episodes(?P<episodes>\d+)\.csv$",
    re.IGNORECASE,
)
BATCH_SIZE = 1000


def parse_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return int(float(text))


def parse_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return float(text)


def parse_completed(row: dict[str, str]) -> int:
    for column in ("completed", "completion_rate", "completed_rate", "flag_get"):
        if column in row:
            value = parse_float(row.get(column))
            return int(bool(value and value > 0.0))
    return 0


def first_present(row: dict[str, str], columns: Iterable[str]) -> Optional[str]:
    for column in columns:
        if column in row and str(row[column]).strip() != "":
            return row[column]
    return None


def relative_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def infer_env_id(path: Path, agent_id: str, manifest: dict[str, Any]) -> str:
    env_name = manifest.get("env_name")
    if env_name:
        return str(env_name)

    parts = {part.lower() for part in path.parts}
    path_text = str(path).lower()
    if "mundo_1_1" in parts or "1-1" in parts or "mundo_1_1" in path_text:
        return "SuperMarioBros-1-1-v0"
    if "mundo_1_2" in parts or "1-2" in parts or "mundo_1_2" in path_text:
        return "SuperMarioBros-1-2-v0"

    # The standalone fsm_agent.py baseline in this repository targets 1-2.
    if agent_id == "FSM":
        return "SuperMarioBros-1-2-v0"

    return "SuperMarioBros-1-1-v0"


def find_manifest(csv_path: Path) -> dict[str, Any]:
    manifest_path = csv_path.with_name("manifest.json")
    if not manifest_path.exists():
        return {}

    try:
        with manifest_path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[WARN] No se pudo leer manifest {manifest_path}: {exc}")
        return {}


def discover_history_csvs(results_dir: Path) -> list[Path]:
    if not results_dir.exists():
        return []

    csv_paths = []
    for path in results_dir.rglob("*.csv"):
        if path.name.endswith("_eval.csv"):
            continue
        if CSV_NAME_PATTERN.match(path.name):
            csv_paths.append(path)
    return sorted(csv_paths)


def existing_run_id(connection: sqlite3.Connection, source_file: str) -> Optional[int]:
    row = connection.execute(
        "SELECT id_run FROM runs WHERE source_file = ?",
        (source_file,),
    ).fetchone()
    return int(row["id_run"]) if row else None


def build_run_metadata(csv_path: Path, agent_id: str, seed: Optional[int],
                       episodes: int) -> dict[str, Any]:
    manifest = find_manifest(csv_path)
    env_id = infer_env_id(csv_path, agent_id, manifest)

    return {
        "id_agent": agent_id,
        "id_env": env_id,
        "seed": manifest.get("seed", seed),
        "date_started": manifest.get("start_time"),
        "training_version": manifest.get("training_version"),
        "run_name": manifest.get("run_name") or manifest.get("world_name"),
        "episodes": manifest.get("episodes", episodes),
        "notes": "Importacion retroactiva desde CSV historico.",
    }


def row_to_metric(row: dict[str, str]) -> Optional[tuple[Any, ...]]:
    episode = parse_int(first_present(row, ("episode",)))
    steps = parse_int(first_present(row, ("steps", "step", "episode_duration")))
    if episode is None or steps is None:
        return None

    reward = parse_float(first_present(row, ("reward", "shaped_reward", "raw_reward")))
    max_x_pos = parse_int(first_present(row, ("max_x_pos", "max_x", "x_pos")))
    epsilon = parse_float(first_present(row, ("epsilon",)))
    loss = parse_float(first_present(row, ("loss",)))
    completed = parse_completed(row)
    duration_seconds = parse_float(
        first_present(row, ("episode_duration_seconds", "duration_seconds", "duration"))
    )

    return (
        episode,
        steps,
        reward,
        max_x_pos,
        epsilon,
        loss,
        completed,
        duration_seconds,
    )


def insert_metrics_batch(connection: sqlite3.Connection, id_run: int,
                         batch: list[tuple[Any, ...]]) -> int:
    rows = [(id_run, *metric) for metric in batch]
    connection.executemany(
        """
        INSERT OR IGNORE INTO episode_metrics (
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
        rows,
    )
    return len(rows)


def import_csv(csv_path: Path, db_path: Path) -> tuple[int, int]:
    match = CSV_NAME_PATTERN.match(csv_path.name)
    if not match:
        print(f"[SKIP] Nombre no reconocido: {csv_path}")
        return 0, 0

    agent_id = match.group("agent").upper()
    seed_text = match.group("seed")
    seed = None if seed_text.lower() == "none" else int(seed_text)
    episodes = int(match.group("episodes"))
    source_file = relative_path(csv_path)

    database.init_db(db_path)
    with database.db_session(db_path) as connection:
        previous_run = existing_run_id(connection, source_file)
        if previous_run is not None:
            count = connection.execute(
                "SELECT COUNT(*) AS total FROM episode_metrics WHERE id_run = ?",
                (previous_run,),
            ).fetchone()["total"]
            print(f"[SKIP] {source_file} ya importado en run {previous_run}: {count} filas")
            return 0, 0

        metadata = build_run_metadata(csv_path, agent_id, seed, episodes)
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
                metadata["id_agent"],
                metadata["id_env"],
                metadata["seed"],
                metadata["date_started"] or utc_now_iso(),
                metadata["training_version"],
                metadata["run_name"],
                metadata["episodes"],
                source_file,
                metadata["notes"],
            ),
        )
        id_run = int(cursor.lastrowid)

        imported = 0
        skipped = 0
        batch: list[tuple[Any, ...]] = []
        with csv_path.open("r", newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)
            for row in reader:
                try:
                    metric = row_to_metric(row)
                except (TypeError, ValueError) as exc:
                    skipped += 1
                    if skipped <= 5:
                        print(f"[WARN] Fila invalida en {source_file}: {exc}")
                    continue

                if metric is None:
                    skipped += 1
                    continue

                batch.append(metric)
                if len(batch) >= BATCH_SIZE:
                    imported += insert_metrics_batch(connection, id_run, batch)
                    batch.clear()

            if batch:
                imported += insert_metrics_batch(connection, id_run, batch)

        print(
            f"[OK] {source_file} -> run {id_run} "
            f"({metadata['id_agent']}, {metadata['id_env']}): "
            f"{imported} filas importadas, {skipped} omitidas"
        )
        return imported, skipped


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Importar CSVs historicos DQN/FSM a mario_analytics.db"
    )
    parser.add_argument("--db", type=Path, default=database.DEFAULT_DB_PATH)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args()

    csv_paths = discover_history_csvs(args.results_dir)
    print(f"CSVs historicos encontrados: {len(csv_paths)}")

    total_imported = 0
    total_skipped_rows = 0
    for csv_path in csv_paths:
        try:
            imported, skipped = import_csv(csv_path, args.db)
            total_imported += imported
            total_skipped_rows += skipped
        except Exception as exc:
            print(f"[ERROR] No se pudo importar {csv_path}: {exc}")

    print("Importacion finalizada.")
    print(f"Filas importadas: {total_imported}")
    print(f"Filas omitidas: {total_skipped_rows}")


if __name__ == "__main__":
    main()
