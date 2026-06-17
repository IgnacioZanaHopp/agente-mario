import csv

import pytest

import database
import ingest_history


def test_init_db_creates_catalogs_and_enforces_integrity(tmp_path):
    db_path = tmp_path / "mario_analytics.db"

    database.init_db(db_path)

    with database.get_connection(db_path) as connection:
        assert connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        agents = {
            row["id_agent"]
            for row in connection.execute("SELECT id_agent FROM agents")
        }
        environments = {
            row["id_env"]
            for row in connection.execute("SELECT id_env FROM environments")
        }

    assert agents == {"DQN", "FSM"}
    assert environments == {"SuperMarioBros-1-1-v0", "SuperMarioBros-1-2-v0"}


def test_insert_run_and_episode_metric_round_trip(tmp_path):
    db_path = tmp_path / "mario_analytics.db"

    run_id = database.insert_run(
        id_agent="DQN",
        id_env="SuperMarioBros-1-1-v0",
        seed=42,
        episodes=1,
        source_file="results/example.csv",
        db_path=db_path,
    )
    metric_id = database.insert_episode_metric(
        run_id,
        episode=1,
        steps=120,
        reward=12.5,
        max_x_pos=898,
        completed=True,
        epsilon=0.05,
        loss=0.01,
        duration_seconds=2.5,
        db_path=db_path,
    )

    with database.get_connection(db_path) as connection:
        row = connection.execute(
            """
            SELECT r.seed, m.reward, m.max_x_pos, m.completed
            FROM runs r
            JOIN episode_metrics m ON m.id_run = r.id_run
            WHERE m.id_metric = ?
            """,
            (metric_id,),
        ).fetchone()

    assert row["seed"] == 42
    assert row["reward"] == 12.5
    assert row["max_x_pos"] == 898
    assert row["completed"] == 1


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ({"completed": "1"}, 1),
        ({"completion_rate": "0.0"}, 0),
        ({"completion_rate": "0.68"}, 1),
        ({}, 0),
    ],
)
def test_parse_completed_accepts_training_and_baseline_columns(row, expected):
    assert ingest_history.parse_completed(row) == expected


def test_import_csv_preserves_source_file_and_episode_metrics(tmp_path, monkeypatch):
    results_dir = tmp_path / "results" / "mundo_1_2" / "1-2" / "seed42"
    results_dir.mkdir(parents=True)
    csv_path = results_dir / "dqn_seed42_episodes2.csv"
    db_path = tmp_path / "mario_analytics.db"

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["episode", "steps", "reward", "max_x_pos", "completed"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "episode": 1,
                "steps": 10,
                "reward": 1.5,
                "max_x_pos": 120,
                "completed": 0,
            }
        )
        writer.writerow(
            {
                "episode": 2,
                "steps": 20,
                "reward": 30.0,
                "max_x_pos": 3161,
                "completed": 1,
            }
        )

    monkeypatch.chdir(tmp_path)

    imported, skipped = ingest_history.import_csv(csv_path, db_path)

    assert (imported, skipped) == (2, 0)
    with database.get_connection(db_path) as connection:
        run = connection.execute("SELECT * FROM runs").fetchone()
        total_completed = connection.execute(
            "SELECT SUM(completed) FROM episode_metrics"
        ).fetchone()[0]

    assert run["id_agent"] == "DQN"
    assert run["id_env"] == "SuperMarioBros-1-2-v0"
    assert run["source_file"].endswith("dqn_seed42_episodes2.csv")
    assert total_completed == 1
