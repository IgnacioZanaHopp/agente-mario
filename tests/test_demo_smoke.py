"""
Pruebas minimas de estabilidad para la DEMOSTRACION EN VIVO (defensa).

Proposito: asegurar que el camino de datos de la demo no se rompe, sin ejecutar
entrenamientos largos ni costosos. Cubre:

  - Que la base SQLite existe o puede inicializarse.
  - Que las consultas principales del dashboard no fallan.
  - Que se pueden cargar resultados historicos (CSV de entrenamiento y de
    evaluacion formal).
  - Que los modulos principales importan sin errores.
  - Que el flujo minimo de demo no rompe el proyecto.

Las pruebas que dependen de artefactos pesados (CUDA/torch/gym) o de archivos
opcionales se omiten (skip) en vez de fallar, para que la suite sea util tanto
en la maquina de defensa como en un checkout limpio.

Ejecutar:  python -m pytest tests/test_demo_smoke.py -v
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "mario_analytics.db"
RESULTS_DIR = ROOT / "results"


# --------------------------------------------------------------------------- #
# Persistencia SQLite
# --------------------------------------------------------------------------- #
def test_database_module_can_initialize_schema(tmp_path):
    """La capa de persistencia crea el esquema y los catalogos base."""
    import database

    db_path = tmp_path / "demo.db"
    database.init_db(db_path)

    with database.get_connection(db_path) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        agents = {r["id_agent"] for r in conn.execute("SELECT id_agent FROM agents")}
        envs = {r["id_env"] for r in conn.execute("SELECT id_env FROM environments")}

    assert agents == {"DQN", "FSM"}
    assert envs == {"SuperMarioBros-1-1-v0", "SuperMarioBros-1-2-v0"}


def test_real_database_exists_and_is_consistent():
    """La base de la demo existe, pasa integrity_check y tiene metricas."""
    if not DB_PATH.exists():
        pytest.skip("mario_analytics.db no encontrada (genera datos antes de la demo).")

    conn = sqlite3.connect(DB_PATH)
    try:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        runs = conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
        metrics = conn.execute("SELECT COUNT(*) FROM episode_metrics").fetchone()[0]
    finally:
        conn.close()

    assert runs > 0, "No hay corridas registradas en SQLite."
    assert metrics > 0, "No hay metricas episodicas en SQLite."


# --------------------------------------------------------------------------- #
# Consultas que alimentan el dashboard
# --------------------------------------------------------------------------- #
def test_dashboard_core_aggregation_query_executes():
    """La agregacion ejecutiva por agente/entorno corre sin errores."""
    if not DB_PATH.exists():
        pytest.skip("mario_analytics.db no encontrada.")

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    query = """
        SELECT r.id_agent,
               e.world_name,
               COUNT(DISTINCT r.id_run)                                  AS runs,
               COUNT(em.id_metric)                                       AS episodes,
               AVG(em.reward)                                            AS avg_reward,
               MAX(em.max_x_pos)                                         AS max_x_pos,
               100.0 * SUM(em.completed) / COUNT(em.id_metric)          AS pct_completed
        FROM runs r
        JOIN environments e   ON e.id_env = r.id_env
        JOIN episode_metrics em ON em.id_run = r.id_run
        GROUP BY r.id_agent, e.world_name
    """
    try:
        rows = conn.execute(query).fetchall()
    finally:
        conn.close()

    assert rows, "La consulta agregada no devolvio filas."
    agents = {row["id_agent"] for row in rows}
    assert "DQN" in agents and "FSM" in agents


def test_dqn_outperforms_rule_based_baseline():
    """El contraste DQN vs FSM existe en los datos (DQN completa, FSM no)."""
    if not DB_PATH.exists():
        pytest.skip("mario_analytics.db no encontrada.")

    conn = sqlite3.connect(DB_PATH)
    try:
        dqn_completed = conn.execute(
            "SELECT COALESCE(SUM(em.completed), 0) "
            "FROM episode_metrics em JOIN runs r ON r.id_run = em.id_run "
            "WHERE r.id_agent = 'DQN'"
        ).fetchone()[0]
        fsm_completed = conn.execute(
            "SELECT COALESCE(SUM(em.completed), 0) "
            "FROM episode_metrics em JOIN runs r ON r.id_run = em.id_run "
            "WHERE r.id_agent = 'FSM'"
        ).fetchone()[0]
    finally:
        conn.close()

    assert dqn_completed > 0, "DQN deberia tener episodios completados."
    assert fsm_completed == 0, "La linea base FSM no deberia completar el nivel."


# --------------------------------------------------------------------------- #
# Carga de resultados historicos (CSV)
# --------------------------------------------------------------------------- #
def test_formal_evaluation_csvs_are_loadable():
    """Los CSV de evaluacion formal (KPIs principales) cargan con columnas clave."""
    pd = pytest.importorskip("pandas")
    if not RESULTS_DIR.exists():
        pytest.skip("Carpeta results/ no encontrada.")

    eval_csvs = list(RESULTS_DIR.rglob("checkpoint_evaluation*.csv"))
    if not eval_csvs:
        pytest.skip("No hay CSV de evaluacion formal todavia.")

    required = {"env_name", "completion_rate", "checkpoint_name", "max_x_pos"}
    for path in eval_csvs:
        df = pd.read_csv(path)
        assert required.issubset(df.columns), f"Faltan columnas en {path.name}"
        assert len(df) > 0, f"{path.name} esta vacio."


def test_training_result_csvs_are_loadable():
    """Al menos un CSV de entrenamiento historico carga con columnas minimas."""
    pd = pytest.importorskip("pandas")
    if not RESULTS_DIR.exists():
        pytest.skip("Carpeta results/ no encontrada.")

    training_csvs = list(RESULTS_DIR.rglob("*episodes*.csv"))
    training_csvs = [p for p in training_csvs if "evaluation" not in p.name]
    if not training_csvs:
        pytest.skip("No hay CSV de entrenamiento historico.")

    df = pd.read_csv(training_csvs[0])
    assert {"episode", "reward"}.issubset(df.columns)
    assert len(df) > 0


# --------------------------------------------------------------------------- #
# Importacion de modulos principales
# --------------------------------------------------------------------------- #
def test_lightweight_modules_import():
    """Modulos sin dependencias pesadas importan sin errores."""
    import database  # noqa: F401
    import ingest_history  # noqa: F401


def test_torch_dependent_config_imports_when_available():
    """config.py importa y expone los hiperparametros (requiere torch)."""
    pytest.importorskip("torch")
    import config

    assert config.GAMMA is not None
    assert config.BATCH_SIZE >= 1
    assert config.EPISODES >= 1


def test_gamma_and_batch_size_respect_env_overrides(monkeypatch):
    """Los nuevos overrides (DQN_GAMMA / DQN_BATCH_SIZE) se leen del entorno."""
    pytest.importorskip("torch")
    monkeypatch.setenv("DQN_GAMMA", "0.97")
    monkeypatch.setenv("DQN_BATCH_SIZE", "128")

    import importlib
    import config

    importlib.reload(config)
    try:
        assert abs(config.GAMMA - 0.97) < 1e-9
        assert config.BATCH_SIZE == 128
    finally:
        monkeypatch.delenv("DQN_GAMMA", raising=False)
        monkeypatch.delenv("DQN_BATCH_SIZE", raising=False)
        importlib.reload(config)


# --------------------------------------------------------------------------- #
# Flujo minimo de demo
# --------------------------------------------------------------------------- #
def test_recommended_demo_checkpoints_exist():
    """Los checkpoints recomendados para la defensa existen en disco."""
    candidates = [
        ROOT / "models" / "final_reported" / "mundo_1_1"
        / "mundo_1_1_seed42_total30k_eps005_68pct.pth",
        ROOT / "models" / "final_reported" / "mundo_1_2"
        / "mundo_1_2_seed123_total55k_eps005_36pct_avg2008.pth",
        ROOT / "models" / "mundo_1_1" / "1-1" / "seed123"
        / "20260526_012822" / "dqn_mario_latest.pth",
    ]
    existing = [c for c in candidates if c.exists()]
    if not existing:
        pytest.skip("No se encontraron checkpoints recomendados (verifica models/).")
    assert existing, "Ningun checkpoint recomendado de demo esta disponible."
