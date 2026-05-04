import csv
import sys
from pathlib import Path


DEFAULT_CSV_PATH = (
    Path(__file__).resolve().parent.parent
    / "results_v14"
    / "dqn_seed42_episodes25000 copy.csv"
)
REPO_ROOT = Path(__file__).resolve().parent.parent


if len(sys.argv) > 1:
    CSV_PATH = Path(sys.argv[1])
    if not CSV_PATH.is_absolute():
        CSV_PATH = REPO_ROOT / CSV_PATH
else:
    CSV_PATH = DEFAULT_CSV_PATH


def to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


with CSV_PATH.open(newline="", encoding="utf-8") as csv_file:
    rows = list(csv.DictReader(csv_file))

if not rows:
    raise SystemExit(f"El CSV esta vacio: {CSV_PATH}")

required_columns = ["completion_rate", "max_x_pos", "loss"]
missing_columns = [column for column in required_columns if column not in rows[0]]
if missing_columns:
    raise SystemExit(
        "El CSV no tiene las columnas esperadas: "
        f"{', '.join(missing_columns)}\n"
        f"Columnas disponibles: {', '.join(rows[0].keys())}"
    )

ultimos_100 = rows[-100:]


def mean(records, column):
    return sum(to_float(row[column]) for row in records) / len(records)


print("=== DIAGNOSTICO RAPIDO V14 ===")
print(f"Archivo analizado: {CSV_PATH}")
print(f"Episodios totales: {len(rows)}")
print(f"Completion Rate (ultimos 100 eps): {mean(ultimos_100, 'completion_rate') * 100:.2f}%")
print(f"Max X Promedio (ultimos 100 eps): {mean(ultimos_100, 'max_x_pos'):.2f}")
print(f"Best X Historico absoluto: {max(to_float(row['max_x_pos']) for row in rows):.0f}")
print(f"Loss Promedio (ultimos 100 eps): {mean(ultimos_100, 'loss'):.4f}")

if "mean_q" in rows[0]:
    print(f"Q-Value Promedio (ultimos 100): {mean(ultimos_100, 'mean_q'):.4f}")
if "success_ratio_in_buffer" in rows[0]:
    print(
        "Success Ratio en Buffer actual: "
        f"{mean(ultimos_100, 'success_ratio_in_buffer') * 100:.2f}%"
    )

if len(rows) >= 200:
    med_reciente = mean(ultimos_100, "max_x_pos")
    med_anterior = mean(rows[-200:-100], "max_x_pos")
    diff = med_reciente - med_anterior

    if diff > 5:
        tendencia = "CRECIENDO"
    elif abs(diff) <= 5:
        tendencia = "ESTANCADO"
    else:
        tendencia = "CAYENDO/COLAPSANDO"

    print(f"\nTendencia de avance (Max X): {tendencia} (Diff: {diff:.2f} px)")
else:
    print("\nNo hay 200 episodios para comparar tendencia reciente vs anterior.")
