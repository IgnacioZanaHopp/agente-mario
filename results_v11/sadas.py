from pathlib import Path

try:
    import pandas as pd
except ModuleNotFoundError as exc:
    raise SystemExit(
        "No se pudo importar pandas. Instala pandas en el entorno con el que "
        "estas ejecutando este script, por ejemplo: python -m pip install pandas"
    ) from exc


csv_path = Path(__file__).resolve().parent.parent / "results_v13" / "dqn_seed42_episodes25000 copy.csv"
df = pd.read_csv(csv_path)

required_columns = ["completion_rate", "max_x_pos", "loss"]
missing_columns = [column for column in required_columns if column not in df.columns]
if missing_columns:
    raise SystemExit(
        "El CSV no tiene las columnas esperadas: "
        f"{', '.join(missing_columns)}\n"
        f"Columnas disponibles: {', '.join(df.columns)}"
    )

ultimos_100 = df.tail(100)

print("=== DIAGNOSTICO RAPIDO V13 ===")
print(f"Archivo analizado: {csv_path}")
print(f"Episodios totales: {len(df)}")
print(f"Completion Rate (ultimos 100 eps): {ultimos_100['completion_rate'].mean() * 100:.2f}%")
print(f"Max X Promedio (ultimos 100 eps): {ultimos_100['max_x_pos'].mean():.2f}")
print(f"Best X Historico absoluto: {df['max_x_pos'].max()}")
print(f"Loss Promedio (ultimos 100 eps): {ultimos_100['loss'].mean():.4f}")

if "mean_q" in df.columns:
    print(f"Q-Value Promedio (ultimos 100): {ultimos_100['mean_q'].mean():.4f}")
if "success_ratio_in_buffer" in df.columns:
    print(
        "Success Ratio en Buffer actual: "
        f"{ultimos_100['success_ratio_in_buffer'].mean() * 100:.2f}%"
    )

if len(df) >= 200:
    med_reciente = ultimos_100["max_x_pos"].mean()
    med_anterior = df.iloc[-200:-100]["max_x_pos"].mean()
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
