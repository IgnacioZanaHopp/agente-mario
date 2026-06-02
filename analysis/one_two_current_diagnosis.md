# Diagnostico actual de World 1-2

- CSV fuente: `results_v18_rebuild_v14_25k\1-2\seed42\20260526_210009\dqn_seed42_episodes25000.csv`
- Generado UTC: `2026-05-27T06:13:41.901367+00:00`
- Ultimo episodio registrado: 8881
- Best x ever seen: 511 (episodio 28; 8853 episodios desde entonces)
- Epsilon actual: 0.4376
- Fase actual de curriculum: 1
- Estado de progreso: `stagnating_near_early_1_2`

## Ventanas moviles

| ventana | avg_max_x | completion | filas |
| --- | ---: | ---: | ---: |
| last 100 | 414.950 | 0.000000 | 100 |
| last 500 | 410.614 | 0.000000 | 500 |
| last 1000 | 412.164 | 0.000000 | 1000 |

## Cruces de umbral

| umbral | episodios >= umbral | proporcion |
| --- | ---: | ---: |
| x >= 500 | 3601 | 0.405472 |
| x >= 700 | 0 | 0.000000 |
| x >= 900 | 0 | 0.000000 |
| x >= 1200 | 0 | 0.000000 |

## Posiciones de muerte

- Muertes con posicion registrada: 3057
- Buckets: 1-499:3057
- Top posiciones exactas: 482:379; 192:129; 188:123; 189:122; 187:120; 182:118; 191:116; 190:115; 181:112; 180:109

## Curriculum

- Conteo por fase: 1:8881
- Rangos por fase: phase1:1-8881

## Tendencia

- avg_max_x last100 vs previous100 delta: 14.770
- avg_max_x last500 vs previous500 delta: -3.100
- Ultimo avg_x_delta_recent_steps: 0.493
