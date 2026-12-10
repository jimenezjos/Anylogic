"""
Monte Carlo BUF vs KC: N partidos completos.
Genera:
  grafica_ganador.png    -> probabilidad de que gane cada equipo
  grafica_marcadores.png -> marcadores mas probables (mapa de calor + top 10)
Ejecutar:  python monte_carlo.py
Requiere:  pip install matplotlib
"""
import sys
import time
from collections import Counter
import matplotlib.pyplot as plt
import motor_rapido as mr

N = int(sys.argv[1]) if len(sys.argv) > 1 else 10000

real_buf, real_kc, game_id = mr.marcador_real()
print(f"Partido real ({game_id}): BUF {real_buf} - KC {real_kc}")

t0 = time.time()
res = [mr.simular_juego(0, 0, "BUF", mr.DURACION) for _ in range(N)]
print(f"{N} partidos simulados en {time.time() - t0:.1f} s")

buf_gana = sum(b > k for b, k in res) / N
kc_gana = sum(b < k for b, k in res) / N
empate = sum(b == k for b, k in res) / N
prom_b = sum(b for b, _ in res) / N
prom_k = sum(k for _, k in res) / N

print(f"P(gana BUF) = {buf_gana:.1%} | P(gana KC) = {kc_gana:.1%} | P(empate) = {empate:.1%}")
print(f"Promedio: BUF {prom_b:.1f} - KC {prom_k:.1f}")

conteo = Counter(res)
top = conteo.most_common(10)
print("\nMarcadores mas probables (BUF-KC):")
for (b, k), c in top:
    print(f"  {b:>2}-{k:<2}  {c / N:.2%}")
print(f"Marcador real {real_buf}-{real_kc}: {conteo.get((real_buf, real_kc), 0) / N:.2%} de las simulaciones")

# ---------- Grafica 2: quien gana ----------
fig, ax = plt.subplots(figsize=(6, 4.5))
barras = ax.bar(["Gana BUF", "Empate", "Gana KC"], [buf_gana, empate, kc_gana],
                color=["#00338D", "gray", "#E31837"])
for r_, v in zip(barras, [buf_gana, empate, kc_gana]):
    ax.text(r_.get_x() + r_.get_width() / 2, v + 0.01, f"{v:.1%}", ha="center")
ax.set_ylim(0, max(buf_gana, kc_gana, empate) + 0.12)
ax.set_ylabel("Probabilidad")
ganador_real = "BUF" if real_buf > real_kc else ("KC" if real_kc > real_buf else "empate")
ax.set_title(f"Quien gana en {N:,} partidos simulados\n(real: {ganador_real}, {real_buf}-{real_kc})")
plt.tight_layout()
plt.savefig("grafica_ganador.png", dpi=150)

# ---------- Grafica 3: marcadores ----------
mx = max(max(b for b, _ in res), max(k for _, k in res), real_buf, real_kc) + 3
grid = [[0] * (mx + 1) for _ in range(mx + 1)]  # grid[kc][buf]
for (b, k), c in conteo.items():
    grid[k][b] = c / N * 100

fig, ax = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1.2, 1]})
im = ax[0].imshow(grid, origin="lower", cmap="viridis")
ax[0].plot(real_buf, real_kc, marker="*", color="red", markersize=16, label="Marcador real")
ax[0].set_xlabel("Puntos BUF")
ax[0].set_ylabel("Puntos KC")
ax[0].set_title("Frecuencia de cada marcador (%)")
ax[0].legend(loc="upper right")
fig.colorbar(im, ax=ax[0])

etiquetas = [f"{b}-{k}" for (b, k), _ in top][::-1]
valores = [c / N * 100 for _, c in top][::-1]
ax[1].barh(etiquetas, valores, color="#555555")
ax[1].set_xlabel("% de las simulaciones")
ax[1].set_title("10 marcadores mas probables (BUF-KC)")
plt.tight_layout()
plt.savefig("grafica_marcadores.png", dpi=150)

plt.show()