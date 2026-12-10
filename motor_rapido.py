"""
Motor rapido del modelo BUF vs KC (misma logica que josh_allen_brain.py,
pero con tablas precalculadas para poder simular miles de partidos).

Dos modos de partido:
  modo="base"     -> reglas actuales del modelo de AnyLogic (sin despejes).
  modo="ajustado" -> agrega despejes, goles de campo con probabilidad,
                     posicion de campo tras turnover/despeje y fin de juego
                     cuando se acaba el reloj.
"""
import os
import random
from collections import Counter
from functools import lru_cache
import polars as pl

RUTA_PBP = os.environ.get(
    "RUTA_PBP", r"C:\AnyLogic_Libs\ProyectoFutbol\play_by_play_2023.parquet"
)
DURACION = 3600  # segundos de un partido completo

RAW = pl.read_parquet(RUTA_PBP)

_df = RAW.filter(
    (pl.col("season_type") == "REG")
    & (pl.col("play_type").is_in(["pass", "run"]))
    & (pl.col("down").is_not_null())
    & ((pl.col("posteam").is_in(["BUF", "KC"])) | (pl.col("defteam").is_in(["BUF", "KC"])))
).select([
    "posteam", "defteam", "down", "ydstogo", "qtr",
    "score_differential", "play_type", "yards_gained",
    "interception", "fumble_lost",
])

# (posteam, defteam, down, ydstogo, qtr, score_diff, play_type, yardas, turnover)
ROWS = [
    (p, d, int(dn), int(yd or 0), q, sd, pt, int(y or 0), 1 if (i == 1 or f == 1) else 0)
    for p, d, dn, yd, q, sd, pt, y, i, f in _df.rows()
]

# ---------------------------------------------------------------------------
# Datos para el modo ajustado (toda la liga, temporada regular 2023)
# Si el parquet no trae las columnas, se usan valores de respaldo.
# ---------------------------------------------------------------------------
_cols = set(RAW.columns)

# Despejes: yardas netas = distancia del despeje - yardas de regreso
_PUNT_NET = []
if {"play_type", "kick_distance", "return_yards"} <= _cols:
    _pt = RAW.filter(
        (pl.col("season_type") == "REG")
        & (pl.col("play_type") == "punt")
        & pl.col("kick_distance").is_not_null()
    ).select(["kick_distance", "return_yards"]).rows()
    _PUNT_NET = [max(0, min(75, int(kd - (ry or 0)))) for kd, ry in _pt]
if not _PUNT_NET:
    _PUNT_NET = [35, 38, 40, 42, 44, 46, 48]   # respaldo (~42 yardas netas)

# Goles de campo: tasa de acierto por rango de distancia
_FG_RATE = {}
if {"play_type", "kick_distance", "field_goal_result"} <= _cols:
    _fg = RAW.filter(
        (pl.col("season_type") == "REG")
        & (pl.col("play_type") == "field_goal")
        & pl.col("kick_distance").is_not_null()
    ).select(["kick_distance", "field_goal_result"]).rows()

    def _b(d):
        return 0 if d < 30 else (1 if d < 40 else (2 if d < 50 else 3))

    _acc = {}
    for kd, res in _fg:
        m, n = _acc.get(_b(kd), (0, 0))
        _acc[_b(kd)] = (m + (1 if res == "made" else 0), n + 1)
    _FG_RATE = {k: m / n for k, (m, n) in _acc.items() if n >= 10}


def _p_fg(dist):
    """Probabilidad de acertar un gol de campo de 'dist' yardas."""
    b = 0 if dist < 30 else (1 if dist < 40 else (2 if dist < 50 else 3))
    if b in _FG_RATE:
        return _FG_RATE[b]
    return max(0.3, min(0.99, 0.97 - 0.0105 * (dist - 20)))   # respaldo


def marcador_real():
    """Marcador oficial del partido BUF-KC de temporada regular 2023, leido del parquet."""
    g = RAW.filter(
        (pl.col("season_type") == "REG")
        & (
            ((pl.col("home_team") == "BUF") & (pl.col("away_team") == "KC"))
            | ((pl.col("home_team") == "KC") & (pl.col("away_team") == "BUF"))
        )
    ).select(["game_id", "home_team", "away_team", "home_score", "away_score"]).unique().to_dicts()[0]
    pts = {g["home_team"]: int(g["home_score"]), g["away_team"]: int(g["away_score"])}
    return pts["BUF"], pts["KC"], g["game_id"]


def _bucket(y):
    return 0 if y <= 3 else (1 if y <= 7 else 2)


def _en_bucket(rows, b):
    sub = [r for r in rows if _bucket(r[3]) == b]
    return sub if sub else rows


@lru_cache(maxsize=None)
def _pool_decision(of, down, b, perd):
    sub = [r for r in ROWS if r[0] == of and r[2] == down] or [r for r in ROWS if r[0] == of]
    if perd:
        q4 = [r for r in sub if r[4] == 4 and r[5] is not None and r[5] < 0]
        if q4:
            sub = q4
    return _en_bucket(sub, b)


@lru_cache(maxsize=None)
def _pool_resultado(of, df, lado, down, tipo, b, perd):
    if lado == 0:
        base = [r for r in ROWS if r[0] == of and r[2] == down and r[6] == tipo]
    else:
        base = [r for r in ROWS if r[1] == df and r[2] == down and r[6] == tipo]
    if base:
        return _en_bucket(base, b)
    return _pool_decision(of, down, b, perd)


def _jugada(of, df, down, ypp, perd):
    """Devuelve (yardas, turnover, segundos). Igual que simular_enfrentamiento."""
    b = _bucket(ypp)
    tipo = random.choice(_pool_decision(of, down, b, perd))[6]
    lado = 0 if random.random() < 0.5 else 1
    r = random.choice(_pool_resultado(of, df, lado, down, tipo, b, perd))
    yardas, to = r[7], r[8]
    if tipo == "pass" and yardas == 0 and to == 0:
        seg = random.randint(5, 8)
    else:
        seg = random.randint(15, 25) if perd else random.randint(24, 36)
    return yardas, to, seg


def _seg_normal(perd):
    return random.randint(15, 25) if perd else random.randint(24, 36)


def _juego_base(pb, pk, pos, t, ytd, down, ypp):
    """Reglas actuales del modelo de AnyLogic."""
    pts = {"BUF": pb, "KC": pk}
    while t > 0:
        rival = "KC" if pos == "BUF" else "BUF"
        turnover = False
        anotado = False
        while True:  # una serie (igual que AnyLogic: termina la serie aunque se acabe el reloj)
            perd = pts[pos] < pts[rival]
            y, to, s = _jugada(pos, rival, down, ypp, perd)
            t -= s
            ytd -= y
            ypp -= y
            if to:
                turnover = True
                break
            if ytd <= 0:
                pts[pos] += 7
                anotado = True
                break
            if ypp <= 0:
                down, ypp = 1, min(10, ytd)
                continue
            down += 1
            if down > 4:
                break
        if not anotado and not turnover and ytd <= 35:
            pts[pos] += 3
        pos = rival
        ytd, down, ypp = 75, 1, 10
    return pts["BUF"], pts["KC"]


def _juego_ajustado(pb, pk, pos, t, ytd, down, ypp):
    """Modelo ajustado: despejes, goles de campo, posicion de campo, fin del reloj."""
    pts = {"BUF": pb, "KC": pk}
    while t > 0:
        rival = "KC" if pos == "BUF" else "BUF"
        sig = 75   # yardas al gol con las que empezara el rival
        while t > 0:
            perd = pts[pos] < pts[rival]
            if down == 4:
                tarde = perd and t < 300
                if ytd <= 3 and ypp <= 2:
                    dec = "go"
                elif ytd <= 35:
                    dec = "go" if (tarde and pts[rival] - pts[pos] > 3) else "fg"
                else:
                    dec = "go" if tarde else "punt"
                if dec == "fg":
                    t -= _seg_normal(perd)
                    if random.random() < _p_fg(ytd + 17):
                        pts[pos] += 3
                        sig = 75
                    else:
                        sig = min(99, max(1, 100 - (ytd + 7)))
                    break
                if dec == "punt":
                    t -= _seg_normal(perd)
                    nuevo = ytd - random.choice(_PUNT_NET)
                    sig = 80 if nuevo <= 0 else min(99, 100 - nuevo)
                    break
            y, to, s = _jugada(pos, rival, down, ypp, perd)
            t -= s
            ytd -= y
            ypp -= y
            ytd = min(ytd, 99)
            if to:
                sig = min(99, max(1, 100 - ytd))
                break
            if ytd <= 0:
                pts[pos] += 7
                sig = 75
                break
            if ypp <= 0:
                down, ypp = 1, min(10, ytd)
                continue
            down += 1
            if down > 4:   # fallo yendo por el 4th down
                sig = min(99, max(1, 100 - ytd))
                break
        pos = rival
        ytd, down, ypp = sig, 1, min(10, sig)
    return pts["BUF"], pts["KC"]


def simular_juego(pb=0, pk=0, pos="BUF", t=DURACION, ytd=75, down=1, ypp=10, modo="base"):
    """Simula el resto de un partido. modo = 'base' o 'ajustado'."""
    if modo == "ajustado":
        return _juego_ajustado(pb, pk, pos, t, ytd, down, ypp)
    return _juego_base(pb, pk, pos, t, ytd, down, ypp)


def prob_victoria_buf(pb, pk, pos, t, n=300, modo="base"):
    """P(gana BUF) desde el estado actual (inicio de serie). Empate cuenta 0.5.
    Se llama desde AnyLogic y regresa un texto con la probabilidad (0 a 1)."""
    if t <= 0:
        return str(1.0 if pb > pk else (0.0 if pb < pk else 0.5))
    w = 0.0
    for _ in range(n):
        b, k = simular_juego(pb, pk, pos, t, modo=modo)
        w += 1.0 if b > k else (0.5 if b == k else 0.0)
    return str(round(w / n, 4))


def resumen_montecarlo(n=10000, modo="ajustado"):
    """Para AnyLogic. Regresa un texto:
       pBUF|pEmpate|pKC|marcador:pct;marcador:pct;...(top 10)|promBUF|promKC
       (probabilidades de 0 a 1, pct en porcentaje)."""
    res = [simular_juego(0, 0, "BUF", DURACION, modo=modo) for _ in range(n)]
    pb = sum(b > k for b, k in res) / n
    pe = sum(b == k for b, k in res) / n
    pk = sum(b < k for b, k in res) / n
    prom_b = sum(b for b, _ in res) / n
    prom_k = sum(k for _, k in res) / n
    top = Counter(res).most_common(10)
    marc = ";".join(f"{b}-{k}:{c / n * 100:.2f}" for (b, k), c in top)
    return f"{pb:.4f}|{pe:.4f}|{pk:.4f}|{marc}|{prom_b:.1f}|{prom_k:.1f}"


# ---------------------------------------------------------------------------
# Simulacion por lotes (para AnyLogic): las graficas se llenan en vivo
# ---------------------------------------------------------------------------
_ACUM = Counter()
_ST = {"n": 0, "wb": 0, "we": 0, "wk": 0, "sb": 0, "sk": 0}
_REAL = {}


def reiniciar():
    """Borra el acumulado de simulaciones."""
    _ACUM.clear()
    for k in _ST:
        _ST[k] = 0
    return "ok"


def lote(n=200, modo="ajustado"):
    """Simula n partidos mas y regresa el acumulado total en un texto:
       total|pBUF|pEmpate|pKC|marcador:pct;...(top 10)|promBUF|promKC|pctMarcadorReal
       (probabilidades de 0 a 1, pct en porcentaje)."""
    if not _REAL:
        b, k, _ = marcador_real()
        _REAL["m"] = (b, k)
    for _ in range(n):
        b, k = simular_juego(0, 0, "BUF", DURACION, modo=modo)
        _ACUM[(b, k)] += 1
        _ST["n"] += 1
        _ST["sb"] += b
        _ST["sk"] += k
        if b > k:
            _ST["wb"] += 1
        elif b == k:
            _ST["we"] += 1
        else:
            _ST["wk"] += 1
    N = _ST["n"]
    top = _ACUM.most_common(10)
    marc = ";".join(f"{b}-{k}:{c / N * 100:.2f}" for (b, k), c in top)
    real_pct = _ACUM.get(_REAL["m"], 0) / N * 100
    return (f"{N}|{_ST['wb'] / N:.4f}|{_ST['we'] / N:.4f}|{_ST['wk'] / N:.4f}|{marc}|"
            f"{_ST['sb'] / N:.1f}|{_ST['sk'] / N:.1f}|{real_pct:.2f}")