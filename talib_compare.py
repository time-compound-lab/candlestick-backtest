"""TA-Lib の判定と比べる（第9章）。pip install TA-Lib が要る。"""
from pathlib import Path
import pandas as pd
import talib
import candles as C, data, measure as M
from talib_map import MAP

OUT = Path(__file__).resolve().parent / "results"
rows = []
for m in ("nikkei", "sp500", "spy"):
    d = data.load(m)
    mine, ok = C.patterns(d), M.usable(d)
    v = [d[c].to_numpy() for c in ("open", "high", "low", "close")]
    for p, (f, sign) in MAP.items():
        s = pd.Series(getattr(talib, f)(*v) * sign > 0, d.index)
        a, b = M.measure(d, s, 5), M.measure(d, mine[p], 5)
        rows.append(dict(market=m, pattern=p, func=f, n_ta=a["count"], n_mine=b["count"], both=int((s & mine[p] & ok).sum()),
                         diff_ta=a.get("diff"), diff_mine=b.get("diff"), win_ta=a.get("win"), win_mine=b.get("win"), p_ta=a.get("p"), p_mine=b.get("p")))
t = pd.DataFrame(rows)
t.to_csv(OUT / "talib.csv", index=False)
print(t.round(2).to_string())
