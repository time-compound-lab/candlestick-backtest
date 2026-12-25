"""TA-Lib の判定を、米国の個別株にも当てる（TA-Lib が要る）。"""
import numpy as np
import pandas as pd
import talib
import stocks as K, candles as C, measure as M
from talib_map import MAP

if __name__ == "__main__":
    days, keep = K.panel()
    raw, R = K.excess(keep, 5)
    sig = {k: C.patterns(g) for k, g in keep.items()}
    rows = []
    for p, (f, sign) in MAP.items():
        A, B = [], []
        for k, g in keep.items():
            ok = M.usable(g)
            v = [g[c].to_numpy() for c in ("open", "high", "low", "close")]
            A.append((getattr(talib, f)(*v) * sign > 0)[ok])
            B.append(sig[k][p].to_numpy()[ok])
        A, B = np.array(A), np.array(B)
        a, b = K.stat(A, raw, R), K.stat(B, raw, R)
        rows.append(dict(pattern=p, func=f, n_ta=a["count"], n_mine=b["count"], both=int((A & B).sum()),
                         **{f"{x}_{s}": y.get(x) for x in ("diff", "se", "win", "p") for s, y in (("ta", a), ("mine", b))}))
    t = pd.DataFrame(rows)
    t.to_csv(K.OUT / "stocks_talib.csv", index=False)
    print(t.round(3).to_string())
