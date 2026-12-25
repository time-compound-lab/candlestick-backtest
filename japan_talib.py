"""TA-Lib の判定を、日本の個別株にも当てる（TA-Lib が要る。先に japan.py を動かす）。"""
import numpy as np
import pandas as pd
import talib
import candles as C, japan as J
from talib_map import MAP

if __name__ == "__main__":
    x = J.load()
    ok = J.eligible(x)
    mine = J.signals(x, ok)
    r = J.returns(x, 5)
    E = ok & ~np.isnan(r)
    t = J.Tester(r, E, J.minus_day(r, E))
    names = list(C.SAYS_ALL)
    raw = {f: np.zeros(ok.shape, np.int16) for f, _ in MAP.values()}
    for i in np.flatnonzero(ok.any(1)):
        has = ~np.isnan(x["close"][i])
        v = [x[k][i][has].astype(float) for k in ("open", "high", "low", "close")]
        for f in raw:
            raw[f][i, has] = getattr(talib, f)(*v)
    rows = []
    for p, (f, sign) in MAP.items():
        A, B = (raw[f] * sign > 0) & E, mine[names.index(p)] & E
        a, b = t(A), t(B)
        rows.append(dict(pattern=p, func=f, n_ta=a["count"], n_mine=b["count"], both=int((A & B).sum()),
                         **{f"{k}_{s}": y.get(k) for k in ("diff", "se", "win", "p") for s, y in (("ta", a), ("mine", b))}))
    d = pd.DataFrame(rows)
    d.to_csv(J.OUT / "japan_talib.csv", index=False)
    print(d.round(3).to_string())
