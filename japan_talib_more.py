"""残った 3 つの型のうち 2 つを、TA-Lib の対応する関数でも測る（第10章）。TA-Lib が要る。"""
import numpy as np
import pandas as pd
import talib
import candles as C, japan as J, stocks as K, measure as M

MORE = {"明けの十字星": ("CDLMORNINGDOJISTAR", 1), "下放れタスキ": ("CDLTASUKIGAP", -1)}

if __name__ == "__main__":
    x = J.load(); ok = J.eligible(x); mine = J.signals(x, ok); r = J.returns(x, 5); E = ok & ~np.isnan(r)
    t = J.Tester(r, E, J.minus_day(r, E)); names = list(C.SAYS_ALL); rows = []
    for p, (f, sign) in MORE.items():
        raw = np.zeros(ok.shape, bool)
        for i in np.flatnonzero(ok.any(1)):
            has = ~np.isnan(x["close"][i])
            raw[i, has] = getattr(talib, f)(*[x[k][i][has].astype(float) for k in ("open", "high", "low", "close")]) * sign > 0
        A = raw & E
        a = t(A)
        rows.append(dict(pattern=p, func=f, count=a["count"], diff=a["diff"], half=1.96 * a["se"], both=int((A & mine[names.index(p)]).sum())))
    d = pd.DataFrame(rows); d.to_csv(J.OUT / "japan_talib_more.csv", index=False); print(d.round(3))
