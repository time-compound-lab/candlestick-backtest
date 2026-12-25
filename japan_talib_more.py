"""残った 3 つの型のうち 2 つを、TA-Lib の対応する関数でも測る（第10章）。TA-Lib が要る。

TA-Lib の明けの明星は、まん中が十字の足を除かない。十字星と重なる日を外した残りも測る。
"""
import numpy as np
import pandas as pd
import talib
import candles as C, japan as J, stocks as K, measure as M

MORE = {"明けの十字星": ("CDLMORNINGDOJISTAR", 1), "下放れタスキ": ("CDLTASUKIGAP", -1)}

if __name__ == "__main__":
    x = J.load(); ok = J.eligible(x); mine = J.signals(x, ok); r = J.returns(x, 5); E = ok & ~np.isnan(r)
    t = J.Tester(r, E, J.minus_day(r, E)); names = list(C.SAYS_ALL); rows = []

    def marks(f, sign):
        raw = np.zeros(ok.shape, bool)
        for i in np.flatnonzero(ok.any(1)):
            has = ~np.isnan(x["close"][i])
            raw[i, has] = getattr(talib, f)(*[x[k][i][has].astype(float) for k in ("open", "high", "low", "close")]) * sign > 0
        return raw & E

    def add(p, f, A, like):
        a = t(A)
        rows.append(dict(pattern=p, func=f, count=a["count"], diff=a["diff"], half=1.96 * a["se"], both=int((A & mine[names.index(like)]).sum())))

    for p, (f, sign) in MORE.items():
        add(p, f, marks(f, sign), p)
    star, doji = marks("CDLMORNINGSTAR", 1), marks("CDLMORNINGDOJISTAR", 1)
    add("明けの明星と十字星の重なり", "both", star & doji, "明けの十字星")
    add("十字星を除いた明けの明星", "CDLMORNINGSTAR", star & ~doji, "明けの明星")
    d = pd.DataFrame(rows); d.to_csv(J.OUT / "japan_talib_more.csv", index=False); print(d.round(3))
