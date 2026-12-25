"""偶然の幅を、別の方法で確かめる（3.3 節。先に japan.py を動かす）。

日付をずらす代わりに、1 日ごとの合計のばらつきから幅を出す。
n 日の損益は重なり合うので、近い日の合計どうしが似ていることも勘定に入れる。
"""
import numpy as np
import pandas as pd
import candles as C, japan as J


def by_day(S, R, n):
    k = S.sum()
    d = R[S].mean()
    day = np.where(S, R - d, 0).sum(0)
    v = (day ** 2).sum()
    for g in range(1, n + 1):
        v += 2 * (1 - g / (n + 1)) * (day[g:] * day[:-g]).sum()
    return d, 1.96 * np.sqrt(v) / k


if __name__ == "__main__":
    x = J.load(); ok = J.eligible(x); sig = J.signals(x, ok)
    r = J.returns(x, 5); E = ok & ~np.isnan(r); R = J.minus_day(r, E)
    old = pd.read_csv(J.OUT / "japan.csv").query("n == 5").set_index("pattern")
    rows = []
    for i, p in enumerate(C.SAYS_ALL):
        d, h = by_day(sig[i] & E, R, 5)
        rows.append(dict(pattern=p, diff=d, half_shift=1.96 * old.se[p], half_day=h, out_shift=abs(d) > 1.96 * old.se[p], out_day=abs(d) > h))
    t = pd.DataFrame(rows)
    t.to_csv(J.OUT / "japan_days.csv", index=False)
    print(t.round(3).to_string())
