"""第1章・第2章・第5章の文と表に出る、ほかのファイルが書き出さない数を計算する（先に run_all.py を動かす）。

results/text_numbers.csv に「名前,値」で書く。check_examples.py が、これを本文と照らす。
"""
from pathlib import Path
import numpy as np
import pandas as pd
import audit_data as A, candles as C, data, measure as M
from verdict import verdict

OUT = Path(__file__).resolve().parent / "results"
rows = []


def put(name, value):
    rows.append(dict(name=name, value=value))


def days_of(d, P, ok, r, p):
    """型の出た日と、5 営業日後の損益"""
    for t, v in r[P[p].to_numpy() & ok].items():
        put(f"{p} {t.year}年{t.month}月{t.day}日", round(v, 2))


def best_worlds(P, ok, wins):
    """10 回以上出た型の中で、いちばん高い勝率。先頭が本物、あとは日付をずらした世界"""
    S = [P[p].to_numpy()[ok] for p in P]
    return np.max([M.shifts(s, wins) for s in S if s.sum() >= 10], axis=0) * 100


def soldiers(d, ok, r):
    """赤三兵の条件を外す（第1章 1.5 節）"""
    o, c = d.open, d.close
    w = c > o
    three = w & w.shift(1, fill_value=False) & w.shift(2, fill_value=False) & (c > c.shift()) & (c.shift() > c.shift(2))
    inside = (o > o.shift()) & (o < c.shift()) & (o.shift() > o.shift(2)) & (o.shift() < c.shift(2))
    down = (c < c.rolling(10).mean()).shift(3, fill_value=False)
    for name, s in (("この本の決め方", three & inside & down), ("「下げのあと」を外す", three & inside),
                    ("「始値は実体の中」を外す", three & down), ("両方外す", three)):
        s = s.to_numpy() & ok
        put(f"{name} 回数", int(s.sum()))
        put(f"{name} 勝率", round((r[s] > 0).mean() * 100))


if __name__ == "__main__":
    d = data.load("nikkei")
    P, ok, r = C.all_patterns(d), M.usable(d), M.forward(d, 5)
    for p in ("赤三兵", "先詰まり", "明けの明星", "三空叩き込み"):
        days_of(d, P, ok, r, p)
    soldiers(d, ok, r)
    w = {n: best_worlds(P, ok, (M.forward(d, n).to_numpy()[ok] > 0) * 1.0) for n in M.HORIZONS}
    top = w[5][0] - 1e-9
    put("ずらした世界の数", len(w[5]) - 1)
    put("いちばん良い型が93%以上の世界", round((w[5][1:] >= top).mean() * 100, 1))
    put("日数も選んだ場合", round((np.max(list(w.values()), axis=0)[1:] >= top).mean() * 100, 1))
    put("日経平均の日数", len(d))
    put("FREDと重なった日", len(A.closes(d, "fred_nikkei_close.csv", "NIKKEI225")[0]))

    for m in ("nikkei", "sp500", "spy"):                # 始値は本当に動いているか（2.4 節）
        for q, z in (("1988", "2000"), ("2002", "2010"), ("2011", "2026")):
            x = data.load(m).loc[q:z]
            if len(x):
                put(f"open move {m} {q}-{z}", round(A.open_move(x), 1))
    for q, z in (("1988", "2000"), ("2001", "2001"), ("2002", "2026")):
        for p in P:
            put(f"cases {p} {q}-{z}", int((P[p].to_numpy() & ok)[(d.index.year >= int(q)) & (d.index.year <= int(z))].sum()))
        y = d[(d.index.year >= int(q)) & (d.index.year <= int(z))]
        w = (y.close > y.open).shift(1, fill_value=False)
        put(f"opens inside a white body {q}-{z}", round(((y.open > y.open.shift()) & (y.open < y.close.shift()))[w].mean() * 100, 1))
    v = [verdict(m.get("diff"), m["se"] if m["count"] >= 10 else None, C.SAYS[p]) for p in C.SAYS for m in [M.measure(d.loc["2002":], P[p].loc["2002":], 5)]]
    put("Nikkei from 2002: can't tell", v.count('分からない'))
    s = data.raw("sp500")
    a = s.loc["1962":"1982-04-19"]                    # 始値が 0 の最後の日まで
    put("始値0の時代の陽線の割合", round((a.close > a.open).mean() * 100, 1))
    for name, x in (("写しの時代", s.loc["1984":"2005"]), ("2008年から", s.loc["2008":])):
        q = C.patterns(x)
        put(f"{name}の包み足", int(q["陽の包み足"].sum() + q["陰の包み足"].sum()))
        put(f"{name}の日数", len(x))
    for m, x in (("指数", s), ("SPY", data.raw("spy"))):
        for day in ("2015-08-24", "2008-10-13"):
            i = x.index.get_loc(day)
            put(f"{m}の窓 {day}", round((x.open.iloc[i] / x.close.iloc[i - 1] - 1) * 100, 2))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "text_numbers.csv", index=False)
    print(t.to_string())
