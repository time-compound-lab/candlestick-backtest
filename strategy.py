"""型を売買に直す（第11章）。先読みのずる・手数料・持ち続けた場合と比べる。"""
from pathlib import Path
import numpy as np
import pandas as pd
import candles as C, data, measure as M

OUT = Path(__file__).resolve().parent / "results"


def three_entries(df, sig, n=5):
    """同じ型を、三つの値段で買ったことにする。"""
    out = df.close.shift(-n)
    ok = M.usable(df)
    s = sig.to_numpy() & ok
    r = {"その日の始値（未来を見ている）": out / df.open - 1, "その日の終値": out / df.close - 1, "翌日の始値": out / df.open.shift(-1) - 1}
    return {k: ((v[s].mean() - v[ok].mean()) * 100, (v[s] > 0).mean() * 100) for k, v in r.items()}


def follow(df, sig, n=5, cost=0.0):
    """買いの型が出たら翌日の始値で買い、最後の型から n 日後の終値で売る。cost は片道の割合。資産の倍率の列を返す。"""
    hold = sig.rolling(n).max().shift(1).fillna(0).to_numpy() > 0      # その日に持っているか
    o, c = df.open.to_numpy(), df.close.to_numpy()
    w, out, trades = 1.0, np.ones(len(df)), 0
    for t in range(1, len(df)):
        if hold[t]:
            if not hold[t - 1]:
                w *= c[t] / o[t] * (1 - cost)
                trades += 1
            else:
                w *= c[t] / c[t - 1]
            if t + 1 == len(df) or not hold[t + 1]:
                w *= 1 - cost
        out[t] = w
    return pd.Series(out, df.index), trades, hold.mean()


def follow_luck(df, sig, n=5, step=12):
    """型の日付を step 日きざみでずらし、同じ売買をした世界の、最後の倍率（費用なし）。"""
    s = sig.to_numpy()
    return np.array([follow(df, pd.Series(np.roll(s, k), df.index), n)[0].iloc[-1] for k in range(M.NEAR, len(s) - M.NEAR, step)])


if __name__ == "__main__":
    ent, fol, luck = [], [], []
    for m in ("nikkei", "sp500", "spy"):
        d = data.load(m)
        P = C.all_patterns(d)
        for p in ("大陽線", "陽の包み足", "カラカサ", "陰の包み足", "三山"):
            for k, (x, w) in three_entries(d, P[p]).items():
                ent.append(dict(market=m, pattern=p, entry=k, diff=x, win=w))
        yrs = (d.index[-1] - d.index[0]).days / 365.25
        buy = P[[p for p in P if C.SAYS_ALL[p] > 0]].any(axis=1)
        bh = d.close.iloc[-1] / d.close.iloc[0]
        w = follow_luck(d, buy)
        luck.append(dict(market=m, worlds=len(w), low=np.quantile(w, .025), mid=np.median(w), high=np.quantile(w, .975)))
        for cost in (0, 0.0005, 0.001):
            w, tr, frac = follow(d, buy, 5, cost)
            fol.append(dict(market=m, cost=cost * 100, times=w.iloc[-1], cagr=(w.iloc[-1] ** (1 / yrs) - 1) * 100, trades=tr, held=frac * 100,
                            bh=bh, bh_cagr=(bh ** (1 / yrs) - 1) * 100, years=yrs, dd=(w / w.cummax() - 1).min() * 100,
                            bh_dd=(d.close / d.close.cummax() - 1).min() * 100))
    d = data.load("nikkei")                                # 始値を信じられる 2002 年からも（2.4 節）
    P = C.all_patterns(d)
    buy = P[[p for p in P if C.SAYS_ALL[p] > 0]].any(axis=1).loc["2002":]
    d = d.loc["2002":]
    w = follow_luck(d, buy)
    pd.DataFrame([dict(times=follow(d, buy)[0].iloc[-1], bh=d.close.iloc[-1] / d.close.iloc[0], worlds=len(w), low=np.quantile(w, .025), mid=np.median(w), high=np.quantile(w, .975))]).to_csv(OUT / "follow_2002.csv", index=False)
    a, b = pd.DataFrame(ent), pd.DataFrame(fol)
    a.to_csv(OUT / "entries.csv", index=False)
    b.to_csv(OUT / "follow.csv", index=False)
    pd.DataFrame(luck).to_csv(OUT / "follow_luck.csv", index=False)
    print(pd.DataFrame(luck).round(2).to_string())
    print(a.round(2).to_string(), "\n", b.round(2).to_string())
