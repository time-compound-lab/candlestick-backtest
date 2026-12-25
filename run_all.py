"""全部の型を、全部の市場・日数で測り、results/ に表を書く。"""
from pathlib import Path
import numpy as np
import pandas as pd
import candles, data, measure as M

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)


def table(df):
    sig = candles.all_patterns(df)
    rows = [dict(pattern=p, says=candles.SAYS_ALL[p], **M.measure(df, sig[p], n)) for p in sig for n in M.HORIZONS]
    return pd.DataFrame(rows)


def family(df, n, least=10):
    """同じずらし幅を全部の型に当てたとき、いちばん極端な型の z が偶然どこまで行くか。"""
    sig, ok = candles.all_patterns(df), M.usable(df)
    r = M.forward(df, n).to_numpy()[ok]
    Z = []
    for p in sig:
        s = sig[p].to_numpy()[ok]
        if s.sum() >= least:
            f = M.shifts(s, r) - r.mean()
            Z.append(np.abs(f / f[1:].std()))
    return np.max(Z, axis=0)


if __name__ == "__main__":
    for m in ("nikkei", "sp500", "spy"):
        df = data.load(m)
        t = table(df)
        t.to_csv(OUT / f"{m}.csv", index=False)
        print("\n==", m, df.index[0].date(), df.index[-1].date(), len(df))
        for n in M.HORIZONS:
            z = family(df, n)
            print("n", n, "base", t[t.n == n].base.max().round(4), "basewin", t[t.n == n].base_win.max().round(2),
                  "max|z| real %.2f  95%%点 %.2f  p %.3f" % (z[0], np.quantile(z[1:], .95), (z[1:] >= z[0]).mean()))
        w = t.pivot(index="pattern", columns="n", values=["diff", "p"]).round(3)
        w.columns = [f"{a}{b}" for a, b in w.columns]
        w.insert(0, "count", t[t.n == 5].set_index("pattern")["count"])
        w.insert(1, "win5", t[t.n == 5].set_index("pattern")["win"].round(1))
        w.insert(0, "says", pd.Series(candles.SAYS_ALL))
        print(w.loc[list(candles.SAYS_ALL)].to_string())
        print("p<.05:", (t.p < .05).sum(), "of", (t["count"] >= 10).sum(), "| right dir", ((t.p < .05) & (t["diff"] * t.says > 0)).sum())
