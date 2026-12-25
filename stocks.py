"""米国の個別株をまとめて測り、出る回数を増やす。

比べる相手は「同じ日に、ほかの銘柄を買った場合」。
同じ日にたくさんの銘柄で型が出る（束になる）ので、銘柄の並びはそのままにして、日付だけを全銘柄そろえてずらす。
"""
from pathlib import Path
import numpy as np
import pandas as pd
import candles as C, data, measure as M

OUT = Path(__file__).resolve().parent / "results"


def panel():
    a = pd.read_csv(data.HERE / "us_stocks_2013_2018.csv", parse_dates=["date"]).dropna()
    days = pd.DatetimeIndex(sorted(a.date.unique()))
    keep = {}
    for name, g in a.groupby("Name"):
        g = g.set_index("date")[["open", "high", "low", "close"]]
        if len(g) == len(days):                       # 期間中ずっと値段のある銘柄だけ
            keep[name] = g
    return days, keep


def excess(keep, n):
    """（銘柄×日）の表：買った損益そのものと、その日の全銘柄の平均を引いたもの"""
    raw = np.array([M.forward(g, n).to_numpy()[M.usable(g)] for g in keep.values()])
    return raw, raw - raw.mean(axis=0)


def stat(S, raw, R):
    """S は（銘柄×日）の印。日付を輪にして、全銘柄いっしょにずらす。"""
    k = int(S.sum())
    if k == 0:
        return dict(count=0)
    f = np.fft.irfft((np.fft.rfft(R, axis=1) * np.conj(np.fft.rfft(S.astype(float), axis=1))).sum(axis=0), R.shape[1]) / k
    f = M.far(f)
    return dict(count=k, days=int(S.any(axis=0).sum()), diff=f[0], se=f[1:].std(), z=f[0] / f[1:].std(),
                p=(np.abs(f[1:]) >= abs(f[0]) - 1e-12).mean(), win=(raw[S] > 0).mean() * 100, base_win=(raw > 0).mean() * 100)


if __name__ == "__main__":
    days, keep = panel()
    print(len(keep), "銘柄", len(days), "日", days[0].date(), days[-1].date())
    sig = {k: C.all_patterns(g) for k, g in keep.items()}
    rows = []
    for n in M.HORIZONS:
        raw, R = excess(keep, n)
        for p in C.SAYS_ALL:
            S = np.array([sig[k][p].to_numpy()[M.usable(keep[k])] for k in keep])
            rows.append(dict(pattern=p, says=C.SAYS_ALL[p], n=n, **stat(S, raw, R)))
        print(n, raw.shape)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "stocks.csv", index=False)
    w = t[t.n == 5].set_index("pattern").drop(columns=["n"])
    for n in (1, 10, 20):
        w[f"d{n}"] = t[t.n == n].set_index("pattern")["diff"]
        w[f"p{n}"] = t[t.n == n].set_index("pattern").p
    print(w.round(3).to_string())
