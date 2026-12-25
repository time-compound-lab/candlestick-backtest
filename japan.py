"""日本の個別株をまとめて測る。python japan.py

決まり（結果を見る前に決めたもの）
・東証が開いていた日だけ（500 銘柄以上に売買があった日）を使う
・その日までの 60 営業日、毎日売買があり、売買代金のまん中が 1 億円以上の銘柄だけ（先の情報は使わない）
・終値が 1 日で 1.6 倍以上・0.6 倍以下に飛んだ所は、分割の直しもれなどの傷とみて、前後を外す
  （飛びの手前の 21 日を外すのは、先の値段を見た外し方。これで外れるのは 496 万本のうち 589 本）
・比べる相手は、同じ日に対象だった全部の銘柄
・もう一つの相手は、同じ日に、直前 10 日の値上がり率が近かった（10 組に分けた同じ組の）銘柄
"""
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd
import candles as C, data, measure as M

OUT = Path(__file__).resolve().parent / "results"
CACHE = data.HERE / "jp_panel.npz"
FIRST = "2001-01-01"
YEN = 1e8


def build():
    """CSV から（銘柄×日）の表を作って、しまっておく。"""
    d = pd.read_csv(data.HERE / "jp_stocks_1999_2024.csv", usecols=["Date", "Ticker", "Open", "High", "Low", "Close", "Volume"])
    d = d[(d.Volume > 0) & (d.Date >= FIRST)].dropna()
    n = d.groupby("Date").size()
    d = d[d.Date.isin(n.index[n >= 500])]
    t = {c: d.pivot(index="Ticker", columns="Date", values=c) for c in ("Open", "High", "Low", "Close", "Volume")}
    x = {k.lower(): v.to_numpy() for k, v in t.items()}
    np.savez(CACHE, names=t["Close"].index.to_numpy(str), days=t["Close"].columns.to_numpy(str), **x)


def load():
    if not CACHE.exists():
        build()
    z = np.load(CACHE)
    return {k: z[k] for k in z.files}


def eligible(x):
    c = pd.DataFrame(x["close"].T)
    jump = c / c.shift()
    broken = (jump > 1.6) | (jump < 0.6)
    bad = (broken.rolling(60, min_periods=1).max().fillna(0) > 0) | (broken[::-1].rolling(22, min_periods=1).max()[::-1].fillna(0) > 0)
    money = c * x["volume"].T
    ok = (money.rolling(60).median() >= YEN) & ~bad          # 60 日のうち 1 日でも欠けると NaN になり、外れる
    ok.iloc[-max(M.HORIZONS) - 1:] = False
    return ok.to_numpy().T


def one(a):
    """1 銘柄ぶんの型。売買の無かった日は飛ばして、並んだ足で判定する。"""
    o, h, l, c = a
    has = ~np.isnan(c)
    out = np.zeros((len(C.SAYS_ALL), len(c)), bool)
    g = pd.DataFrame(dict(open=o[has], high=h[has], low=l[has], close=c[has]))
    p = C.all_patterns(g)
    for i, k in enumerate(C.SAYS_ALL):
        out[i, has] = p[k].to_numpy()
    return np.packbits(out, axis=1)


def signals(x, ok):
    f = data.HERE / "jp_signals.npy"
    if f.exists():
        return np.load(f)
    use = np.flatnonzero(ok.any(axis=1))
    sig = np.zeros((len(C.SAYS_ALL), ) + ok.shape, bool)
    with Pool(8) as pool:
        for i, b in zip(use, pool.imap(one, [[x[k][i] for k in ("open", "high", "low", "close")] for i in use], 16)):
            sig[:, i] = np.unpackbits(b, axis=1, count=ok.shape[1]).astype(bool)
    sig &= ok
    np.save(f, sig)
    return sig


def returns(x, n):
    o, c = x["open"], x["close"]
    r = np.full(c.shape, np.nan)
    r[:, :-n] = (c[:, n:] / o[:, 1:c.shape[1] - n + 1] - 1) * 100
    return r


def groups(x, ok, look=10, k=10):
    """同じ日の中を、直前 look 日の値上がり率で k 組に分ける。"""
    m = np.full(ok.shape, np.nan)
    m[:, look:] = x["close"][:, look:] / x["close"][:, :-look]
    q = pd.DataFrame(np.where(ok, m, np.nan)).rank(axis=0, pct=True).to_numpy()
    return np.where(np.isnan(q), -1, np.minimum((q * k).astype(float), k - 1e-9) // 1)


def minus_day(r, E):
    R = np.where(E, r, 0.0)
    return np.where(E, r - R.sum(0) / np.maximum(E.sum(0), 1), 0.0)


def minus_group(r, E, G):
    out = np.zeros(r.shape)
    for g in range(10):
        e = E & (G == g)
        out += minus_day(r, e)
    return out


class Tester:
    """対象の日だけで、日付を全銘柄そろえてずらす。"""
    def __init__(self, r, E, R):
        self.r, self.E, self.T = r, E, r.shape[1]
        self.fR, self.fE, self.R = np.fft.rfft(R, axis=1), np.fft.rfft(E.astype(float), axis=1), R
        self.base = (r[E] > 0).mean() * 100

    def __call__(self, S):
        S = S & self.E
        k = int(S.sum())
        if k == 0:
            return dict(count=0)
        i = S.any(axis=1)
        g = np.conj(np.fft.rfft(S[i].astype(float), axis=1))
        a = np.fft.irfft((self.fR[i] * g).sum(0), self.T)
        b = np.fft.irfft((self.fE[i] * g).sum(0), self.T)
        a, b = M.far(a), M.far(b)
        fake = (a[1:] / np.maximum(b[1:], 1))[b[1:] >= 0.3 * k]
        # 遠くへずらした印は、長く対象に残った銘柄にしか当たらず、その銘柄は平均より少しだけ成績が良い。
        # だから、ずらした世界の真ん中は 0 より少し上に寄る。これは偶然ではないので、幅は真ん中からの散らばりで測る。
        diff = a[0] / k
        return dict(count=k, days=int(S.any(0).sum()), diff=diff, se=fake.std(), centre=fake.mean(), win=(self.r[S] > 0).mean() * 100,
                    base_win=self.base, p=(np.abs(fake - fake.mean()) >= abs(diff) - 1e-12).mean(), worlds=len(fake))


if __name__ == "__main__":
    x = load()
    ok = eligible(x)
    print("銘柄", ok.any(1).sum(), "日", ok.any(0).sum(), x["days"][ok.any(0)][[0, -1]], "本", ok.sum(), "1日の平均", ok.sum(0)[ok.any(0)].mean())
    sig = signals(x, ok)
    G = groups(x, ok)
    half = np.array([d < "2013-01-01" for d in x["days"]])
    rows = []
    for n in M.HORIZONS:
        r = returns(x, n)
        E = ok & ~np.isnan(r)
        t = Tester(r, E, minus_day(r, E))
        tg = Tester(r, E, minus_group(r, E, G)) if n == 5 else None
        for i, p in enumerate(C.SAYS_ALL):
            w = dict(pattern=p, says=C.SAYS_ALL[p], n=n, **t(sig[i]))
            if n == 5 and w["count"]:
                g = tg(sig[i])
                w |= dict(diff_like=g["diff"], se_like=g["se"], p_like=g["p"])
                S = sig[i] & E
                for h, name in ((half, "old"), (~half, "new")):
                    w[f"n_{name}"] = int(S[:, h].sum())
                    w[f"diff_{name}"] = t.R[:, h][S[:, h]].mean() if S[:, h].any() else np.nan
            rows.append(w)
        print(n, "ふつうの勝率", t.base, "平均", r[E].mean(), "本", E.sum(), flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "japan.csv", index=False)
    print(d[d.n == 5].drop(columns=["n", "base_win"]).round(3).to_string())
