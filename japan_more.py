"""日本の個別株で、第5〜11章に使うそのほかの数字を出す（先に japan.py を動かす）。"""
import sys
import numpy as np
import pandas as pd
import candles as C, data, japan as J, measure as M

names = list(C.SAYS_ALL)
BUY = [i for i, p in enumerate(names) if C.SAYS_ALL[p] > 0]
SELL = [i for i, p in enumerate(names) if C.SAYS_ALL[p] < 0]


def years(x, E, r, sig):
    """型ごと・期間ごとの差（3 つに分ける）"""
    y = np.array([int(d[:4]) for d in x["days"]])
    R = J.minus_day(r, E)
    rows = []
    for i, p in enumerate(names):
        for a, b in ((2001, 2008), (2009, 2016), (2017, 2024)):
            S = sig[i] & E & ((y >= a) & (y <= b))
            rows.append(dict(pattern=p, years=f"{a}-{b}", count=int(S.sum()), diff=R[S].mean() if S.any() else np.nan))
    return pd.DataFrame(rows)


def costs(x, E, r, sig):
    """買いの型・売りの型が出た翌朝に買った場合の、1 回あたりの損益（％）。同じ日のふつうとの差も。"""
    R = J.minus_day(r, E)
    T = J.Tester(r, E, R)                                 # 束の差にも、型と同じずらしで偶然の幅を付ける
    late = np.full(r.shape, np.nan)                       # 先読み：型の日の始値で買ったことにする
    late[:, :-5] = (x["close"][:, 5:] / x["open"][:, :-5] - 1) * 100
    rows = []
    for label, idx in (("買いの型", BUY), ("売りの型", SELL)):
        S = np.any(sig[idx], axis=0) & E
        rows.append(dict(what=label, count=int(S.sum()), mean=r[S].mean(), diff=R[S].mean(), half=1.96 * T(S)["se"], win=(r[S] > 0).mean() * 100, share=S.sum() / E.sum() * 100))
    rows.append(dict(what="ふつうの日", count=int(E.sum()), mean=r[E].mean(), diff=0, win=(r[E] > 0).mean() * 100, share=100))
    t = pd.DataFrame(rows)
    rows = []
    for p in ("陽の包み足", "大陽線", "赤三兵", "カラカサ", "明けの明星"):
        S = sig[names.index(p)] & E
        rows.append(dict(pattern=p, count=int(S.sum()), late_mean=np.nanmean(late[S]), late_win=(late[S] > 0).mean() * 100, mean=r[S].mean(), win=(r[S] > 0).mean() * 100))
    return t, pd.DataFrame(rows)


GOHO = ("赤三兵", "明けの明星", "明けの十字星", "三空叩き込み", "上げ三法", "逆三山")


def goho(E, r, sig):
    """五法の買いの型ごとの、1 回あたりの損益（％。費用の前）。第11章の「休む」と比べる"""
    return pd.DataFrame([dict(pattern=p, count=int((sig[names.index(p)] & E).sum()), mean=r[sig[names.index(p)] & E].mean()) for p in GOHO])


def usual_on(E, r, sig, idx):
    """idx の型が出た日の、対象銘柄の平均（型の数で重みを付ける）。第10章の「売りの型が多く出た日」"""
    day = np.where(E, r, 0).sum(0) / np.maximum(E.sum(0), 1)
    w = (np.any(sig[idx], axis=0) & E).sum(0)
    return (day * w).sum() / w.sum()


def survivors(x, E):
    """1 日の値動きの平均（等しく持った場合）を、日経平均と比べる"""
    c = x["close"]
    a = c[:, 1:] / c[:, :-1] - 1
    ok = E[:, :-1]
    m = np.array([np.nanmean(a[ok[:, t], t]) if ok[:, t].any() else np.nan for t in range(a.shape[1])])
    s = pd.Series(m, pd.to_datetime(x["days"][1:])).dropna()
    n = data.load("nikkei").close.pct_change().reindex(s.index).fillna(0)
    yr = (s.index[-1] - s.index[0]).days / 365.25
    f = lambda q: ((1 + q).prod() ** (1 / yr) - 1) * 100
    return dict(years=yr, stocks=f(s), nikkei=f(n), corr=s.corr(n))


def peers(x, sig, E, r):
    """「教科書の向き」をそろえて、全部の型の差を回数で平均する"""
    t = J.Tester(r, E, J.minus_day(r, E))
    d = pd.read_csv(J.OUT / "japan.csv").query("n == 5")
    return (d["diff"] * d.says * d["count"]).sum() / d["count"].sum(), d["count"].sum()


if __name__ == "__main__":
    x = J.load(); ok = J.eligible(x); sig = J.signals(x, ok); r = J.returns(x, 5); E = ok & ~np.isnan(r)
    y = years(x, E, r, sig); y.to_csv(J.OUT / "japan_years.csv", index=False)
    goho(E, r, sig).to_csv(J.OUT / "japan_goho.csv", index=False)
    a, b = costs(x, E, r, sig)
    a["usual"] = [usual_on(E, r, sig, BUY), usual_on(E, r, sig, SELL), a["mean"].iloc[2]]
    a.to_csv(J.OUT / "japan_costs.csv", index=False); b.to_csv(J.OUT / "japan_late.csv", index=False)
    s = survivors(x, ok); pd.DataFrame([s]).to_csv(J.OUT / "japan_survivors.csv", index=False)
    print(a.round(3).to_string()); print(b.round(2).to_string()); print(s); print(peers(x, sig, E, r))
    print(y.pivot(index="pattern", columns="years", values="diff").round(2).to_string())
    h = [pd.Series({p: sig[i][:, :].any(0).sum() for i, p in enumerate(names)})]
    # 1 日あたりいくつ型が出ていたか
    print("1日に、対象銘柄の何％に何かの型が出たか", (np.any(sig, axis=0) & ok).sum() / ok.sum() * 100)
