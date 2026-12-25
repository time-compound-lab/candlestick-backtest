"""自分の銘柄を、この本と同じものさしで測る。

  python my_stock.py 日足.csv            1 銘柄（比べる相手は、その銘柄のふつうの日）
  python my_stock.py フォルダ             CSV が何十枚も入ったフォルダ（比べる相手は、同じ日のほかの銘柄）
  python my_stock.py フォルダ 10          後ろの数は、何営業日後に売るか（1〜20。書かなければ 5）
  python my_stock.py フォルダ 5 --since 2026-12-24   その日からあとに出た型だけを数える（第12章）
  python my_stock.py --demo              でたらめな値動きで試す（データは要らない）

CSV には、日付・始値・高値・安値・終値の列が要る（date・open・high・low・close でもよい）。
分割の調整が済んだ値段を使うこと。
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import candles as C, measure as M
from verdict import verdict

MARK = {"教科書どおり": "○", "逆だった": "×", "差が見えない": "－", "分からない": "？"}
COLS = {"日付": "date", "日時": "date", "始値": "open", "高値": "high", "安値": "low", "終値": "close"}


def read(path):
    for enc in ("utf-8-sig", "cp932"):
        try:
            d = pd.read_csv(path, encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    d = d.rename(columns=lambda c: COLS.get(c.strip(), c.strip().lower()))
    lack = [c for c in ("date", "open", "high", "low", "close") if c not in d]
    if lack:
        sys.exit(f"{path}：列が足りません {lack}。いまの列は {list(d.columns)}")
    d["date"] = pd.to_datetime(d["date"])
    d = d.set_index("date").sort_index()[["open", "high", "low", "close"]]
    d = d.apply(lambda s: pd.to_numeric(s.astype(str).str.replace(",", ""), errors="coerce")).dropna()
    return d[~d.index.duplicated()]


def health(d, name):
    """始値が本物かを見る（第2章）"""
    copy = (d.open / d.close.shift() - 1).abs().lt(1e-6).mean() * 100
    flat = ((d.high == d.low) & (d.open == d.close)).mean() * 100
    print(f"{name}：{len(d)} 日  始値＝前日の終値 {copy:.0f}%  四本値が全部同じ {flat:.0f}%")
    if copy > 50 or flat > 20:
        print("  ！ 始値が本物ではないかもしれません。包み足や窓の型は測れません")
    jump = d.close / d.close.shift()
    if ((jump > 1.6) | (jump < 0.6)).any():
        print("  ！ 1 日で 1.6 倍以上か 0.6 倍以下に飛んだ日があります。分割の調整を確かめてください")


def start(d, since):
    """since の日から測るための切り始め。M.usable が頭の 20 日を外すので、20 日手前から残す"""
    return 0 if since is None else max(0, d.index.searchsorted(since) - 20)


def single(d, n, since=None):
    P, k = C.all_patterns(d), start(d, since)            # 型は全部の日足で判定し、数えるところだけ切る
    return {p: M.measure(d.iloc[k:], P[p].iloc[k:], n) for p in P}


def many(ds, n, since=None):
    """銘柄×日の表にそろえて、同じ日の平均を引く"""
    sig = [C.all_patterns(d).iloc[start(d, since):] for d in ds]
    ds = [d.iloc[start(d, since):] for d in ds]
    days = sorted(set().union(*[d.index for d in ds]))
    r = np.array([M.forward(d, n).where(M.usable(d)).reindex(days).to_numpy() for d in ds])
    E = ~np.isnan(r)
    R = np.where(E, r - np.nansum(r, axis=0) / np.maximum(E.sum(axis=0), 1), 0.0)
    sig = [s.reindex(days, fill_value=False) for s in sig]
    f = lambda a: np.fft.rfft(a.astype(float), axis=1)
    out = {}
    for p in C.SAYS_ALL:
        S = np.array([s[p].to_numpy() for s in sig]) & E
        k = int(S.sum())
        if k == 0:
            out[p] = dict(count=0)
            continue
        g = np.conj(f(S))
        a = M.far(np.fft.irfft((f(R) * g).sum(axis=0), len(days)))
        b = M.far(np.fft.irfft((f(E) * g).sum(axis=0), len(days)))
        fake = (a[1:] / np.maximum(b[1:], 1))[b[1:] >= 0.3 * k]
        out[p] = dict(count=k, diff=a[0] / k, se=np.sqrt((fake ** 2).mean()) if len(fake) else np.nan,
                      win=(r[S] > 0).mean() * 100, base_win=(r[E] > 0).mean() * 100)
    return out


def demo(k=30, days=2500):
    """型のことなど何も知らない、でたらめな値動き"""
    rng = np.random.default_rng(1)
    out = []
    for _ in range(k):
        w = np.exp(np.cumsum(rng.normal(0, 0.006, days * 8))).reshape(days, 8) * 1000
        out.append(pd.DataFrame(dict(open=w[:, 0], high=w.max(1), low=w.min(1), close=w[:, -1]), pd.bdate_range("2015-01-01", periods=days)))
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    args, since = sys.argv[1:], None
    if "--since" in args:
        i = args.index("--since")
        if i + 1 == len(args):
            sys.exit("--since の後ろに、日付（2026-12-24 の形）が要ります")
        since = pd.Timestamp(args[i + 1])
        del args[i:i + 2]
    n = int(args[1]) if len(args) > 1 else 5
    if not 1 <= n <= max(M.HORIZONS):
        sys.exit(f"日数は 1 から {max(M.HORIZONS)} までにしてください")
    if args[0] == "--demo":
        ds = demo()
    else:
        src = Path(args[0])
        files = sorted(src.glob("*.csv")) if src.is_dir() else [src]
        ds = [read(f) for f in files]
        for d, f in zip(ds, files):
            health(d, f.name)
    ds = [d for d in ds if len(d) >= 120]
    if not ds:
        sys.exit("120 日以上の日足が要ります")
    if since is not None:
        ds = [d for d in ds if (d.index >= since).sum() >= 100]
        if not ds:
            sys.exit(f"{since.date()} からの日足が、まだ 100 日ありません。もう少し待ってください")
    t = many(ds, n, since) if len(ds) >= 10 else single(ds[0], n, since)
    if 1 < len(ds) < 10:
        print("銘柄が 10 に満たないので、最初の 1 銘柄だけを測ります")
    base = next((v["base_win"] for v in t.values() if v["count"]), None)
    if base is None:
        sys.exit("型が 1 回も出ませんでした")
    print(f"\n{len(ds) if len(ds) >= 10 else 1} 銘柄・{n} 営業日後。ふつうの日の勝率 {base:.1f}%")
    print("   回数  勝率     差      幅  判定  型")      # 数字を先に出すと、どの画面でも列がそろう
    for p, v in t.items():
        if v["count"] >= 10:
            print(f"{v['count']:>7} {v['win']:>4.0f}% {v['diff']:>+6.2f} {'±%.2f' % (1.96 * v['se']):>7}   {MARK[verdict(v['diff'], v['se'], C.SAYS_ALL[p])]}   {p}")
        else:
            print(f"{v['count']:>7} {'-':>5} {'-':>6} {'-':>7}   {MARK['分からない']}   {p}")
    print("判定：○ 教科書どおり　× 逆だった　－ 差が見えない　？ 分からない")
