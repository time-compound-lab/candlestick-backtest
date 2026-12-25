"""型が出たあとの値動きを、ふつうの日と比べる。"""
import numpy as np
import pandas as pd

HORIZONS = (1, 5, 10, 20)
NEAR = 25          # この日数より近いずらしは使わない（型のローソク足そのものが損益に入ってしまう）


def forward(df, n):
    """翌日の始値で買い、n 営業日後の終値で売ったときの損益（％）。"""
    return (df.close.shift(-n) / df.open.shift(-1) - 1) * 100


def usable(df):
    """20 日後まで損益が分かり、直前の平均も計算できる日だけを使う。"""
    ok = np.zeros(len(df), bool)
    ok[20:len(df) - max(HORIZONS)] = True
    return ok


def far(x):
    """先頭（ずらし 0 ＝本物）と、NEAR 日より遠いずらしだけを残す。"""
    return np.concatenate([x[..., :1], x[..., NEAR + 1:x.shape[-1] - NEAR]], axis=-1)


def shifts(sig, ret):
    """印の並びを 1 日、2 日、…と全部の幅だけずらして、印の日の平均損益を出し直す。
    先頭が本物。輪のようにつないでずらすので、印の数も、かたまり方も変わらない。"""
    f = np.fft.rfft(ret)
    g = np.fft.rfft(sig.astype(float))
    return far(np.fft.irfft(f * np.conj(g), len(ret)) / max(sig.sum(), 1))


def measure(df, sig, n):
    ok = usable(df)
    r = forward(df, n).to_numpy()[ok]
    s = np.asarray(sig)[ok]
    k = int(s.sum())
    if k == 0:
        return dict(n=n, count=0)
    fake = shifts(s, r) - r.mean()
    diff = fake[0]
    p = (np.abs(fake[1:]) >= abs(diff) - 1e-12).mean()
    return dict(n=n, count=k, mean=r[s].mean(), base=r.mean(), diff=diff, win=(r[s] > 0).mean() * 100,
                base_win=(r > 0).mean() * 100, sd=r[s].std(ddof=1) if k > 1 else np.nan, se=fake[1:].std(), p=p)
