"""カラカサの決まりを 54 通りに変えて、日本の個別株で測る（先に japan.py を動かす）。"""
from multiprocessing import Pool
import numpy as np
import pandas as pd
import japan as J
from sweep import hammers


def one(a):
    has = ~np.isnan(a[3])
    g = pd.DataFrame({k: v[has] for k, v in zip(("open", "high", "low", "close"), a)})
    out = np.zeros((54, len(has)), bool)
    for i, (_, s) in enumerate(hammers(g)):
        out[i, has] = s.to_numpy()
    return np.packbits(out, axis=1)


if __name__ == "__main__":
    x = J.load()
    ok = J.eligible(x)
    r = J.returns(x, 5)
    E = ok & ~np.isnan(r)
    t = J.Tester(r, E, J.minus_day(r, E))
    use = np.flatnonzero(E.any(1))
    S = np.zeros((54,) + ok.shape, bool)
    with Pool(8) as pool:
        for i, b in zip(use, pool.imap(one, [[x[k][i] for k in ("open", "high", "low", "close")] for i in use], 16)):
            S[:, i] = np.unpackbits(b, axis=1, count=ok.shape[1]).astype(bool)
    keys = [k for k, _ in hammers(pd.DataFrame({k: np.arange(1., 40) for k in ("open", "high", "low", "close")}))]
    d = pd.DataFrame([dict(**k, **t(S[i])) for i, k in enumerate(keys)])
    d.to_csv(J.OUT / "japan_sweep.csv", index=False)
    print("回数", d["count"].min(), d["count"].max(), "差", d["diff"].min(), d["diff"].max(), "プラス", (d["diff"] > 0).sum(), "p<.05", (d.p < .05).sum(), "勝率", d.win.min(), d.win.max())
