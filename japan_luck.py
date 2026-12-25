"""まぐれ当たりを数える（第10章）。日付をずらした世界で、いくつの型が「当たり」に見えるか。先に japan.py を動かす。"""
import numpy as np
import pandas as pd
import candles as C, japan as J, measure as M

if __name__ == "__main__":
    x = J.load(); ok = J.eligible(x); sig = J.signals(x, ok)
    names = list(C.SAYS_ALL)
    rows, tops = [], []
    for n in M.HORIZONS:
        r = J.returns(x, n)
        E = ok & ~np.isnan(r)
        t = J.Tester(r, E, J.minus_day(r, E))
        Z = []
        for j in range(len(names)):
            S = sig[j] & E
            q = S.any(1)
            g = np.conj(np.fft.rfft(S[q].astype(float), axis=1))
            a = M.far(np.fft.irfft((t.fR[q] * g).sum(0), t.T))
            b = M.far(np.fft.irfft((t.fE[q] * g).sum(0), t.T))
            f = np.where(b >= .3 * S.sum(), a / np.maximum(b, 1), np.nan)
            f[1:] -= np.nanmean(f[1:])                    # japan.py と同じく、真ん中から測る
            Z.append(f / np.nanstd(f[1:]))
        Z = np.abs(np.nan_to_num(np.array(Z)))
        hits, mx = (Z > 1.96).sum(0), Z.max(0)
        for h in range(hits[1:].max() + 1):
            rows.append(dict(n=n, hits=h, share=(hits[1:] == h).mean() * 100))
        tops.append(dict(n=n, hits=hits[0], more=(hits[1:] >= hits[0]).mean() * 100, usual=hits[1:].mean(), best=names[Z[:, 0].argmax()], z=mx[0], limit=np.quantile(mx[1:], .95), p=(mx[1:] >= mx[0]).mean() * 100))
    pd.DataFrame(rows).to_csv(J.OUT / "japan_luck.csv", index=False)
    d = pd.DataFrame(tops); d.to_csv(J.OUT / "japan_luck_top.csv", index=False)
    print(d.round(2).to_string()); print(pd.DataFrame(rows).query("n==5").round(1).to_string())
