"""カラカサ（ハンマー）の決まりを少しずつ変えて、答えがどう動くかを見る（第9章）。"""
from itertools import product
from pathlib import Path
import pandas as pd
import candles as C, data, measure as M

OUT = Path(__file__).resolve().parent / "results"


def hammers(df):
    """下ヒゲの長さ 3 通り × 上ヒゲの許し方 3 通り × 実体の小ささ 2 通り × 流れの見方 3 通り"""
    b = C.Bars(df)
    c = df.close
    flow = {"10日平均より下": c < c.rolling(10).mean(), "5日前より下": c < c.shift(5), "見ない": c > 0}
    for tail, stub, small, f in product((1.5, 2, 3), (0.1, 0.2, 0.3), (False, True), flow):
        s = (b("lo") >= tail * b("body")) & (b("up") <= stub * b("range")) & ~b("doji") & (df.high > df.low)
        s &= flow[f].shift(1, fill_value=False)
        if small:
            s &= b("small")
        yield dict(tail=tail, stub=stub, small=small, flow=f), s


if __name__ == "__main__":
    rows = []
    for m in ("nikkei", "sp500", "spy"):
        d = data.load(m)
        for k, s in hammers(d):
            rows.append(dict(market=m, **k, **M.measure(d, s, 5)))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "sweep_hammer.csv", index=False)
    for m, g in t.groupby("market", sort=False):
        print(m, len(g), "回数", g["count"].min(), g["count"].max(), "差", g["diff"].min().round(2), g["diff"].max().round(2),
              "プラス", (g["diff"] > 0).sum(), "p<.05", (g.p < .05).sum(), "勝率", g.win.min().round(1), g.win.max().round(1))
        print(g.sort_values("diff").iloc[[0, 1, -2, -1]].round(3).to_string())
