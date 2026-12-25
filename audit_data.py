"""四本値が本物かを年ごとに調べる（第2章）。data/ に生データがあるときだけ動く。"""
from pathlib import Path
import numpy as np
import pandas as pd
import data

OUT = Path(__file__).resolve().parent / "results"


def by_year(d):
    prev = d.close.shift()
    t = pd.DataFrame({
        "days": 1,
        "all_same": (d.high == d.low) & (d.open == d.close),
        "open_zero": d.open <= 0,
        "open_is_prev": (d.open / prev - 1).abs() < 1e-6,
        "outside": (d.open > d.high * 1.00001) | (d.open < d.low * 0.99999),
    })
    g = t.groupby(d.index.year)
    r = g.mean() * 100
    r["days"] = g.days.sum()
    return r.round(1)


def open_move(d):
    """前の日の終値から始値までの動きの平均が、終値から終値までの動きの平均の何％か"""
    prev = d.close.shift()
    return (d.open / prev - 1).abs().mean() / (d.close / prev - 1).abs().mean() * 100


def closes(d, file, col):
    o = pd.read_csv(data.HERE / file, index_col=0)
    o.index = pd.to_datetime(o.index)
    j = pd.concat([d.close, o[col]], axis=1, join="inner").dropna()
    return j, (j.iloc[:, 0] / j.iloc[:, 1] - 1).abs()


if __name__ == "__main__":
    pd.set_option("display.width", 160)
    all_ = []
    for m in ("nikkei", "sp500", "spy"):
        d = data.raw(m)
        y = by_year(d)
        y.insert(0, "market", m)
        all_.append(y)
        print(m, d.index[0].date(), d.index[-1].date(), len(d))
    pd.concat(all_).to_csv(OUT / "data_quality.csv", index_label="year")
    for m, f, c in (("nikkei", "fred_nikkei_close.csv", "NIKKEI225"), ("sp500", "cboe_spx_close.csv", "SPX")):
        for start in ("1900", data.START[m]):
            j, e = closes(data.raw(m).loc[start:], f, c)
            print(m, start, "照合", len(j), "0.01%超", (e > 1e-4).sum(), "0.1%超", (e > 1e-3).sum(), "最大", e.max().round(5), e.idxmax().date())
    o = pd.read_csv(data.HERE / "nikkei_official.csv", encoding="cp932")
    o.columns = ["date", "close", "open", "high", "low"]
    o = o[o.date.str.match(r"^\d{4}/")]
    o["date"] = pd.to_datetime(o.date)
    o = o.set_index("date").astype(float)
    n = data.raw("nikkei").loc["2023":]
    j = n.index.intersection(o.index)
    print("日経公式 四本値", len(j), "日、最大のずれ", (n.loc[j, o.columns] / o.loc[j] - 1).abs().max().max())
