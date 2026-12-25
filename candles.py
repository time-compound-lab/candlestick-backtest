"""ローソク足の型を、日足の四本値から機械で見つける。

型は 40 個。どれも「その日の終値が決まった時点」までのデータだけで判定する。
形の決まりの数字は、下の「決まり」にまとめてある。変えて試せる。
"""
import numpy as np
import pandas as pd

# ---- 決まり（変えて試せる） ----
LONG = 1.5      # 大きな実体：直前 10 日の実体の平均の 1.5 倍以上
SMALL = 0.5     # 小さな実体：直前 10 日の実体の平均の 0.5 倍以下
DOJI = 0.1      # 十字線：実体が高値と安値の差の 1 割以下
TAIL = 2.0      # 長いヒゲ：実体の 2 倍以上
STUB = 0.1      # 無いに等しいヒゲ：高値と安値の差の 1 割以下
TIE = 0.0005    # 同じ値とみなす差：0.05%
TREND = 10      # 流れを見る移動平均の日数


class Bars:
    """四本値に、判定で使う量を足したもの。引数 k は「k 日前」。"""

    def __init__(self, df):
        self.df = df
        o, h, l, c = (df[x] for x in ("open", "high", "low", "close"))
        body = (c - o).abs()
        usual = body.rolling(10).mean().shift(1)      # 前日までの 10 日の平均
        sma = c.rolling(TREND).mean()
        self.s = {
            "o": o, "h": h, "l": l, "c": c, "body": body, "range": h - l,
            "top": np.maximum(o, c), "bot": np.minimum(o, c),
            "up": h - np.maximum(o, c), "lo": np.minimum(o, c) - l,
            "white": c > o, "black": c < o,
            "long": body >= LONG * usual, "small": body <= SMALL * usual,
            "doji": (body <= DOJI * (h - l)) & (h > l),
            "rising": c > sma, "falling": c < sma,
        }

    def __call__(self, name, k=0):
        x = self.s[name]
        return x.shift(k, fill_value=False) if x.dtype == bool else x.shift(k)


def near(a, b):
    return (a - b).abs() <= TIE * b


def patterns(df):
    """型の名前 → その日に型が完成したか（True/False の列）。"""
    b = Bars(df)
    o, h, l, c = b("o"), b("h"), b("l"), b("c")
    o1, h1, l1, c1 = b("o", 1), b("h", 1), b("l", 1), b("c", 1)
    o2, h2, l2, c2 = b("o", 2), b("h", 2), b("l", 2), b("c", 2)
    W, K = (lambda k=0: b("white", k)), (lambda k=0: b("black", k))
    big, tiny = (lambda k=0: b("long", k)), (lambda k=0: b("small", k))
    doji = lambda k=0: b("doji", k)
    # 型が始まる前の日までの流れ（n 本の型なら n 日前の終値と平均）
    dn, up = (lambda n: b("falling", n)), (lambda n: b("rising", n))
    long_lo = (b("lo") >= TAIL * b("body")) & (b("up") <= STUB * b("range")) & (h > l)
    long_up = (b("up") >= TAIL * b("body")) & (b("lo") <= STUB * b("range")) & (h > l)
    mid1, mid2 = (o1 + c1) / 2, (o2 + c2) / 2
    in1 = (b("top") <= b("top", 1)) & (b("bot") >= b("bot", 1)) & (b("body") < b("body", 1))
    in2 = (b("top", 1) <= b("top", 2)) & (b("bot", 1) >= b("bot", 2)) & (b("body", 1) < b("body", 2))
    gap_up = lambda k=0: b("l", k) > b("h", k + 1)       # 窓：前の日の高値より上
    gap_dn = lambda k=0: b("h", k) < b("l", k + 1)
    step_up = (c > c1) & (c1 > c2) & (o > o1) & (o < c1) & (o1 > o2) & (o1 < c2)
    step_dn = (c < c1) & (c1 < c2) & (o < o1) & (o > c1) & (o1 < o2) & (o1 > c2)
    three_w, three_k = W() & W(1) & W(2) & step_up, K() & K(1) & K(2) & step_dn
    star_dn = K(2) & big(2) & tiny(1) & (b("top", 1) < c2) & W() & (c > mid2)
    star_up = W(2) & big(2) & tiny(1) & (b("bot", 1) > c2) & K() & (c < mid2)
    hold_up = W(4) & big(4) & W() & (c > b("c", 4)) & tiny(3) & tiny(2) & tiny(1)
    hold_dn = K(4) & big(4) & K() & (c < b("c", 4)) & tiny(3) & tiny(2) & tiny(1)
    for k in (1, 2, 3):
        inside = (b("top", k) <= b("h", 4)) & (b("bot", k) >= b("l", 4))
        hold_up, hold_dn = hold_up & inside, hold_dn & inside
    P = {
        # 1 本
        "大陽線": W() & big(), "大陰線": K() & big(),
        "カラカサ": dn(1) & long_lo & ~doji(), "首吊り線": up(1) & long_lo & ~doji(),
        "トンカチ": dn(1) & long_up & ~doji(), "流れ星": up(1) & long_up & ~doji(),
        "トンボ": dn(1) & long_lo & doji(), "トウバ": up(1) & long_up & doji(),
        "下げの十字線": dn(1) & doji(), "上げの十字線": up(1) & doji(),
        # 2 本
        "陽の包み足": dn(2) & K(1) & W() & (o <= c1) & (c >= o1) & (b("body") > b("body", 1)),
        "陰の包み足": up(2) & W(1) & K() & (o >= c1) & (c <= o1) & (b("body") > b("body", 1)),
        "陽のはらみ": dn(2) & K(1) & big(1) & W() & tiny() & in1,
        "陰のはらみ": up(2) & W(1) & big(1) & K() & tiny() & in1,
        "下げのはらみ寄せ": dn(2) & K(1) & big(1) & doji() & in1,
        "上げのはらみ寄せ": up(2) & W(1) & big(1) & doji() & in1,
        "切り込み線": dn(2) & K(1) & big(1) & W() & (o < c1) & (c > mid1) & (c < o1),
        "かぶせ線": up(2) & W(1) & big(1) & K() & (o > c1) & (c < mid1) & (c > o1),
        "毛抜き底": dn(2) & near(l, l1), "毛抜き天井": up(2) & near(h, h1),
        "入り首線": dn(2) & K(1) & big(1) & W() & (o < c1) & near(c, c1),
        "差し込み線": dn(2) & K(1) & big(1) & W() & (o < c1) & (c > c1 * (1 + TIE)) & (c <= mid1),
        "上げの行き違い線": up(2) & K(1) & W() & big() & near(o, o1),
        "下げの行き違い線": dn(2) & W(1) & K() & big() & near(o, o1),
        # 3 本から 5 本
        "赤三兵": dn(3) & three_w, "三羽烏": up(3) & three_k,
        "先詰まり": three_w & (b("body") < b("body", 1)) & (b("body", 1) < b("body", 2)) & (b("up") > b("up", 2)),
        "思案星": W() & W(1) & W(2) & big(1) & tiny() & (c > c1) & (c1 > c2) & (o >= c1 - 0.2 * b("body", 1)),
        "明けの明星": dn(3) & star_dn & ~doji(1), "宵の明星": up(3) & star_up & ~doji(1),
        "明けの十字星": dn(3) & star_dn & doji(1), "宵の十字星": up(3) & star_up & doji(1),
        "三空踏み上げ": gap_up() & gap_up(1) & gap_up(2), "三空叩き込み": gap_dn() & gap_dn(1) & gap_dn(2),
        "上げ三法": hold_up, "下げ三法": hold_dn,
        "上放れタスキ": up(3) & W(2) & W(1) & gap_up(1) & K() & (o < c1) & (o > o1) & (c < o1) & (c > h2),
        "下放れタスキ": dn(3) & K(2) & K(1) & gap_dn(1) & W() & (o > c1) & (o < o1) & (c > o1) & (c < l2),
        "はらみ上げ": dn(3) & K(2) & big(2) & W(1) & in2 & W() & (c > o2),
        "はらみ下げ": up(3) & W(2) & big(2) & K(1) & in2 & K() & (c < o2),
    }
    return pd.DataFrame({k: v.fillna(False).astype(bool) for k, v in P.items()})


# 教科書がその型に言わせていること（+1：このあと上がる、-1：このあと下がる）
SAYS = {
    "大陽線": 1, "大陰線": -1, "カラカサ": 1, "首吊り線": -1, "トンカチ": 1, "流れ星": -1,
    "トンボ": 1, "トウバ": -1, "下げの十字線": 1, "上げの十字線": -1,
    "陽の包み足": 1, "陰の包み足": -1, "陽のはらみ": 1, "陰のはらみ": -1,
    "下げのはらみ寄せ": 1, "上げのはらみ寄せ": -1, "切り込み線": 1, "かぶせ線": -1,
    "毛抜き底": 1, "毛抜き天井": -1, "入り首線": -1, "差し込み線": -1,
    "上げの行き違い線": 1, "下げの行き違い線": -1,
    "赤三兵": 1, "三羽烏": -1, "先詰まり": -1, "思案星": -1, "明けの明星": 1, "宵の明星": -1,
    "明けの十字星": 1, "宵の十字星": -1, "三空踏み上げ": -1, "三空叩き込み": 1,
    "上げ三法": 1, "下げ三法": -1, "上放れタスキ": 1, "下放れタスキ": -1,
    "はらみ上げ": 1, "はらみ下げ": -1,
}


def three_peaks(df, side=1, wing=5, tol=0.02, span=90):
    """三山（side=1）・逆三山（side=-1）。首の線を終値が越えた日を True にする。

    山（谷）は前後 wing 日より高い（低い）日。wing 日たたないと山と分からないので、
    使えるのは山の日の wing 日後から。
    """
    x = (df.high if side > 0 else -df.low).to_numpy()
    y = (df.low if side > 0 else -df.high).to_numpy()
    c = side * df.close.to_numpy()
    out = np.zeros(len(df), bool)
    peaks = []
    armed = None                                     # (首の線, 期限の日)
    for t in range(2 * wing, len(df)):
        p = t - wing
        if x[p] == x[p - wing:t + 1].max() and (not peaks or p - peaks[-1] >= wing):
            peaks.append(p)
            if len(peaks) >= 3:
                i, j, k = peaks[-3:]
                tops = x[[i, j, k]]
                if k - i <= span and np.ptp(tops) <= tol * abs(tops.mean()):
                    armed = (y[i:k + 1].min(), k + 30)
        if armed and t <= armed[1]:
            if c[t] < armed[0]:
                out[t] = True
                armed = None
    return pd.Series(out, df.index)


def all_patterns(df):
    p = patterns(df)
    p["三山"] = three_peaks(df, 1)
    p["逆三山"] = three_peaks(df, -1)
    return p


SAYS_ALL = {**SAYS, "三山": -1, "逆三山": 1}
