"""5 営業日後の差と、偶然の幅（±1.96×標準誤差）から、型ごとの判定を出す。

教科書どおり：幅が 0 をまたがず、向きが教科書と同じ
逆だった　　：幅が 0 をまたがず、向きが教科書と反対
差が見えない：幅が 0 をまたぎ、幅の半分が WIDE 以下（あったとしても、手数料で消える大きさ）
分からない　：幅が 0 をまたぎ、幅の半分が WIDE より広い（回数が足りない）
"""
from pathlib import Path
import pandas as pd

OUT = Path(__file__).resolve().parent / "results"
WIDE = 0.2        # ％。往復の手数料と、値段のすべりの目安


def verdict(diff, se, says):
    if not se or pd.isna(se):
        return "分からない"
    half = 1.96 * se
    if abs(diff) > half:
        return "教科書どおり" if diff * says > 0 else "逆だった"
    return "差が見えない" if half <= WIDE else "分からない"


if __name__ == "__main__":
    a = {m: pd.read_csv(OUT / f"{m}.csv").query("n == 5").set_index("pattern") for m in ("nikkei", "sp500", "spy", "stocks", "japan")}
    t = pd.DataFrame({m: [verdict(r.get("diff"), r.se if r["count"] >= 10 else None, r.says) for _, r in d.iterrows()] for m, d in a.items()}, index=a["stocks"].index)
    for m, d in a.items():
        t[f"{m}_n"], t[f"{m}_d"], t[f"{m}_h"] = d["count"], d["diff"], 1.96 * d.se
    t.to_csv(OUT / "verdicts.csv")
    print(t.round(2).to_string())
    for m in a:
        print(m, "42:", t[m].value_counts().to_dict(), "40:", t[m].iloc[:40].value_counts().to_dict())
