# 『ローソク足パターンを検証する』のコード

日本株2,898銘柄と日経平均38年で測り直した、酒田五法と定番40の型

Time & Compound Lab の本『ローソク足パターンを検証する』（ペンジャミン・グレアム）に載っているコードの全部です。

## 手に入れ方

- 緑の「Code」ボタン →「Download ZIP」で、まとめて手に入ります。
- git を使うなら：`git clone https://github.com/time-compound-lab/candlestick-backtest.git`

## 動かし方

必要なもの：Python 3.11 以上、numpy、pandas。*_talib*.py だけ TA-Lib

例：

```
python my_stock.py --demo
python my_stock.py 日足.csv
```

## フォルダ

`my_stock.py` に日足の CSV を渡すと、本と同じものさしの表が出ます（第12章）。`candles.py` が 40 の型の決まり、`measure.py` が測り方、`verdict.py` が判定。`results/` は本の表のもとになった計算結果。値段のデータは配っていません（`data/README.md`）。

## 使ってよい範囲

MIT ライセンスです。自由に写し、直し、使ってください。
