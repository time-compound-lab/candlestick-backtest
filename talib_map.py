"""この本の型と、TA-Lib の関数の対応（向き：+1 は買い、-1 は売り）"""
MAP = {
    "陽の包み足": ("CDLENGULFING", 1), "陰の包み足": ("CDLENGULFING", -1), "カラカサ": ("CDLHAMMER", 1),
    "首吊り線": ("CDLHANGINGMAN", -1), "トンカチ": ("CDLINVERTEDHAMMER", 1), "流れ星": ("CDLSHOOTINGSTAR", -1),
    "赤三兵": ("CDL3WHITESOLDIERS", 1), "三羽烏": ("CDL3BLACKCROWS", -1), "明けの明星": ("CDLMORNINGSTAR", 1),
    "宵の明星": ("CDLEVENINGSTAR", -1), "切り込み線": ("CDLPIERCING", 1), "かぶせ線": ("CDLDARKCLOUDCOVER", -1),
    "陽のはらみ": ("CDLHARAMI", 1), "陰のはらみ": ("CDLHARAMI", -1), "はらみ上げ": ("CDL3INSIDE", 1),
    "はらみ下げ": ("CDL3INSIDE", -1), "思案星": ("CDLSTALLEDPATTERN", -1), "先詰まり": ("CDLADVANCEBLOCK", -1),
    "上げ三法": ("CDLRISEFALL3METHODS", 1), "下げ三法": ("CDLRISEFALL3METHODS", -1),
}
