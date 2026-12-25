import random

# 日経平均で 10 回以上出た 33 の型の、出た回数
counts = [
    11, 11, 11, 14, 15, 18, 20, 22, 22, 23, 31,
    31, 35, 36, 36, 37, 44, 47, 51, 54, 56, 95,
    109, 118, 128, 131, 144, 174, 236, 387, 473,
    1141, 1217]
rng = random.Random(1)


def best_rate():
    """33 枚のコインの、いちばん高い勝率"""
    rates = []
    for n in counts:
        wins = sum(rng.random() < 0.523
                   for _ in range(n))
        rates.append(wins / n)
    return max(rates)


best = sorted(best_rate() for _ in range(2000))
print("まん中：", round(best[1000] * 100), "%")
over70 = sum(b >= 0.7 for b in best) / 20
over93 = sum(b >= 13 / 14 for b in best) / 20
print("70%以上：", round(over70), "%")
print("93%以上：", over93, "%")
