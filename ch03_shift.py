import random

rng = random.Random(3)
# 500 日ぶんの、でたらめな損益（％）
ret = [rng.gauss(0.05, 2.0) for _ in range(500)]
# 型が出た 14 日
days = sorted(rng.sample(range(500), 14))


def average(shift):
    """型の日を shift 日ずらしたときの平均"""
    got = [ret[(d + shift) % 500] for d in days]
    return sum(got) / len(got)


usual = sum(ret) / len(ret)
real = average(0) - usual
fake = [average(k) - usual for k in range(1, 500)]
far = sum(abs(f) >= abs(real) for f in fake)
share = far / len(fake) * 100
square = sum(f * f for f in fake) / len(fake)
width = square ** 0.5
print(f"型の日の差：{real:+.2f} ポイント")
print(f"偶然の幅：±{1.96 * width:.2f} ポイント")
print(f"これ以上はなれた世界：{share:.0f}%")
