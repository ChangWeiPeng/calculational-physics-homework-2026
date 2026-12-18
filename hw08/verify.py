"""用埃氏筛和逐项搜索检验有限范围内的强哥德巴赫猜想。"""
from math import isqrt


def verify(limit):
    if limit < 4:
        raise ValueError('上界应至少为 4')
    prime = bytearray([1]) * (limit + 1)
    prime[:2] = b'\x00\x00'
    for d in range(2, isqrt(limit) + 1):
        if prime[d]:
            for k in range(d * d, limit + 1, d):
                prime[k] = 0

    candidates = [p for p in range(2, limit // 2 + 1) if prime[p]]
    largest_min = 0
    count = 0
    for n in range(4, limit + 1, 2):
        for p in candidates:
            if 2 * p > n:
                break
            if prime[n - p]:
                count += 1
                if p > largest_min:
                    largest_min, first_n = p, n
                break
        if count != n // 2 - 1:
            print(f'发现反例：{n}')
            return
    print(f'已验证 {count} 个偶数，范围 [4, {n}]')
    print(f'最小加数的最大值首次出现于 {first_n} = {largest_min} + {first_n - largest_min}')


if __name__ == '__main__':
    verify(1_000_000)
