"""Kiểm thử tính đúng đắn: python test_trees.py"""
import math
import random

from trees import make_tree

SPECS = ["splay", "avl", "rb", "cond:1.0", "cond:2.0", "rand:0.25", "hybrid:1.5:0.05"]


def check(spec, n=3000, seed=1):
    rng = random.Random(seed)
    t = make_tree(spec, seed)
    ref = set()
    for _ in range(n):
        k = rng.randrange(n * 2)
        assert t.insert(k) == (k not in ref), spec
        ref.add(k)
    assert t.n == len(ref), spec
    assert t.inorder() == sorted(ref), spec
    for _ in range(n * 3):
        k = rng.randrange(n * 2)
        assert t.search(k) == (k in ref), spec
    assert t.inorder() == sorted(ref), f"{spec}: thứ tự BST bị phá sau khi tìm kiếm"
    if spec == "avl":
        assert t.height() <= 1.45 * math.log2(len(ref) + 2), t.height()
    if spec == "rb":
        assert t.height() <= 2 * math.log2(len(ref) + 1), t.height()
    # chèn tăng dần (trường hợp xấu của BST thường)
    t2 = make_tree(spec, seed)
    for k in range(2000):
        t2.insert(k)
    assert t2.inorder() == list(range(2000))
    for k in range(2000):
        assert t2.search(k)
    print(f"OK  {spec:10s} n={len(ref)} height={t.height()}")


if __name__ == "__main__":
    for s in SPECS:
        check(s)
    print("Tất cả kiểm thử đều đạt.")
