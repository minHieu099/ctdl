"""
Cài đặt các cây nhị phân tìm kiếm dùng trong thực nghiệm.

  - SplayTree              : cây splay chuẩn (bottom-up, Sleator & Tarjan 1985)
  - ConditionalSplayTree   : ĐỀ XUẤT - chỉ splay khi nút nằm sâu hơn ngưỡng c*log2(n)
  - RandomizedSplayTree    : splay với xác suất p (Albers & Karpinski 2002)
  - AVLTree                : cây AVL (đối chứng, cân bằng chặt)
  - RedBlackTree           : cây đỏ-đen nghiêng trái LLRB (Sedgewick 2008)

Mỗi cây đếm các chỉ số trong pha truy cập:
  cmp   : số phép so sánh khóa (so sánh 3 chiều tính là 1)
  rot   : số phép quay
  depth : tổng độ sâu (số nút đi qua) của các lần truy cập
  ops   : số lần truy cập
"""
import math
import random


# ----------------------------------------------------------------------------
# Splay tree và các biến thể
# ----------------------------------------------------------------------------
class _SNode:
    __slots__ = ("key", "left", "right", "parent")

    def __init__(self, key, parent=None):
        self.key = key
        self.left = None
        self.right = None
        self.parent = parent


class SplayTree:
    name = "Splay"

    def __init__(self, seed=0):
        self.root = None
        self.n = 0
        self.reset_stats()

    def reset_stats(self):
        self.cmp = 0
        self.rot = 0
        self.depth = 0
        self.ops = 0
        self.splays = 0

    # ---- quay và splay -----------------------------------------------------
    def _rotate(self, x):
        """Quay x lên trên cha của nó."""
        p = x.parent
        g = p.parent
        if p.left is x:
            b = x.right
            p.left = b
            x.right = p
        else:
            b = x.left
            p.right = b
            x.left = p
        if b is not None:
            b.parent = p
        p.parent = x
        x.parent = g
        if g is None:
            self.root = x
        elif g.left is p:
            g.left = x
        else:
            g.right = x
        self.rot += 1

    def _splay(self, x):
        self.splays += 1
        rotate = self._rotate
        while True:
            p = x.parent
            if p is None:
                return
            g = p.parent
            if g is None:                       # zig
                rotate(x)
                return
            if (g.left is p) == (p.left is x):  # zig-zig
                rotate(p)
                rotate(x)
            else:                               # zig-zag
                rotate(x)
                rotate(x)

    def _should_splay(self, depth):
        """Chính sách splay. Cây chuẩn: luôn splay."""
        return True

    # ---- thao tác ------------------------------------------------------------
    def search(self, key):
        x = self.root
        last = None
        d = 0
        while x is not None:
            d += 1
            k = x.key
            if key == k:
                break
            last = x
            x = x.left if key < k else x.right
        self.cmp += d
        self.depth += d
        self.ops += 1
        target = x if x is not None else last
        if target is not None and target is not self.root and self._should_splay(d):
            self._splay(target)
        return x is not None

    def insert(self, key):
        if self.root is None:
            self.root = _SNode(key)
            self.n = 1
            self._on_size_change()
            return True
        x = self.root
        d = 0
        while True:
            d += 1
            k = x.key
            if key == k:
                if x is not self.root and self._should_splay(d):
                    self._splay(x)
                return False
            if key < k:
                if x.left is None:
                    x.left = _SNode(key, x)
                    x = x.left
                    break
                x = x.left
            else:
                if x.right is None:
                    x.right = _SNode(key, x)
                    x = x.right
                    break
                x = x.right
        self.n += 1
        self._on_size_change()
        if self._should_splay(d + 1):
            self._splay(x)
        return True

    def _on_size_change(self):
        pass

    # ---- tiện ích kiểm thử ---------------------------------------------------
    def inorder(self):
        out, stack, x = [], [], self.root
        while stack or x is not None:
            while x is not None:
                stack.append(x)
                x = x.left
            x = stack.pop()
            out.append(x.key)
            x = x.right
        return out

    def height(self):
        return _height(self.root)


class ConditionalSplayTree(SplayTree):
    """ĐỀ XUẤT: Splay có điều kiện theo độ sâu.

    Chỉ thực hiện splay khi nút được truy cập nằm ở độ sâu d > c * log2(n+1).
    Ý tưởng: phần tử đã ở 'đủ gần' gốc thì việc kéo nó lên gốc chỉ tốn phép
    quay mà lợi ích về độ sâu rất nhỏ; ngược lại phần tử nằm sâu (truy cập đắt)
    vẫn được splay nên cây vẫn tự thích nghi và không thể suy biến lâu dài.
    """

    def __init__(self, c=1.0, seed=0):
        self.c = c
        self._thr = 0.0
        super().__init__(seed)
        self.name = f"CondSplay(c={c:g})"

    def _on_size_change(self):
        self._thr = self.c * math.log2(self.n + 1)

    def _should_splay(self, depth):
        return depth > self._thr


class HybridSplayTree(ConditionalSplayTree):
    """ĐỀ XUẤT (bản hoàn chỉnh): Splay lai độ sâu + xác suất.

    - d >  c*log2(n+1): luôn splay  (bảo đảm nút nằm sâu được kéo lên -> cây không suy biến lâu)
    - d <= c*log2(n+1): splay với xác suất p (phần tử hot vẫn dần tiến về gốc)
    Kết hợp ưu điểm của ConditionalSplay (ít quay ở tải lệch vừa) và
    RandomizedSplay (độ sâu thấp ở tải lệch cao).
    """

    def __init__(self, c=1.5, p=0.05, seed=0):
        self.p = p
        self._rng = random.Random(seed * 7919 + 29)
        super().__init__(c, seed)
        self.name = f"HybridSplay(c={c:g},p={p:g})"

    def _should_splay(self, depth):
        return depth > self._thr or self._rng.random() < self.p


class RandomizedSplayTree(SplayTree):
    """Splay với xác suất p (Albers & Karpinski 2002)."""

    def __init__(self, p=0.25, seed=0):
        self.p = p
        self._rng = random.Random(seed * 7919 + 17)
        super().__init__(seed)
        self.name = f"RandSplay(p={p:g})"

    def _should_splay(self, depth):
        return self._rng.random() < self.p


# ----------------------------------------------------------------------------
# Cây cân bằng tĩnh (không thay đổi cấu trúc khi tìm kiếm)
# ----------------------------------------------------------------------------
class _StaticSearch:
    def reset_stats(self):
        self.cmp = 0
        self.rot = 0
        self.depth = 0
        self.ops = 0
        self.splays = 0

    def search(self, key):
        x = self.root
        d = 0
        while x is not None:
            d += 1
            k = x.key
            if key == k:
                break
            x = x.left if key < k else x.right
        self.cmp += d
        self.depth += d
        self.ops += 1
        return x is not None

    def inorder(self):
        out, stack, x = [], [], self.root
        while stack or x is not None:
            while x is not None:
                stack.append(x)
                x = x.left
            x = stack.pop()
            out.append(x.key)
            x = x.right
        return out

    def height(self):
        return _height(self.root)


class _ANode:
    __slots__ = ("key", "left", "right", "h")

    def __init__(self, key):
        self.key = key
        self.left = None
        self.right = None
        self.h = 1


def _h(n):
    return n.h if n is not None else 0


class AVLTree(_StaticSearch):
    name = "AVL"

    def __init__(self, seed=0):
        self.root = None
        self.n = 0
        self.reset_stats()

    def _rot_right(self, y):
        x = y.left
        y.left = x.right
        x.right = y
        y.h = 1 + max(_h(y.left), _h(y.right))
        x.h = 1 + max(_h(x.left), _h(x.right))
        self.rot += 1
        return x

    def _rot_left(self, x):
        y = x.right
        x.right = y.left
        y.left = x
        x.h = 1 + max(_h(x.left), _h(x.right))
        y.h = 1 + max(_h(y.left), _h(y.right))
        self.rot += 1
        return y

    def _balance(self, node):
        node.h = 1 + max(_h(node.left), _h(node.right))
        bf = _h(node.left) - _h(node.right)
        if bf > 1:
            if _h(node.left.left) < _h(node.left.right):
                node.left = self._rot_left(node.left)
            return self._rot_right(node)
        if bf < -1:
            if _h(node.right.right) < _h(node.right.left):
                node.right = self._rot_right(node.right)
            return self._rot_left(node)
        return node

    def _ins(self, node, key):
        if node is None:
            self.n += 1
            return _ANode(key)
        if key < node.key:
            node.left = self._ins(node.left, key)
        elif key > node.key:
            node.right = self._ins(node.right, key)
        else:
            return node
        return self._balance(node)

    def insert(self, key):
        before = self.n
        self.root = self._ins(self.root, key)
        return self.n > before


class _RNode:
    __slots__ = ("key", "left", "right", "red")

    def __init__(self, key):
        self.key = key
        self.left = None
        self.right = None
        self.red = True


def _is_red(n):
    return n is not None and n.red


class RedBlackTree(_StaticSearch):
    """Cây đỏ-đen nghiêng trái (Left-Leaning Red-Black, Sedgewick 2008)."""
    name = "Đỏ-đen"

    def __init__(self, seed=0):
        self.root = None
        self.n = 0
        self.reset_stats()

    def _rot_left(self, h):
        x = h.right
        h.right = x.left
        x.left = h
        x.red = h.red
        h.red = True
        self.rot += 1
        return x

    def _rot_right(self, h):
        x = h.left
        h.left = x.right
        x.right = h
        x.red = h.red
        h.red = True
        self.rot += 1
        return x

    def _ins(self, h, key):
        if h is None:
            self.n += 1
            return _RNode(key)
        if key < h.key:
            h.left = self._ins(h.left, key)
        elif key > h.key:
            h.right = self._ins(h.right, key)
        else:
            return h
        if _is_red(h.right) and not _is_red(h.left):
            h = self._rot_left(h)
        if _is_red(h.left) and _is_red(h.left.left):
            h = self._rot_right(h)
        if _is_red(h.left) and _is_red(h.right):
            h.red = not h.red
            h.left.red = not h.left.red
            h.right.red = not h.right.red
        return h

    def insert(self, key):
        before = self.n
        self.root = self._ins(self.root, key)
        self.root.red = False
        return self.n > before


# ----------------------------------------------------------------------------
def _height(root):
    if root is None:
        return 0
    best, stack = 0, [(root, 1)]
    while stack:
        x, d = stack.pop()
        if d > best:
            best = d
        if x.left is not None:
            stack.append((x.left, d + 1))
        if x.right is not None:
            stack.append((x.right, d + 1))
    return best


def make_tree(spec, seed=0):
    """spec: 'splay' | 'avl' | 'rb' | 'cond:<c>' | 'rand:<p>'"""
    if spec == "splay":
        return SplayTree(seed)
    if spec == "avl":
        return AVLTree(seed)
    if spec == "rb":
        return RedBlackTree(seed)
    if spec.startswith("cond:"):
        return ConditionalSplayTree(float(spec[5:]), seed)
    if spec.startswith("hybrid:"):
        c, p = spec[7:].split(":")
        return HybridSplayTree(float(c), float(p), seed)
    if spec.startswith("rand:"):
        return RandomizedSplayTree(float(spec[5:]), seed)
    raise ValueError(spec)
