"""
Sinh chuỗi truy cập (trace) cho thực nghiệm.

  zipf_trace        : phân phối Zipf(alpha) - mô hình phổ biến của lưu lượng web
                      (Breslau et al., INFOCOM 1999: alpha ~ 0.64-0.83 trên trace proxy thật)
  web_proxy_trace   : Zipf + tính cục bộ thời gian (request lặp lại trong cửa sổ gần)
  trending_trace    : tập "trang hot" thay đổi theo từng pha (tin nóng, xu hướng)
  sequential_trace  : quét tuần tự (crawler, backup)
  load_nasa_trace   : đọc log HTTP thật của NASA (1995) nếu có file
"""
import math
import random
import re
from collections import Counter
from itertools import accumulate


def _zipf_cum(n, alpha):
    return list(accumulate(1.0 / (r + 1) ** alpha for r in range(n)))


def zipf_trace(n, m, alpha, rng):
    perm = list(range(n))
    rng.shuffle(perm)                      # thứ hạng phổ biến không liên quan thứ tự khóa
    ranks = rng.choices(range(n), cum_weights=_zipf_cum(n, alpha), k=m)
    return [perm[r] for r in ranks]


def web_proxy_trace(n, m, rng, alpha=0.8, p_repeat=0.3, window=64):
    """Zipf(alpha) + với xác suất p_repeat lặp lại 1 request trong `window` request gần nhất."""
    base = zipf_trace(n, m, alpha, rng)
    out = []
    rnd = rng.random
    for i, k in enumerate(base):
        if i > 0 and rnd() < p_repeat:
            j = max(0, i - window)
            k = out[rng.randrange(j, i)]
        out.append(k)
    return out


def trending_trace(n, m, rng, alpha=1.0, phase=10_000):
    """Mỗi pha `phase` request, tập phần tử hot được thay hoàn toàn."""
    cum = _zipf_cum(n, alpha)
    out = []
    keys = list(range(n))
    while len(out) < m:
        rng.shuffle(keys)
        k = min(phase, m - len(out))
        out.extend(keys[r] for r in rng.choices(range(n), cum_weights=cum, k=k))
    return out


def sequential_trace(n, m):
    return [i % n for i in range(m)]


_REQ = re.compile(r'"(?:GET|POST|HEAD) (\S+)')


def load_nasa_trace(path, max_requests=None):
    """Đọc NASA-HTTP log (ftp://ita.ee.lbl.gov/traces/NASA_access_log_Jul95.gz).
    Trả về list URL (chuỗi) - dùng trực tiếp làm khóa của cây."""
    import gzip
    opener = gzip.open if str(path).endswith(".gz") else open
    urls = []
    with opener(path, "rt", encoding="latin-1", errors="replace") as f:
        for line in f:
            mt = _REQ.search(line)
            if mt:
                urls.append(mt.group(1).split("?")[0])
                if max_requests and len(urls) >= max_requests:
                    break
    return urls


def entropy_bits(trace):
    """Entropy thực nghiệm H = -sum p_i log2 p_i (cận dưới thông tin cho
    số so sánh trung bình của mọi cây tìm kiếm tĩnh, xấp xỉ)."""
    cnt = Counter(trace)
    m = len(trace)
    return -sum(c / m * math.log2(c / m) for c in cnt.values())
