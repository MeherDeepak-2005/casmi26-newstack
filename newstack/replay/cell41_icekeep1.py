# ===== Experiment (banany338, V16): ICE/GL never changes rank 1 (keep-1) =====
# The next cell fuses ICEBERG + GLACIER spectrum similarity into the current order (lambdas 0.5 / 0.5, top 25).
# jiyuhao1213's casmi26-v214 (LB 0.522) fuses only ranks 2-25 there and keeps rank 1. Here the same gl_fuse
# module is imported first and rerank_multi is wrapped to do exactly that: rank 1 stays, ranks 2-25 are fused
# with base 1/(i+2). ICEGL_LAM_SCALE (our V6/V13 tests) stays 1.0. On any error the next cell runs as published.
ICEGL_KEEP1 = True
ICEGL_LAM_SCALE = 1.0
import sys as _sys2
from pathlib import Path as _P2
try:
    _gl2 = sorted([p for p in _P2('/kaggle/input').rglob('gl_runner.py') if 'glacier' in str(p).lower()], key=lambda p: len(str(p)))
    if _gl2 and (ICEGL_KEEP1 or ICEGL_LAM_SCALE != 1.0):
        _sys2.path.insert(0, str(_gl2[0].parent))
        import gl_fuse as _gl_fuse2
        if not getattr(_gl_fuse2.rerank_multi, '_wrapped16', False):
            _orig_rm = _gl_fuse2.rerank_multi
            def _wrapped_rm(*a, **k):
                a = list(a)
                if ICEGL_LAM_SCALE != 1.0 and len(a) >= 6:
                    a[5] = [float(w) * ICEGL_LAM_SCALE for w in a[5]]
                if ICEGL_KEEP1 and len(a) >= 6 and len(a[0]) > 2 and a[2] is not None and a[3] is not None:
                    rest = list(a[0])[1:]
                    order = _orig_rm(rest, a[1], list(a[2])[1:], list(a[3])[1:], a[4], a[5],
                                     top_n=len(rest), min_covered=k.get('min_covered', 2))
                    return [0] + [int(i) + 1 for i in order]
                return _orig_rm(*a, **k)
            _wrapped_rm._wrapped16 = True
            _gl_fuse2.rerank_multi = _wrapped_rm
        print('[icekeep1] rerank_multi wrapped: keep rank 1 =', ICEGL_KEEP1, '| lambdas x', ICEGL_LAM_SCALE, flush=True)
    else:
        print('[icekeep1] no change (glacier package not found)', flush=True)
except Exception as _e2:
    print('[icekeep1] skipped:', repr(_e2), flush=True)
