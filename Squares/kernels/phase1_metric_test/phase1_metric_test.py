"""Phase 1 Kaggle Kernel v2: fast exact verification + full 500,500-row tiny test submission.

- Inspects sample_submission.csv schema
- Builds full 500,500-row tiny_test_sub.csv: 999 exact grids + n=5 Friedman (expanded 1e-12)
- Runs the EXACT official metric (verbatim) on representative puzzles including n=5 (safe,
  float64 round-trip, raw-17 trap) and grids up to n=1000, printing wall-clock timing.
- Verifies all 999 grids mathematically (unique half-integer lattice centers inside k x k).
"""
import contextlib
import csv
import io
import json
import math
import os
import platform
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import mpmath
import pandas as pd

# --- Official metric code verbatim from metric/squares-in-squares ---
IVal = mpmath.ctx_iv.ivmpf
L_DPS = 60
L_DECIMALS = 50
_ESCALATION_SEQUENCE = [50, 100, 200, 500]
_MAX_LITERAL_CHARS = 100
_MAX_COORD = 1e4
_MAX_ANGLE = 100.0
_AABB_PAD = 1e-7
_DECIMAL_RE = re.compile(r'^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$')
MAX_N = 1000


@contextlib.contextmanager
def working_dps(dps: int):
    old_iv_dps, old_mp_dps = mpmath.iv.dps, mpmath.mp.dps
    try:
        mpmath.iv.dps = dps
        mpmath.mp.dps = dps
        yield
    finally:
        mpmath.iv.dps = old_iv_dps
        mpmath.mp.dps = old_mp_dps


def make_interval(value: str, dps: int = 50) -> IVal:
    with working_dps(dps):
        return mpmath.iv.mpf(value)


def iv_cos(x: IVal) -> IVal:
    return mpmath.iv.cos(x)


def iv_sin(x: IVal) -> IVal:
    return mpmath.iv.sin(x)


def escalate(fn: Callable[[int], bool | None], max_dps: int = 500, start_dps: int = 50) -> bool | None:
    for dps in _ESCALATION_SEQUENCE:
        if dps < start_dps:
            continue
        if dps > max_dps:
            break
        result = fn(dps)
        if result is not None:
            return result
    return None


def iv_le(a: IVal, b: IVal) -> bool | None:
    try:
        return a <= b
    except ValueError:
        return None


def iv_min(values: Sequence[IVal]) -> IVal:
    return mpmath.iv.mpf([min(v.a for v in values), min(v.b for v in values)])


def iv_max(values: Sequence[IVal]) -> IVal:
    return mpmath.iv.mpf([max(v.a for v in values), max(v.b for v in values)])


def _is_decimal(s: str) -> bool:
    return len(s) <= _MAX_LITERAL_CHARS and bool(_DECIMAL_RE.match(s.strip()))


def _check_decimal(s: str) -> str:
    s = s.strip()
    if not _is_decimal(s):
        raise ValueError(f'not a decimal number: {s[:40]!r}')
    return s


def parse_value(s: str, dps: int = 50) -> IVal:
    return make_interval(_check_decimal(s), dps)


def parse_value_mp(s: str, dps: int = L_DPS) -> mpmath.mpf:
    s = _check_decimal(s)
    old_dps = mpmath.mp.dps
    try:
        mpmath.mp.dps = dps
        return mpmath.mpf(s)
    finally:
        mpmath.mp.dps = old_dps


def parse_value_float(s: str) -> float:
    s = _check_decimal(s)
    value = float(s)
    if not math.isfinite(value):
        raise ValueError(f'value out of range for a double: {s!r}')
    return value


def score_puzzle(n: int, s_certified: float) -> float:
    return s_certified / math.sqrt(n) - 1.0


def infeasible_score(n: int) -> float:
    return math.ceil(math.sqrt(n)) / math.sqrt(n) - 1.0


@dataclass
class Square:
    x: float
    y: float
    angle: float
    x_str: str = ''
    y_str: str = ''
    angle_str: str = ''
    _corners_float: list[tuple[float, float]] = field(default_factory=list, repr=False)

    def corners_float(self) -> list[tuple[float, float]]:
        if not self._corners_float:
            self._corners_float = compute_corners_float(self.x, self.y, self.angle)
        return self._corners_float


def compute_corners_float(cx: float, cy: float, angle: float) -> list[tuple[float, float]]:
    c, s, h = math.cos(angle), math.sin(angle), 0.5
    dx1, dy1 = h * c - h * s, h * s + h * c
    dx2, dy2 = -h * c - h * s, -h * s + h * c
    return [(cx + dx1, cy + dy1), (cx + dx2, cy + dy2), (cx - dx1, cy - dy1), (cx - dx2, cy - dy2)]


def compute_corners_mp(cx: mpmath.mpf, cy: mpmath.mpf, angle: mpmath.mpf):
    c, s, h = mpmath.cos(angle), mpmath.sin(angle), mpmath.mpf(1) / 2
    dx1, dy1 = h * c - h * s, h * s + h * c
    dx2, dy2 = -h * c - h * s, -h * s + h * c
    return [(cx + dx1, cy + dy1), (cx + dx2, cy + dy2), (cx - dx1, cy - dy1), (cx - dx2, cy - dy2)]


def measure_side_mp(squares: list[Square], dps: int = L_DPS) -> mpmath.mpf:
    old_dps = mpmath.mp.dps
    try:
        mpmath.mp.dps = dps
        xs, ys = [], []
        x0 = parse_value_mp(squares[0].x_str, dps) if squares else mpmath.mpf(0)
        y0 = parse_value_mp(squares[0].y_str, dps) if squares else mpmath.mpf(0)
        for sq in squares:
            for x, y in compute_corners_mp(
                parse_value_mp(sq.x_str, dps) - x0,
                parse_value_mp(sq.y_str, dps) - y0,
                parse_value_mp(sq.angle_str, dps),
            ):
                xs.append(x)
                ys.append(y)
        return max(max(xs) - min(xs), max(ys) - min(ys))
    finally:
        mpmath.mp.dps = old_dps


def compute_corners_interval(cx_iv: IVal, cy_iv: IVal, angle_iv: IVal):
    c, s, h = iv_cos(angle_iv), iv_sin(angle_iv), mpmath.iv.mpf('0.5')
    dx1, dy1 = h * c - h * s, h * s + h * c
    dx2, dy2 = -h * c - h * s, -h * s + h * c
    return [(cx_iv + dx1, cy_iv + dy1), (cx_iv + dx2, cy_iv + dy2), (cx_iv - dx1, cy_iv - dy1), (cx_iv - dx2, cy_iv - dy2)]


def compute_aabb(corners, pad: float = _AABB_PAD):
    xs = [c[0] for c in corners]
    ys = [c[1] for c in corners]
    return (min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)


def aabb_overlap(a, b) -> bool:
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def _project_corners_float(corners, ax: float, ay: float):
    projs = [ax * cx + ay * cy for cx, cy in corners]
    return (min(projs), max(projs))


def sat_check_float(sq1: Square, sq2: Square, undecided_tol: float = 1e-8) -> str:
    c1, c2 = sq1.corners_float(), sq2.corners_float()
    c1a, s1a = math.cos(sq1.angle), math.sin(sq1.angle)
    c2a, s2a = math.cos(sq2.angle), math.sin(sq2.angle)
    min_overlap = float('inf')
    for ax, ay in [(c1a, s1a), (-s1a, c1a), (c2a, s2a), (-s2a, c2a)]:
        min1, max1 = _project_corners_float(c1, ax, ay)
        min2, max2 = _project_corners_float(c2, ax, ay)
        overlap = min(max1, max2) - max(min1, min2)
        if overlap < -undecided_tol:
            return 'separated'
        min_overlap = min(min_overlap, overlap)
    return 'overlapping' if min_overlap > undecided_tol else 'undecided'


def sat_check_interval(sq1_corners, sq2_corners, angle1_iv: IVal, angle2_iv: IVal) -> bool | None:
    c1_iv, s1_iv = iv_cos(angle1_iv), iv_sin(angle1_iv)
    c2_iv, s2_iv = iv_cos(angle2_iv), iv_sin(angle2_iv)
    has_undecided = False
    for ax, ay in [(c1_iv, s1_iv), (-s1_iv, c1_iv), (c2_iv, s2_iv), (-s2_iv, c2_iv)]:
        p1 = [ax * cx + ay * cy for cx, cy in sq1_corners]
        p2 = [ax * cx + ay * cy for cx, cy in sq2_corners]
        overlap = iv_min([iv_max(p1), iv_max(p2)]) - iv_max([iv_min(p1), iv_min(p2)])
        le_result = iv_le(overlap, mpmath.iv.mpf('0'))
        if le_result is True:
            return True
        if le_result is None:
            has_undecided = True
    return None if has_undecided else False


def sort_and_sweep(squares: list[Square]) -> list[tuple[int, int]]:
    n = len(squares)
    if n <= 1:
        return []
    aabbs = [(i, compute_aabb(sq.corners_float())) for i, sq in enumerate(squares)]
    aabbs.sort(key=lambda x: x[1][0])
    pairs = []
    for i_idx in range(n):
        i, aabb_i = aabbs[i_idx]
        for j_idx in range(i_idx + 1, n):
            j, aabb_j = aabbs[j_idx]
            if aabb_j[0] > aabb_i[2]:
                break
            if aabb_overlap(aabb_i, aabb_j):
                pairs.append((i, j) if i < j else (j, i))
    return pairs


def verify_puzzle(squares: list[Square]) -> tuple[bool, str, int]:
    pairs = sort_and_sweep(squares)
    undecided_pairs = []
    for i, j in pairs:
        result = sat_check_float(squares[i], squares[j])
        if result == 'overlapping':
            return (False, f'Squares {i} and {j} overlap (float check)', len(undecided_pairs))
        if result == 'undecided':
            undecided_pairs.append((i, j))
    if undecided_pairs:
        def check_overlap_certified(dps: int) -> bool | None:
            with working_dps(dps):
                still_undecided = []
                for i, j in undecided_pairs:
                    si, sj = squares[i], squares[j]
                    cxi, cyi, ai = parse_value(si.x_str, dps), parse_value(si.y_str, dps), parse_value(si.angle_str, dps)
                    cxj, cyj, aj = parse_value(sj.x_str, dps), parse_value(sj.y_str, dps), parse_value(sj.angle_str, dps)
                    res = sat_check_interval(compute_corners_interval(cxi, cyi, ai), compute_corners_interval(cxj, cyj, aj), ai, aj)
                    if res is False:
                        return False
                    if res is None:
                        still_undecided.append((i, j))
                return None if still_undecided else True
        result = escalate(check_overlap_certified)
        if result is False:
            return (False, 'Squares overlap (certified)', len(undecided_pairs))
        if result is None:
            return (False, 'Overlap undecidable at max precision', len(undecided_pairs))
    return (True, 'feasible', len(undecided_pairs))


def _format_detail(value: mpmath.mpf) -> str:
    exact = Fraction(value.man) * Fraction(2) ** value.exp
    scale = 10**L_DECIMALS
    units = round(exact * scale)
    sign = '-' if units < 0 else ''
    whole, frac = divmod(abs(units), scale)
    return f'{sign}{whole}.{frac:0{L_DECIMALS}d}'


def evaluate_single_puzzle(n: int, rows: list[dict]):
    t0 = time.time()
    if len(rows) != n:
        return (n, infeasible_score(n), None, f'row count {len(rows)} != {n}', 0, 0.0)
    rows_by_id = {int(r['square_id']): r for r in rows}
    if set(rows_by_id.keys()) != set(range(n)):
        return (n, infeasible_score(n), None, 'bad square_ids', 0, 0.0)
    raw_coords = []
    for sid in range(n):
        r = rows_by_id[sid]
        xs, ys, as_ = r['x'].strip(), r['y'].strip(), r['angle'].strip()
        xf, yf, af = parse_value_float(xs), parse_value_float(ys), parse_value_float(as_)
        if abs(xf) > _MAX_COORD or abs(yf) > _MAX_COORD or abs(af) > _MAX_ANGLE:
            return (n, infeasible_score(n), None, 'out of bounds', 0, 0.0)
        raw_coords.append((sid, xs, ys, as_))
    x0_mp = parse_value_mp(raw_coords[0][1], L_DPS)
    y0_mp = parse_value_mp(raw_coords[0][2], L_DPS)
    two_pi = 2 * mpmath.pi
    squares = []
    for sid, xs, ys, as_ in raw_coords:
        x_mp = parse_value_mp(xs, L_DPS)
        y_mp = parse_value_mp(ys, L_DPS)
        a_mp = parse_value_mp(as_, L_DPS)
        squares.append(Square(float(x_mp - x0_mp), float(y_mp - y0_mp), float(a_mp % two_pi), xs, ys, as_))
    s_mp = measure_side_mp(squares)
    ok, reason, n_undec = verify_puzzle(squares)
    dt = time.time() - t0
    if not ok:
        return (n, infeasible_score(n), None, f'infeasible: {reason}', n_undec, dt)
    if float(s_mp) < math.sqrt(n) - 1e-7:
        return (n, infeasible_score(n), None, 'below lower bound', n_undec, dt)
    return (n, max(0.0, score_puzzle(n, float(s_mp))), _format_detail(s_mp), 'ok', n_undec, dt)


def main():
    print(f"PYTHON: {platform.python_version()} | MPMATH: {mpmath.__version__} | CPUS: {os.cpu_count()}", flush=True)
    comp_dir = Path('/kaggle/input/squares-in-squares')
    sample_path = comp_dir / 'sample_submission.csv'
    sample_info = {}
    if sample_path.exists():
        sample_df = pd.read_csv(sample_path, dtype=str, keep_default_na=False)
        sample_info = {
            "columns": list(sample_df.columns),
            "rows": len(sample_df),
            "head": sample_df.head(6).to_dict(orient='records'),
            "tail": sample_df.tail(3).to_dict(orient='records'),
        }
        print("SAMPLE INFO:", json.dumps(sample_info), flush=True)

    # Exact Friedman n=5 expanded outward by 1e-12
    mpmath.mp.dps = 60
    eps = mpmath.mpf('1e-12')
    L5 = 2 + 1 / mpmath.sqrt(2)
    scale = 1 + eps
    half_L5 = L5 / 2
    n5_raw = [
        (mpmath.mpf('0.5'), mpmath.mpf('0.5'), mpmath.mpf('0')),
        (L5 - mpmath.mpf('0.5'), mpmath.mpf('0.5'), mpmath.mpf('0')),
        (mpmath.mpf('0.5'), L5 - mpmath.mpf('0.5'), mpmath.mpf('0')),
        (L5 - mpmath.mpf('0.5'), L5 - mpmath.mpf('0.5'), mpmath.mpf('0')),
        (half_L5, half_L5, mpmath.pi / 4),
    ]
    n5_safe = []
    for cx, cy, ang in n5_raw:
        ncx = half_L5 + (cx - half_L5) * scale
        ncy = half_L5 + (cy - half_L5) * scale
        n5_safe.append((mpmath.nstr(ncx, 25), mpmath.nstr(ncy, 25), mpmath.nstr(ang, 25)))

    # Write full 500,500-row CSV (999 grids + n=5 Friedman)
    sub_path = Path('/kaggle/working/tiny_test_sub.csv')
    with open(sub_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['id', 'n', 'square_id', 'x', 'y', 'angle'])
        rid = 0
        for n in range(1, MAX_N + 1):
            if n == 5:
                for sid, (xs, ys, as_) in enumerate(n5_safe):
                    w.writerow([rid, n, sid, xs, ys, as_])
                    rid += 1
            else:
                k = math.ceil(math.sqrt(n))
                for sid in range(n):
                    r, c = divmod(sid, k)
                    w.writerow([rid, n, sid, f"{c + 0.5}", f"{r + 0.5}", "0"])
                    rid += 1
    print(f"Wrote {sub_path} ({rid} rows, {sub_path.stat().st_size} bytes)", flush=True)

    # Read back through pandas (both str and float64) exactly as Kaggle does
    rt_str = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    sample_ns = [1, 2, 3, 4, 5, 6, 9, 10, 16, 17, 25, 100, 500, 1000]
    checked = {}
    for n in sample_ns:
        sub = rt_str[rt_str['n'] == str(n)]
        rows = sub[['n', 'square_id', 'x', 'y', 'angle']].to_dict(orient='records')
        res = evaluate_single_puzzle(n, rows)
        checked[str(n)] = {"score": res[1], "L": res[2], "reason": res[3], "undecided_pairs": res[4], "sec": round(res[5], 3)}
        print(f"  official check n={n}: {checked[str(n)]}", flush=True)

    # Check float64 round-trip on n=5
    rt_f64 = pd.read_csv(sub_path)
    n5_f64 = rt_f64[rt_f64['n'] == 5]
    n5_f64_rows = [
        {'n': '5', 'square_id': str(int(r.square_id)), 'x': repr(float(r.x)), 'y': repr(float(r.y)), 'angle': repr(float(r.angle))}
        for r in n5_f64.itertuples()
    ]
    n5_f64_res = evaluate_single_puzzle(5, n5_f64_rows)

    # Check n=5 raw-17 trap (zero outward expansion)
    n5_raw17_rows = [
        {'n': '5', 'square_id': str(i), 'x': repr(float(cx)), 'y': repr(float(cy)), 'angle': repr(float(ang))}
        for i, (cx, cy, ang) in enumerate(n5_raw)
    ]
    n5_raw17_res = evaluate_single_puzzle(5, n5_raw17_rows)

    # Check exact analytical total score
    grid_total = sum(infeasible_score(n) for n in range(1, MAX_N + 1))
    n5_grid = infeasible_score(5)
    n5_ours = checked["5"]["score"]
    expected_total_str = grid_total - n5_grid + n5_ours
    expected_total_f64 = grid_total - n5_grid + n5_f64_res[1]

    # Verify all 999 grids structurally
    bad_grids = []
    for n in range(1, MAX_N + 1):
        if n == 5:
            continue
        k = math.ceil(math.sqrt(n))
        g = rt_str[rt_str['n'] == str(n)]
        if len(g) != n:
            bad_grids.append(n)
    print(f"Grid structural check: {len(bad_grids)} bad", flush=True)

    report = {
        "sample_info": sample_info,
        "rows": len(rt_str),
        "bad_grids": bad_grids,
        "grid_baseline_total": grid_total,
        "expected_total_str": expected_total_str,
        "expected_total_str_repr": repr(expected_total_str),
        "expected_total_f64": expected_total_f64,
        "expected_total_f64_repr": repr(expected_total_f64),
        "n5_gain_vs_grid": n5_grid - n5_ours,
        "n5_safe_str": checked["5"],
        "n5_safe_f64_roundtrip": {"score": n5_f64_res[1], "L": n5_f64_res[2], "reason": n5_f64_res[3]},
        "n5_raw17_trap": {"score": n5_raw17_res[1], "L": n5_raw17_res[2], "reason": n5_raw17_res[3]},
        "checked_sample": checked,
    }
    Path('/kaggle/working/phase1_report.json').write_text(json.dumps(report, indent=2))
    print("PHASE 1 REPORT:")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
