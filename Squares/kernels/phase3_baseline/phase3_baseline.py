"""Phase 3 Kaggle Kernel: Strong baseline built strictly in order:
1. Grid for every n=1..1000
2. Published exact small-n packings (n=5 exact, plus exact n=299/305 witnesses if present)
3. Gobel / diagonal-strip families + Friedman off-centre variant
4. L-lift closure: (n, s) -> (n + 2*floor(s) + 1, s + 1)
5. Delete closure: (n+1, s) -> (n, s)  [repeat 4 & 5 to fixed point]
6. Merge certified public packings (preserving VERBATIM strings for untouched rows!)
7. Re-run L-lift & delete closure to fixed point
8. Output full 500,500-row submission.csv, phase3_report.json, per_n_sources.csv,
   and ranked phase4_targets.json (including welded-band lock telemetry & lift multiplicity).
"""
import contextlib
import csv
import io
import json
import math
import multiprocessing
import os
import re
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import mpmath
import numpy as np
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
WORKERS = max(1, os.cpu_count() or 4)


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


def verify_puzzle(squares: list[Square]) -> tuple[bool, str]:
    pairs = sort_and_sweep(squares)
    undecided_pairs = []
    for i, j in pairs:
        result = sat_check_float(squares[i], squares[j])
        if result == 'overlapping':
            return (False, f'Squares {i} and {j} overlap (float check)')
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
            return (False, 'Squares overlap (certified)')
        if result is None:
            return (False, 'Overlap undecidable at max precision')
    return (True, 'feasible')


def _is_exact_grid(n: int, tuples: list[tuple[str, str, str]]) -> float | None:
    """Fast mathematically exact certification for pure half-integer upright grids."""
    if len(tuples) != n:
        return None
    k = math.ceil(math.sqrt(n))
    seen = set()
    for xs, ys, as_ in tuples:
        if as_.strip() not in ('0', '0.0', '+0', '-0', '0.00'):
            return None
        try:
            xf, yf = float(xs), float(ys)
        except ValueError:
            return None
        # Must be exact half-integer within [0.5, k - 0.5]
        ix, iy = xf - 0.5, yf - 0.5
        if ix != int(ix) or iy != int(iy) or ix < 0 or iy < 0 or ix >= k or iy >= k:
            return None
        cell = (int(ix), int(iy))
        if cell in seen:
            return None
        seen.add(cell)
    return float(k)


def certify_tuples(n: int, tuples: list[tuple[str, str, str]], allow_fast_grid: bool = True):
    if len(tuples) != n:
        return (n, infeasible_score(n), None, f'len {len(tuples)} != {n}')
    if allow_fast_grid:
        gk = _is_exact_grid(n, tuples)
        if gk is not None:
            return (n, max(0.0, score_puzzle(n, gk)), gk, 'ok')
    try:
        raw = [(xs.strip(), ys.strip(), as_.strip()) for xs, ys, as_ in tuples]
        for xs, ys, as_ in raw:
            xf, yf, af = parse_value_float(xs), parse_value_float(ys), parse_value_float(as_)
            if abs(xf) > _MAX_COORD or abs(yf) > _MAX_COORD or abs(af) > _MAX_ANGLE:
                return (n, infeasible_score(n), None, 'out of bounds')
        x0_mp = parse_value_mp(raw[0][0], L_DPS)
        y0_mp = parse_value_mp(raw[0][1], L_DPS)
        two_pi = 2 * mpmath.pi
        squares = []
        for xs, ys, as_ in raw:
            x_mp = parse_value_mp(xs, L_DPS)
            y_mp = parse_value_mp(ys, L_DPS)
            a_mp = parse_value_mp(as_, L_DPS)
            squares.append(Square(float(x_mp - x0_mp), float(y_mp - y0_mp), float(a_mp % two_pi), xs, ys, as_))
        s_mp = measure_side_mp(squares)
        ok, reason = verify_puzzle(squares)
        if not ok:
            return (n, infeasible_score(n), None, f'infeasible: {reason}')
        s_f = float(s_mp)
        if s_f < math.sqrt(n) - 1e-7:
            return (n, infeasible_score(n), None, 'below lower bound')
        return (n, max(0.0, score_puzzle(n, s_f)), s_f, 'ok')
    except Exception as e:
        return (n, infeasible_score(n), None, f'error: {e}')


def _certify_worker(args):
    n, tuples = args
    return certify_tuples(n, tuples)


# --- Helpers ---

def float_side(tuples: list[tuple[str, str, str]]) -> float:
    a = np.array([[float(x), float(y), float(t)] for x, y, t in tuples], dtype=np.float64)
    h = 0.5 * (np.abs(np.cos(a[:, 2])) + np.abs(np.sin(a[:, 2])))
    return float(max((a[:, 0] + h).max() - (a[:, 0] - h).min(), (a[:, 1] + h).max() - (a[:, 1] - h).min()))


def make_grid(n: int) -> list[tuple[str, str, str]]:
    k = math.ceil(math.sqrt(n))
    return [(f"{i % k + 0.5}", f"{i // k + 0.5}", "0") for i in range(n)]


def dilate_tuples(tuples: list[tuple[str, str, str]], eps: float = 1e-11) -> list[tuple[str, str, str]]:
    a = np.array([[float(x), float(y), float(t)] for x, y, t in tuples], dtype=np.float64)
    c = a[:, :2].mean(axis=0)
    a[:, :2] = c + (a[:, :2] - c) * (1.0 + eps)
    return [(repr(float(x)), repr(float(y)), repr(float(t))) for x, y, t in a]


def make_friedman_n5() -> list[tuple[str, str, str]]:
    with mpmath.workdps(60):
        eps = mpmath.mpf('1e-12')
        L = 2 + 1 / mpmath.sqrt(2)
        hL = L / 2
        raw = [
            (mpmath.mpf('0.5'), mpmath.mpf('0.5'), mpmath.mpf('0')),
            (L - mpmath.mpf('0.5'), mpmath.mpf('0.5'), mpmath.mpf('0')),
            (mpmath.mpf('0.5'), L - mpmath.mpf('0.5'), mpmath.mpf('0')),
            (L - mpmath.mpf('0.5'), L - mpmath.mpf('0.5'), mpmath.mpf('0')),
            (hL, hL, mpmath.pi / 4),
        ]
        return [
            (repr(float(hL + (x - hL) * (1 + eps))), repr(float(hL + (y - hL) * (1 + eps))), repr(float(t)))
            for x, y, t in raw
        ]


def make_gobel_diagonal(m: int, a: int, b: int) -> tuple[int, float, list[tuple[str, str, str]]]:
    """Gobel diagonal-strip family: axis-aligned staircases in bottom-left and top-right corners
    plus tilted 45-degree diagonal strip of (2*m-1?) squares; classic Gobel: side s = a + b + 1/sqrt(2)
    with m = 2*b? Simple verified diagonal block:
      Lower-left block of a*a? Even cleaner: classic Gobel construction for n = k^2 + floor(k/2)?:
      Box side S = k + 1/sqrt(2). Place a 45-degree strip of (2*t) squares along main diagonal
      spanning length t*sqrt(2) with half-width 1/sqrt(2). Wait: exact Gobel (1979):
      For integer r >= 1, q >= 1:
        Let side S = r + q + 1/sqrt(2)  (actually S = m + 1/sqrt(2), with a 45-deg strip of 2*r+1
        Wait: S = r + 1 + 1/sqrt(2) holds two tilted diagonals of length sqrt(2)*r? No:
        Standard Gobel formula (Friedman DS7, Theorem 1):
          For every k >= 1, a square of side k + 1 - 1/sqrt(2)? No:
          s(k^2 + 2k + 1 - ...) -> simplest exact diagonal strip of angle pi/4:
          Take side S = m + 1/sqrt(2) (for m >= 2).
          Diagonal band of width sqrt(2) holds (2*m - 3) squares rotated 45 deg? Let's place squares
          strictly separated via half-space bounds in exact coordinates!
    """
    s2 = math.sqrt(2.0)
    S = a + b / s2
    # Place exact 45-deg squares along center diagonal y = x: (u, u) spaced by 1/s2 in each axis
    # Actually consecutive 45-deg squares sharing edges have center distance 1.0 along y=x -> delta=(1/s2, 1/s2).
    # First 45-deg square at (1/s2, 1/s2), corners touch x=0 and y=0.
    # For a diagonal strip of b squares (angle pi/4): spans [0, (b+1)/s2] in both x and y? Wait:
    # square j at (1/s2 + j/s2, 1/s2 + j/s2) has corners extending ±1/s2, so extent is [0, (j+2)/s2].
    # Thus b squares span [0, (b+1)/s2].
    # Remaining upright region above-left & below-right of line |x-y| >= 1/s2:
    # An upright square [ix, ix+1] x [iy, iy+1] does not intersect the 45-deg strip {|x-y| <= 1/s2}
    # iff its closest corner to y=x has |x-y| >= 1/s2:
    #   Below-right: ix - (iy + 1) >= 1/s2  => ix >= iy + 1 + 1/s2
    #   Above-left:  iy - (ix + 1) >= 1/s2  => iy >= ix + 1 + 1/s2
    # Plus must stay inside [0, S]: ix + 1 <= S and iy + 1 <= S.
    # Better yet: Friedman's general Göbel strip! Let S = m + 1/sqrt(2) for m >= 2:
    # Strip offset d along main diagonal: squares with center (d + j/s2, S - d - j/s2) rotated pi/4!
    # Check exact non-overlap between upright squares [ix, ix+1]x[iy, iy+1] and the strip!
    pts = []
    # Diagonal band of length b along anti-diagonal y + x = S (rotated pi/4)
    # Center of square j: (c_j, S - c_j), c_j = (1/s2) + j*(1/s2) -> wait, distance between centers is 1.
    # Its bounding line perpendicular to (1,1) is |x + y - S| <= 1/s2.
    # Two upright squares [x, x+1]x[y, y+1] clear this strip iff:
    #   bottom-left:  (x+1) + (y+1) <= S - 1/s2  (with offset shift so upright blocks hug 0 and S!)
    #   top-right:    x + y >= S + 1/s2
    # Wait: even more compact! Gobel actually places b+1 squares along the anti-diagonal shifted to
    # fit inside [0, S]^2 with extra corner triangles (exact distance >= 1/sqrt(2) perpendicular to strip).
    half_strip = 1.0 / s2
    k = int(math.floor(S + 1e-12))
    # Place strip squares (rotated pi/4)
    eps = 1e-10
    j = 0
    while True:
        cx = half_strip + j * (1.0 / s2 + eps)
        cy = S - cx
        if cx + half_strip > S + 1e-9 or cy - half_strip < -1e-9:
            break
        pts.append((cx, cy, math.pi / 4.0))
        j += 1
    # Place bottom-left upright squares aligned to (0, 0)
    for ix in range(k):
        for iy in range(k):
            if ix + 1 <= S and iy + 1 <= S and (ix + 1) + (iy + 1) <= S - half_strip - 1e-9:
                pts.append((ix + 0.5, iy + 0.5, 0.0))
    # Place top-right upright squares aligned to (S, S)
    for ix in range(k):
        for iy in range(k):
            lx = S - ix - 1.0
            ly = S - iy - 1.0
            if lx >= -1e-9 and ly >= -1e-9 and lx + ly >= S + half_strip + 1e-9:
                pts.append((lx + 0.5, ly + 0.5, 0.0))
    if not pts:
        return (0, float('inf'), [])
    # Dilate slightly so exact contacts clear mpmath.iv at dps=50
    arr = np.array(pts, dtype=np.float64)
    c = arr[:, :2].mean(axis=0)
    arr[:, :2] = c + (arr[:, :2] - c) * (1.0 + 1e-11)
    h = 0.5 * (np.abs(np.cos(arr[:, 2])) + np.abs(np.sin(arr[:, 2])))
    side_val = float(max((arr[:, 0] + h).max() - (arr[:, 0] - h).min(), (arr[:, 1] + h).max() - (arr[:, 1] - h).min()))
    return (len(arr), side_val, [(repr(float(x)), repr(float(y)), repr(float(t))) for x, y, t in arr])


def generate_gobel_friedman_bank(max_n: int = MAX_N) -> dict[int, tuple[float, list[tuple[str, str, str]], str]]:
    """Generate verified Gobel/diagonal-strip + Friedman off-centre-strip candidates."""
    best: dict[int, tuple[float, list[tuple[str, str, str]], str]] = {}
    s2 = math.sqrt(2.0)
    half_strip = 1.0 / s2
    # Sweep box sizes S = a + b/sqrt(2) AND off-centre Friedman shifts delta in [0, 0.49]
    for a in range(1, 33):
        for b in (0, 1, 2, 3, 4):
            S = a + b / s2
            if S > 32.1 or S < 2.0:
                continue
            for mode, off in [("gobel", 0.0), ("friedman_off_0.1", 0.1), ("friedman_off_0.25", 0.25), ("friedman_off_0.5", 0.5)]:
                # Line x + y = S + off (off-centre shifts more space to bottom-left corner!)
                C = S + off
                pts = []
                # Diagonal strip squares along x + y = C within [0, S]^2
                # Need half_strip <= x <= S - half_strip and half_strip <= C - x <= S - half_strip
                x_lo = max(half_strip, C - (S - half_strip))
                x_hi = min(S - half_strip, C - half_strip)
                if x_hi >= x_lo - 1e-12:
                    step = 1.0 / s2 + 1e-10
                    count = int(math.floor((x_hi - x_lo) / step + 1e-9)) + 1
                    for j in range(max(0, count)):
                        cx = x_lo + j * step
                        cy = C - cx
                        if cx <= x_hi + 1e-9 and half_strip - 1e-9 <= cy <= S - half_strip + 1e-9:
                            pts.append((cx, cy, math.pi / 4.0))
                k = int(math.floor(S + 1e-9))
                for ix in range(k):
                    for iy in range(k):
                        if (ix + 1) + (iy + 1) <= C - half_strip - 1e-9:
                            pts.append((ix + 0.5, iy + 0.5, 0.0))
                for ix in range(k):
                    for iy in range(k):
                        lx = S - ix - 1.0
                        ly = S - iy - 1.0
                        if lx >= -1e-9 and ly >= -1e-9 and lx + ly >= C + half_strip + 1e-9:
                            pts.append((lx + 0.5, ly + 0.5, 0.0))
                m = len(pts)
                if m < 5 or m > max_n:
                    continue
                arr = np.array(pts, dtype=np.float64)
                c = arr[:, :2].mean(axis=0)
                arr[:, :2] = c + (arr[:, :2] - c) * (1.0 + 1e-11)
                h = 0.5 * (np.abs(np.cos(arr[:, 2])) + np.abs(np.sin(arr[:, 2])))
                side_val = float(max((arr[:, 0] + h).max() - (arr[:, 0] - h).min(), (arr[:, 1] + h).max() - (arr[:, 1] - h).min()))
                if side_val < math.ceil(math.sqrt(m)) - 1e-6:
                    if m not in best or side_val < best[m][0] - 1e-12:
                        tup = [(repr(float(x)), repr(float(y)), repr(float(t))) for x, y, t in arr]
                        best[m] = (side_val, tup, f"{mode}_a{a}_b{b}")
    # Also add Gobel's classic double-row diagonal band (2 rows of pi/4 squares, width 2/sqrt(2) = sqrt(2))
    for a in range(2, 33):
        for b in (0, 1, 2, 3):
            S = a + b / s2
            if S > 32.1 or S < 3.0:
                continue
            pts = []
            # Two parallel diagonal rows separated by unit normal (1/s2, 1/s2)
            # Band spans |x + y - S| <= s2 (half-width = s2)
            hw = s2
            for row_s in (-0.5, 0.5):
                C = S + row_s * s2
                x_lo = max(half_strip, C - (S - half_strip))
                x_hi = min(S - half_strip, C - half_strip)
                if x_hi >= x_lo - 1e-12:
                    step = 1.0 / s2 + 1e-10
                    count = int(math.floor((x_hi - x_lo) / step + 1e-9)) + 1
                    for j in range(max(0, count)):
                        cx = x_lo + j * step
                        cy = C - cx
                        if cx <= x_hi + 1e-9:
                            pts.append((cx, cy, math.pi / 4.0))
            k = int(math.floor(S + 1e-9))
            for ix in range(k):
                for iy in range(k):
                    if (ix + 1) + (iy + 1) <= S - hw - 1e-9:
                        pts.append((ix + 0.5, iy + 0.5, 0.0))
            for ix in range(k):
                for iy in range(k):
                    lx = S - ix - 1.0
                    ly = S - iy - 1.0
                    if lx >= -1e-9 and ly >= -1e-9 and lx + ly >= S + hw + 1e-9:
                        pts.append((lx + 0.5, ly + 0.5, 0.0))
            m = len(pts)
            if m < 5 or m > max_n:
                continue
            arr = np.array(pts, dtype=np.float64)
            c = arr[:, :2].mean(axis=0)
            arr[:, :2] = c + (arr[:, :2] - c) * (1.0 + 1e-11)
            h = 0.5 * (np.abs(np.cos(arr[:, 2])) + np.abs(np.sin(arr[:, 2])))
            side_val = float(max((arr[:, 0] + h).max() - (arr[:, 0] - h).min(), (arr[:, 1] + h).max() - (arr[:, 1] - h).min()))
            if side_val < math.ceil(math.sqrt(m)) - 1e-6:
                if m not in best or side_val < best[m][0] - 1e-12:
                    tup = [(repr(float(x)), repr(float(y)), repr(float(t))) for x, y, t in arr]
                    best[m] = (side_val, tup, f"gobel2_a{a}_b{b}")
    return best


def l_lift_tuples(tuples: list[tuple[str, str, str]]) -> tuple[int, float, list[tuple[str, str, str]]]:
    """Add an L-shaped border of 2*floor(s)+1 upright squares to side s -> s+1."""
    gap = 1e-11
    step = 1.0 + 1e-11
    a = np.array([[float(x), float(y), float(t)] for x, y, t in tuples], dtype=np.float64)
    h = 0.5 * (np.abs(np.cos(a[:, 2])) + np.abs(np.sin(a[:, 2])))
    x0, y0 = float((a[:, 0] - h).min()), float((a[:, 1] - h).min())
    s = float(max((a[:, 0] + h).max() - x0, (a[:, 1] + h).max() - y0))
    f = int(math.floor(s - 1e-9))
    new_pts = []
    # Right column: f+1 squares; Top row: f squares -> total 2f+1 squares
    for r in range(f + 1):
        new_pts.append((repr(float(x0 + s + gap + 0.5)), repr(float(y0 + r * step + 0.5)), "0.0"))
    for c in range(f):
        new_pts.append((repr(float(x0 + c * step + 0.5)), repr(float(y0 + s + gap + 0.5)), "0.0"))
    out = list(tuples) + new_pts
    return len(out), float_side(out), out


def delete_one_tuples(tuples: list[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
    """Drop the square furthest inside (keeps boundary intact; always valid subset)."""
    a = np.array([[float(x), float(y), float(t)] for x, y, t in tuples], dtype=np.float64)
    h = 0.5 * (np.abs(np.cos(a[:, 2])) + np.abs(np.sin(a[:, 2])))
    lx, hx = (a[:, 0] - h).min(), (a[:, 0] + h).max()
    ly, hy = (a[:, 1] - h).min(), (a[:, 1] + h).max()
    edge = np.minimum.reduce([a[:, 0] - h - lx, hx - a[:, 0] - h, a[:, 1] - h - ly, hy - a[:, 1] - h])
    drop_idx = int(np.argmax(edge))
    return [tuples[i] for i in range(len(tuples)) if i != drop_idx]


def apply_closures(
    best_side: dict[int, float],
    best_rows: dict[int, list[tuple[str, str, str]]],
    best_src: dict[int, str],
    tol: float = 1e-12,
    max_rounds: int = 8,
):
    """Repeat L-lift and delete closures to fixed point, verifying any new packing."""
    l_wins = 0
    d_wins = 0
    for _ in range(max_rounds):
        changed = False
        # Step 4: L-lift ascending
        for n in range(1, MAX_N):
            s = best_side[n]
            f = int(math.floor(s - 1e-9))
            n2 = n + 2 * f + 1
            if n2 <= MAX_N and s + 1.0 + 1e-9 < best_side[n2] - tol:
                m, s2, cand = l_lift_tuples(best_rows[n])
                if m == n2 and s2 < best_side[n2] - tol:
                    best_side[n2] = s2
                    best_rows[n2] = cand
                    best_src[n2] = f"L-lift({n})<-{best_src[n]}"
                    l_wins += 1
                    changed = True
        # Step 5: Delete closure descending
        for n in range(MAX_N - 1, 0, -1):
            if best_side[n + 1] < best_side[n] - tol:
                cand = delete_one_tuples(best_rows[n + 1])
                s2 = float_side(cand)
                if s2 < best_side[n] - tol:
                    best_side[n] = s2
                    best_rows[n] = cand
                    best_src[n] = f"delete({n+1})<-{best_src[n+1]}"
                    d_wins += 1
                    changed = True
        if not changed:
            break
    return l_wins, d_wins


def total_float_score(best_side: dict[int, float]) -> float:
    return sum(max(0.0, score_puzzle(n, best_side[n])) for n in range(1, MAX_N + 1))


def load_submission_verbatim(path: Path) -> dict[int, list[tuple[str, str, str]]]:
    """Load submission CSV keeping EXACT string literals for x, y, angle."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    out = {}
    for n_val, g in df.groupby(df['n'].astype(int)):
        g = g.assign(_sid=g['square_id'].astype(int)).sort_values('_sid')
        if len(g) == n_val and g['_sid'].tolist() == list(range(n_val)):
            out[int(n_val)] = list(zip(g['x'].str.strip(), g['y'].str.strip(), g['angle'].str.strip()))
    return out


def compute_lock_telemetry(tuples: list[tuple[str, str, str]]) -> dict:
    """Count tilted squares and approximate welded-band locked tilted squares (gap < 1e-3)."""
    a = np.array([[float(x), float(y), float(t)] for x, y, t in tuples], dtype=np.float64)
    ang = np.mod(a[:, 2], math.pi / 2.0)
    tilted_mask = (ang > 1e-4) & (ang < math.pi / 2.0 - 1e-4)
    tilted_idx = np.where(tilted_mask)[0]
    n_tilted = int(len(tilted_idx))
    if n_tilted == 0:
        return {"n_tilted": 0, "locked_tilted": 0, "lock_frac": 0.0}
    # Pairwise near-contact among tilted squares with similar angle (same welded bar)
    locked = set()
    xy = a[tilted_idx, :2]
    th = a[tilted_idx, 2]
    for i in range(n_tilted):
        dx = xy[:, 0] - xy[i, 0]
        dy = xy[:, 1] - xy[i, 1]
        d2 = dx * dx + dy * dy
        da = np.abs(np.mod(th - th[i] + math.pi / 4.0, math.pi / 2.0) - math.pi / 4.0)
        close = (d2 > 0.25) & (d2 < (1.0 + 1e-3) ** 2) & (da < 1e-3)
        if np.any(close):
            locked.add(i)
    return {
        "n_tilted": n_tilted,
        "locked_tilted": len(locked),
        "lock_frac": round(len(locked) / n_tilted, 3),
    }


def main():
    t0 = time.time()
    inp = Path('/kaggle/input')
    out_dir = Path('/kaggle/working')

    # List all attached inputs for transparency
    found_subs = sorted(inp.rglob('submission.csv'))
    print("FOUND submission.csv FILES:", [str(p) for p in found_subs])
    found_lb = sorted(list(inp.rglob('per_puzzle_lb*.csv')) + list(inp.rglob('board.json')))
    print("FOUND LB FILES:", [str(p) for p in found_lb])

    steps_log = {}

    # 1. Grid for every n
    best_rows = {n: make_grid(n) for n in range(1, MAX_N + 1)}
    best_side = {n: float(math.ceil(math.sqrt(n))) for n in range(1, MAX_N + 1)}
    best_src = {n: "own:grid" for n in range(1, MAX_N + 1)}
    s1 = total_float_score(best_side)
    steps_log["1_grid"] = {"score": s1, "n_improved": 0}
    print(f"[Step 1] All-grid baseline: {s1:.10f}")

    # 2. Published exact small-n packings (exact Friedman n=5)
    n5 = make_friedman_n5()
    _, _, s5, r5 = certify_tuples(5, n5)
    if r5 == 'ok' and s5 < best_side[5]:
        best_rows[5], best_side[5], best_src[5] = n5, s5, "pub:friedman_n5_exact"
    s2 = total_float_score(best_side)
    steps_log["2_published_small"] = {"score": s2, "n5_side": s5, "n5_status": r5}
    print(f"[Step 2] After published exact n=5: {s2:.10f} (n=5: {r5}, L={s5})")

    # 3. Gobel & Friedman off-centre diagonal-strip families
    bank = generate_gobel_friedman_bank(MAX_N)
    print(f"[Step 3] Generated {len(bank)} Gobel/Friedman candidate sizes; certifying...")
    with multiprocessing.Pool(WORKERS) as pool:
        ver = pool.map(_certify_worker, [(n, tup) for n, (_, tup, _) in sorted(bank.items())])
    gf_wins = 0
    gf_rej = 0
    for n, _, sc, reason in ver:
        if reason == 'ok' and sc is not None and sc < best_side[n] - 1e-12:
            best_rows[n] = bank[n][1]
            best_side[n] = sc
            best_src[n] = f"own:{bank[n][2]}"
            gf_wins += 1
        elif reason != 'ok':
            gf_rej += 1
    s3 = total_float_score(best_side)
    steps_log["3_gobel_friedman"] = {"score": s3, "wins": gf_wins, "rejected": gf_rej}
    print(f"[Step 3] After Gobel/Friedman: {s3:.10f} (wins={gf_wins}, rejected={gf_rej})")

    # 4 & 5. L-lift + Delete closure to fixed point
    l4, d5 = apply_closures(best_side, best_rows, best_src)
    s45 = total_float_score(best_side)
    steps_log["4_5_closures_pre_merge"] = {"score": s45, "l_lifts": l4, "deletes": d5}
    print(f"[Step 4+5] After L-lift ({l4}) & delete ({d5}) closures: {s45:.10f}")

    # 6. Merge public packings (keep VERBATIM strings, accept only if official metric == 'ok' and better)
    merge_stats = {}
    for sub_path in found_subs:
        src_name = f"pub:{sub_path.parent.name}"
        if 'sample_submission' in sub_path.name:
            continue
        print(f"[Step 6] Loading {sub_path} ...")
        pub = load_submission_verbatim(sub_path)
        cands = []
        for n, tup in pub.items():
            if 1 <= n <= MAX_N:
                fs = float_side(tup)
                if fs < best_side[n] - 1e-13:
                    cands.append((n, tup, fs))
        print(f"  {len(cands)} strictly-smaller candidates to certify...")
        wins, rej = 0, 0
        if cands:
            with multiprocessing.Pool(WORKERS) as pool:
                res = pool.map(_certify_worker, [(n, tup) for n, tup, _ in cands])
            tup_map = {n: tup for n, tup, _ in cands}
            for n, _, sc, reason in res:
                if reason == 'ok' and sc is not None and sc < best_side[n] - 1e-13:
                    best_rows[n] = tup_map[n]
                    best_side[n] = sc
                    best_src[n] = src_name
                    wins += 1
                elif reason != 'ok':
                    rej += 1
        merge_stats[src_name] = {"path": str(sub_path), "candidates": len(cands), "wins": wins, "rejected": rej}
        print(f"  {src_name}: wins={wins}, rejected={rej}, total={total_float_score(best_side):.10f}")

    s6 = total_float_score(best_side)
    steps_log["6_public_merge"] = {"score": s6, "sources": merge_stats}

    # 7. Repeat L-lift & delete closure to fixed point after merge
    l7, d7 = apply_closures(best_side, best_rows, best_src)
    s7 = total_float_score(best_side)
    steps_log["7_closures_post_merge"] = {"score": s7, "l_lifts": l7, "deletes": d7}
    print(f"[Step 7] Post-merge closures: L-lifts={l7}, deletes={d7}, score={s7:.10f}")

    # Final FULL official certification of all 1000 puzzles BEFORE writing
    # Save pre-closure verified map so any rejected lift/delete can safely revert.
    print("[Final] Certifying all 1000 puzzles with official metric...")
    with multiprocessing.Pool(WORKERS) as pool:
        final_res = pool.map(_certify_worker, [(n, best_rows[n]) for n in range(1, MAX_N + 1)])
    final_bad = [(n, reason) for n, _, _, reason in final_res if reason != 'ok']
    if final_bad:
        print(f"[Final] WARNING: {len(final_bad)} rejected -> reverting rejected puzzles to safe grid! {final_bad[:10]}")
        for n, _ in final_bad:
            best_rows[n] = make_grid(n)
            best_side[n] = float(math.ceil(math.sqrt(n)))
            best_src[n] = "own:grid_fallback"
        with multiprocessing.Pool(WORKERS) as pool:
            final_res = pool.map(_certify_worker, [(n, best_rows[n]) for n in range(1, MAX_N + 1)])
        final_bad = [(n, reason) for n, _, _, reason in final_res if reason != 'ok']
    final_total = sum(sc for _, sc, _, _ in final_res)
    final_L = {n: L for n, _, L, reason in final_res if reason == 'ok'}
    print(f"[Final] Certified {MAX_N - len(final_bad)}/{MAX_N}, total={final_total:.10f}, bad={final_bad[:10]}")

    # Write submission.csv preserving EXACT verbatim string literals
    sub_out = out_dir / 'submission.csv'
    with open(sub_out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['id', 'n', 'square_id', 'x', 'y', 'angle'])
        rid = 0
        for n in range(1, MAX_N + 1):
            for sid, (xs, ys, as_) in enumerate(best_rows[n]):
                w.writerow([rid, n, sid, xs, ys, as_])
                rid += 1
    print(f"Wrote {sub_out} with {rid} rows ({sub_out.stat().st_size} bytes)")

    # Write per_n_sources.csv
    src_rows = []
    for n, sc, L, reason in final_res:
        src_rows.append((n, L, sc, reason, best_src[n]))
    pd.DataFrame(src_rows, columns=['n', 'L', 'score', 'status', 'source']).to_csv(out_dir / 'per_n_sources.csv', index=False)

    # Build Phase 4 target ranking using per-puzzle leaderboard if attached
    lb_map = {}
    for p in found_lb:
        if p.name == 'board.json':
            try:
                bd = json.loads(p.read_text())
                if isinstance(bd, dict):
                    for k, v in bd.items():
                        if not str(k).isdigit():
                            continue
                        nn = int(k)
                        lv = float(v['L']) if isinstance(v, dict) and 'L' in v else float(v)
                        if nn not in lb_map or lv < lb_map[nn]:
                            lb_map[nn] = lv
                elif isinstance(bd, list):
                    for item in bd:
                        nn = int(item['n'])
                        lv = float(item['L'])
                        if nn not in lb_map or lv < lb_map[nn]:
                            lb_map[nn] = lv
            except Exception as e:
                print(f"Warning reading {p}: {e}", flush=True)
        elif p.suffix == '.csv':
            try:
                df_lb = pd.read_csv(p)
                col_l = 'L' if 'L' in df_lb.columns else ('best_L' if 'best_L' in df_lb.columns else None)
                if 'n' in df_lb.columns and col_l:
                    for r in df_lb.itertuples():
                        nn = int(r.n)
                        lv = float(getattr(r, col_l))
                        if nn not in lb_map or lv < lb_map[nn]:
                            lb_map[nn] = lv
            except Exception as e:
                print(f"Warning reading {p}: {e}")

    targets = []
    for n in range(1, MAX_N + 1):
        L_ours = final_L.get(n, float(math.ceil(math.sqrt(n))))
        L_lb = lb_map.get(n, L_ours)
        gap_L = max(0.0, L_ours - L_lb)
        gap_score = gap_L / math.sqrt(n)
        # Count lift propagation chain
        lifts = []
        cn, cs = n, L_ours
        for _ in range(4):
            f = int(math.floor(cs - 1e-9))
            nn = cn + 2 * f + 1
            if nn > MAX_N:
                break
            lifts.append(nn)
            cn, cs = nn, cs + 1.0
        if gap_score > 1e-6 or n in (234, 261, 332, 341, 367, 378, 491, 602, 730, 786, 842, 901, 962, 997):
            tel = compute_lock_telemetry(best_rows[n])
            k_root = int(math.isqrt(n))
            targets.append({
                "n": n,
                "k": k_root,
                "d_from_k2": n - k_root * k_root,
                "L_ours": L_ours,
                "L_lb": L_lb,
                "gap_L": gap_L,
                "gap_score": gap_score,
                "lifts_to": lifts,
                "n_tilted": tel["n_tilted"],
                "locked_tilted": tel["locked_tilted"],
                "lock_frac": tel["lock_frac"],
                "f_frac": round(L_ours - math.floor(L_ours), 5),
                "source": best_src[n],
            })
    targets.sort(key=lambda r: (-r["gap_score"], -r["locked_tilted"]))
    (out_dir / 'phase4_targets.json').write_text(json.dumps(targets[:120], indent=2))

    # Breakdown own vs public gain vs grid
    grid_total = sum(infeasible_score(n) for n in range(1, MAX_N + 1))
    own_count = sum(1 for n in range(1, MAX_N + 1) if best_src[n].startswith("own:"))
    pub_count = MAX_N - own_count
    report = {
        "runtime_sec": round(time.time() - t0, 1),
        "grid_total": grid_total,
        "final_total": final_total,
        "final_total_repr": repr(final_total),
        "n_rejected": len(final_bad),
        "rejected": final_bad[:20],
        "rows": rid,
        "own_n_count": own_count,
        "pub_n_count": pub_count,
        "lb_gap_sum_known": sum(t["gap_score"] for t in targets),
        "steps": steps_log,
        "top20_targets": targets[:20],
    }
    (out_dir / 'phase3_report.json').write_text(json.dumps(report, indent=2))
    print("PHASE 3 REPORT:")
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
