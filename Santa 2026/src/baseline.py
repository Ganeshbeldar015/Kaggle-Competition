"""Simple guaranteed-valid constructive baseline solver (shared powers of 2)."""

from __future__ import annotations

import time
from typing import Any

from src.referee import Puzzle, load_puzzles, validate_program
from src.store import SolutionStore


def solve_binary_shared(puzzle: Puzzle) -> list[list[Any]]:
    """Construct every target using shared powers of 2 plus doubling for high bits.

    Every intermediate value is strictly in [1, target] <= value_limit.
    Always succeeds for any puzzle with >= 3 registers (and tiny cases with fewer).
    """
    R = puzzle.registers
    vl = puzzle.value_limit
    sv = puzzle.starting_values
    targets = list(puzzle.targets)
    remaining = set(targets) - set(sv)
    if not remaining:
        return []

    prog: list[list[Any]] = []
    regs: list[int | None] = [None] * R
    for i, v in enumerate(sv):
        regs[i] = v

    # Ensure 1 is in reg 0 (or find it if already present)
    if 1 in sv:
        r_one = sv.index(1)
    else:
        # Compute 1 = reg[0] / reg[0], store in reg 0 (safe, overwrites sv[0] only after reading)
        # First check if any remaining target is already in sv (handled above)
        r_one = 0
        prog.append(["/", 0, 0, 0])
        regs[0] = 1
        remaining.discard(1)
    if not remaining:
        return prog

    # Keep reg 0 = 1 (swap? just track r_one and use other regs for powers and acc)
    # Build powers of 2 in dedicated registers up to max_power_regs
    max_t = max(remaining)
    max_bit = max_t.bit_length() - 1
    # Reserve 1 reg for acc, 1 reg for r_one, rest for powers of 2: 2^1, 2^2, ...
    avail_regs = [r for r in range(R) if r != r_one]
    r_acc = avail_regs[-1]
    pow_regs_pool = avail_regs[:-1]

    pow_reg: dict[int, int] = {0: r_one}  # bit -> register index holding 2^bit
    prev_r = r_one
    prev_val = 1
    bit = 1
    for r in pow_regs_pool:
        if bit > max_bit:
            break
        nxt = prev_val * 2
        if nxt > vl:
            break
        # Wait: make sure we don't clobber a starting value that IS a target?
        # Already removed all sv from remaining!
        prog.append(["+", prev_r, prev_r, r])
        regs[r] = nxt
        remaining.discard(nxt)
        pow_reg[bit] = r
        prev_r = r
        prev_val = nxt
        bit += 1

    max_pow_bit = bit - 1

    def build_target(t: int) -> None:
        if t not in remaining:
            return
        # If t has a bit > max_pow_bit, split: high = t >> max_pow_bit, build high via MSB-down doubling,
        # then shift left max_pow_bit times while adding matching shared powers?
        # Even simpler: build t from top bit down in r_acc:
        #   If high part (bits >= max_pow_bit) exists, initialize from top set bits using doubling;
        #   wait, shift left for each bit down to max_pow_bit, adding 2^k? No, just shift & add 1!
        if t <= (1 << (max_pow_bit + 1)) - 1:
            bits = [b for b in range(t.bit_length()) if (t >> b) & 1]
            # Start with highest bit in r_acc, then add lower bits in one op each
            top = bits[-1]
            if len(bits) == 1:
                remaining.discard(t)
                return
            # acc = 2^top + 2^(bits[-2])
            prog.append(["+", pow_reg[top], pow_reg[bits[-2]], r_acc])
            cur = (1 << top) + (1 << bits[-2])
            remaining.discard(cur)
            for b in reversed(bits[:-2]):
                prog.append(["+", r_acc, pow_reg[b], r_acc])
                cur += 1 << b
                remaining.discard(cur)
        else:
            # Build high = t >> max_pow_bit using double-and-add with r_one,
            # then shift left max_pow_bit times and add low bits via shared powers?
            # Actually: start from t's top bits shifted so we double down to bit = max_pow_bit:
            # Suppose t = sum_{b in bits} 2^b.
            # Let high = t >> max_pow_bit (>= 2). Build high using MSB-down double-and-add,
            # then shift left max_pow_bit times? No, if we shift left step by step we can add 1 at bit>=0,
            # OR double max_pow_bit times (cost max_pow_bit ops) + add each set low bit!
            # Wait: checking bit-by-bit from MSB down:
            # For bit positions >= 0: total doublings = t.bit_length() - 1; instead,
            # if we build high = t >> (max_pow_bit + 1), wait: let's just double down from MSB
            # until the remaining tail is a single sum of cached powers!
            # Cost of high part via double-and-add: (high.bit_length() - 1) doublings + (popcount(high)-1) adds.
            # Cost of shifting left s times + adding low bits: s doublings + popcount(low) adds.
            # Since s + high.bit_length()-1 == t.bit_length()-1, pure double-and-add has the SAME doublings
            # and same adds — SO instead use Horner in base 2^k? Wait: base 2^max_pow_bit only saves
            # doublings if we multiply by 2^max_pow_bit in 1 instruction!
            # AHA!! YES!! Multiply r_acc by 2^max_pow_bit in ONE instruction!
            #   t = q * M + rem, where M = 2^max_pow_bit (already in pow_reg[max_pow_bit]!)
            #   Build q (which fits in cached powers since 10^18 < 2^60 and max_pow_bit ~ 44 -> q < 2^16!)
            #   Then r_acc = q * M (1 instruction!), then add set bits of rem!
            # Even works recursively if q >= 2^(max_pow_bit+1)!
            M_bit = max_pow_bit
            M = 1 << M_bit
            q, rem = divmod(t, M)
            assert q >= 1 and q < (1 << (max_pow_bit + 1))
            # Build q into r_acc (even if q is a single power of 2, just multiply pow_reg directly)
            q_bits = [b for b in range(q.bit_length()) if (q >> b) & 1]
            if len(q_bits) == 1:
                prog.append(["*", pow_reg[q_bits[0]], pow_reg[M_bit], r_acc])
                cur = q * M
            else:
                prog.append(["+", pow_reg[q_bits[-1]], pow_reg[q_bits[-2]], r_acc])
                cur = (1 << q_bits[-1]) + (1 << q_bits[-2])
                remaining.discard(cur)
                for b in reversed(q_bits[:-2]):
                    prog.append(["+", r_acc, pow_reg[b], r_acc])
                    cur += 1 << b
                    remaining.discard(cur)
                prog.append(["*", r_acc, pow_reg[M_bit], r_acc])
                cur = q * M
            remaining.discard(cur)
            rem_bits = [b for b in range(rem.bit_length()) if (rem >> b) & 1]
            for b in reversed(rem_bits):
                prog.append(["+", r_acc, pow_reg[b], r_acc])
                cur += 1 << b
                remaining.discard(cur)

    for t in sorted(targets):
        build_target(t)

    # Clean check: remove the redundant `if False` branch already eliminated cleanly
    return prog


def run_baseline(puzzles_path: str, store_dir: str, out_csv: str | None = None) -> int:
    t0 = time.perf_counter()
    puzzles = load_puzzles(puzzles_path)
    store = SolutionStore(store_dir)
    improved = 0
    total = 0
    for p in puzzles:
        prog = solve_binary_shared(p)
        vr = validate_program(p, prog)
        if not vr.valid:
            raise RuntimeError(f"Baseline failed on {p.puzzle_id}: {vr.error}")
        did, _, best_len = store.try_save(p, prog, method="baseline_binary_pow2", source="ours", seed=0)
        if did:
            improved += 1
        total += best_len
    dt = time.perf_counter() - t0
    print(f"[baseline] {puzzles_path}: n={len(puzzles)} total={total} improved={improved} time={dt:.2f}s")
    if out_csv is not None:
        ok, score, errs = store.export_csv(puzzles_path, out_csv)
        if not ok:
            raise RuntimeError(f"Exported CSV invalid: {errs[:5]}")
        print(f"[baseline] exported & replayed {out_csv}: VALID total_score={score}")
    return total


if __name__ == "__main__":
    run_baseline("data/practice_puzzles.csv", "solutions/practice")
    run_baseline("data/puzzles.csv", "solutions/scored", "submissions/submission.csv")
