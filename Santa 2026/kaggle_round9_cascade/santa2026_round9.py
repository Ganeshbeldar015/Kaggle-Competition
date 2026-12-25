#!/usr/bin/env python3
"""
Santa 2026 Round 8: Immediate Cascade on Just-Changed 123,794 Puzzles (scored_0787, scored_0258)
  + freshly-changed scored_0379 & scored_0608 (all peak<=45 except scored_0258).
Mounts ozertuu/santa-2026-public-frontier-lb-123-794 (123,794).
Runs ALL 4 orthogonal engines deep:
  1. rb_wrs (4 parallel seeds x 90s each per puzzle)
  2. mega_lns (4 parallel seeds -> V seed sets)
  3. hyperwalk (4 parallel diverse configs x 300s each per puzzle, seeded w/ variants + mega_lns)
  4. elf_block_rebuild (4 parallel salts x 15s each)
  5. Immediate auto-cascade whenever a puzzle drops by >=1!
Strict arbitrary-precision Python replay before saving /kaggle/working/submission.csv.
"""
import csv, glob, hashlib, json, os, subprocess, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

csv.field_size_limit(10 * 1024 * 1024)
WORK = Path("/kaggle/working")
OUT_CSV = WORK / "submission.csv"
BIN_DIR = WORK / "bin"
BIN_DIR.mkdir(parents=True, exist_ok=True)
T0 = time.time()
MAX_SECONDS = 75 * 60
VALID_OPS = {"+", "-", "*", "/"}

# Priority: the 2 puzzles that JUST broke 123,796 -> 123,794!
TARGET_IDS = ["scored_0093", "scored_0224", "scored_0671", "scored_0411"]
HW_CFGS = [
    ("GEO_WIDE",  ["--pu0", "0.060", "--pu1", "0.00010", "--cycles", "5", "--rb", "0.80", "--deep", "0.50", "--sched-tries", "40", "--sched-iters", "240000"]),
    ("GEO_COOL",  ["--pu0", "0.030", "--pu1", "0.00005", "--cycles", "3", "--rb", "0.85", "--deep", "0.50", "--sched-tries", "40", "--sched-iters", "240000"]),
    ("CAP4_HOT",  ["--cap", "4", "--T", "0.30", "--rb", "0.80", "--deep", "0.45", "--sched-tries", "40", "--sched-iters", "240000"]),
    ("CAP2_DEEP", ["--cap", "2", "--T", "0.22", "--rb", "0.88", "--deep", "0.55", "--sched-tries", "40", "--sched-iters", "240000"]),
]


def find_file(name: str) -> str:
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if not hits: raise FileNotFoundError(name)
    return hits[0]


def load_puzzles(path: str) -> dict:
    out = {}
    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pid = row["id"]
            st = [int(x) for x in json.loads(row["starting_values"])]
            tg = [int(x) for x in json.loads(row["targets"])]
            out[pid] = {
                "id": pid, "starts": st, "targets": tg, "sorted_targets": sorted(set(tg)),
                "target_set": frozenset(tg), "limit": int(row["value_limit"]), "regs": int(row["registers"]),
            }
    return out


def verify_program(puz: dict, prog) -> int:
    if not isinstance(prog, list) or len(prog) > 4096: raise ValueError("bad len")
    limit, nregs = puz["limit"], puz["regs"]
    regs = [None] * nregs; seen = set()
    for i, v in enumerate(puz["starts"]): regs[i] = v; seen.add(v)
    for ins in prog:
        if not isinstance(ins, list) or len(ins) != 4: raise ValueError("bad ins")
        op, i, j, d = ins
        if op not in VALID_OPS or type(i) is not int or type(j) is not int or type(d) is not int: raise ValueError("bad types")
        if not (0 <= i < nregs and 0 <= j < nregs and 0 <= d < nregs): raise ValueError("bad reg")
        a, b = regs[i], regs[j]
        if a is None or b is None: raise ValueError("undef")
        if op == "+": v = a + b
        elif op == "-": v = a - b
        elif op == "*": v = a * b
        else:
            if b == 0 or a % b != 0: raise ValueError("div")
            v = a // b
        if v < 1 or v > limit: raise ValueError("range")
        regs[d] = v; seen.add(v)
    if not puz["target_set"].issubset(seen): raise ValueError("missing targets")
    return len(prog)


def vhash(puz: dict, prog) -> str:
    regs = [None] * puz["regs"]
    for i, v in enumerate(puz["starts"]): regs[i] = v
    tset, sset = puz["target_set"], set(puz["starts"])
    vals = set()
    for op, i, j, d in prog:
        a, b = regs[i], regs[j]
        v = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a // b
        regs[d] = v
        if v not in tset and v not in sset: vals.add(v)
    return hashlib.blake2b(",".join(map(str, sorted(vals))).encode(), digest_size=10).hexdigest()


def enc(puz: dict, prog) -> str:
    lines = [
        f"P {puz['id']} {len(puz['starts'])} " + " ".join(map(str, puz["starts"])),
        f"{len(puz['targets'])} " + " ".join(map(str, puz["targets"])),
        f"{puz['limit']} {puz['regs']} {len(prog)}",
    ]
    lines += [f"{op} {i} {j} {d}" for op, i, j, d in prog]
    return "\n".join(lines) + "\n"


def parse_r_and_v(stdout: str, pid: str):
    r_best, v_list = None, []
    lines = stdout.splitlines(); i, n = 0, len(lines)
    while i < n:
        p = lines[i].split()
        if len(p) >= 4 and p[0] in ("R", "V") and p[1] == pid:
            try: m = int(p[3])
            except ValueError: i += 1; continue
            if i + m < n:
                pr, ok = [], True
                for j in range(1, m + 1):
                    t = lines[i + j].split()
                    if len(t) != 4: ok = False; break
                    try: pr.append([t[0], int(t[1]), int(t[2]), int(t[3])])
                    except ValueError: ok = False; break
                if ok:
                    if p[0] == "R":
                        if r_best is None or len(pr) < len(r_best): r_best = pr
                    else:
                        v_list.append(pr)
                i += m + 1; continue
        i += 1
    return r_best, v_list


def save_csv(puzzles: dict, best: dict, path: Path):
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "program"])
        for pid in sorted(puzzles):
            cell = json.dumps(best[pid], separators=(",", ":"))
            if len(cell.encode("utf-8")) > 131072: raise ValueError(f"{pid} > 128 KiB")
            w.writerow([pid, cell])
    os.replace(tmp, path)


def compile_cpp(src: str, out: Path, std="c++17") -> bool:
    for s in [std, "c++20"]:
        r = subprocess.run(["g++", "-O3", f"-std={s}", src, "-o", str(out)], capture_output=True, text=True)
        if r.returncode == 0:
            print(f"[compile] OK ({s}): {out.name}", flush=True)
            return True
        print(f"[compile] FAIL ({s}) {out.name}: {r.stderr[-300:]}", flush=True)
    return False


def main():
    print("=== Santa 2026 Round 9: Just-Changed Cascade (scored_0093, scored_0224) (scored_0787, scored_0258, ...) ===", flush=True)
    puzzles = load_puzzles(find_file("puzzles.csv"))
    best = {}
    tset = set(TARGET_IDS)
    variants = {pid: [] for pid in TARGET_IDS}
    vh = {pid: set() for pid in TARGET_IDS}

    for path in sorted(glob.glob("/kaggle/input/**/*.csv", recursive=True)):
        if any(s in path for s in ["puzzles.csv", "sample_submission.csv", "forensic", "anneal_by_size"]): continue
        try:
            with open(path, "r", encoding="utf-8", newline="") as f:
                rdr = csv.reader(f); hdr = next(rdr, None)
                if not hdr or "id" not in hdr or "program" not in hdr: continue
                ii, ip = hdr.index("id"), hdr.index("program")
                for row in rdr:
                    if len(row) <= max(ii, ip): continue
                    pid = row[ii].strip()
                    if pid not in puzzles: continue
                    try: pr = json.loads(row[ip]); L = verify_program(puzzles[pid], pr)
                    except Exception: continue
                    if pid not in best or L < len(best[pid]): best[pid] = pr
                    if pid in tset and L <= len(best[pid]) + 4 and len(variants[pid]) < 16:
                        h = vhash(puzzles[pid], pr)
                        if h not in vh[pid]: vh[pid].add(h); variants[pid].append(pr)
        except Exception:
            pass


    # Verified 123,794 overrides from public ozertuu/santa-2026-public-frontier-lb-123-794
    for _pid, _pr in {"scored_0093":[["+",2,2,5],["-",5,0,6],["-",4,6,7],["*",0,7,8],["*",8,0,9],["+",9,9,10],["+",10,0,11],["+",5,11,12],["+",12,10,13],["+",5,13,14],["-",11,4,11],["+",11,14,15],["+",15,7,16],["*",4,16,17],["-",17,15,18],["*",10,0,19],["*",10,19,20],["+",15,20,21],["*",2,6,22],["+",20,21,21],["*",22,21,21],["+",15,22,23],["+",23,21,23],["+",19,2,23],["+",23,18,18],["+",18,2,24],["*",8,24,25],["+",9,18,25],["*",0,25,26],["*",26,6,26],["/",18,6,18],["+",16,0,26],["*",26,18,26],["*",5,18,26],["-",26,3,3],["+",11,3,11],["*",7,4,4],["*",4,11,11],["*",19,3,3],["+",7,8,3],["-",3,5,5],["/",26,6,8],["-",25,8,11],["+",11,15,15],["-",15,5,5],["*",5,20,5],["-",17,1,1],["+",1,8,1],["-",1,0,1],["+",12,11,1],["+",14,8,1],["+",1,22,5],["+",1,8,5],["-",5,13,5],["-",5,9,8],["*",0,8,8],["+",8,12,13],["-",13,1,1],["*",6,1,1],["+",7,1,1],["+",8,21,1],["*",4,1,1],["/",10,0,4],["-",19,4,7],["*",19,7,8],["-",1,8,1],["/",1,2,1],["-",11,0,0],["*",0,16,1],["+",8,1,1],["-",26,23,1],["+",1,0,0],["-",26,17,0],["+",26,0,1],["*",4,1,1],["-",26,14,1],["*",9,1,2],["-",13,1,1],["+",6,13,1],["+",3,1,2],["+",2,24,3],["+",5,7,4],["*",7,4,4],["-",4,3,4],["-",2,11,4],["+",6,4,4],["+",12,4,5],["*",5,20,5],["*",6,0,0],["-",0,4,0],["*",10,0,0],["+",2,3,0],["*",10,9,0],["+",0,1,1],["*",0,18,0]],"scored_0224":[["*",0,0,2],["/",0,0,3],["*",1,0,4],["+",3,3,5],["-",0,3,3],["+",5,5,6],["-",0,5,7],["+",3,2,2],["*",6,6,8],["-",1,6,1],["-",2,5,9],["*",2,8,10],["+",4,2,11],["*",8,8,12],["+",1,11,13],["*",1,12,14],["*",7,9,15],["*",10,0,16],["-",2,12,17],["+",12,0,18],["*",12,12,19],["-",14,7,20],["+",3,14,14],["*",1,16,1],["*",18,7,21],["+",8,19,22],["+",12,19,19],["*",20,6,23],["-",21,12,24],["*",22,6,25],["-",23,22,26],["+",4,22,27],["+",23,6,28],["+",17,23,29],["*",27,24,24],["-",25,3,3],["*",14,25,30],["*",3,25,31],["+",17,25,32],["*",26,32,33],["-",26,14,34],["-",27,20,20],["-",10,27,27],["*",28,11,28],["*",3,29,10],["+",18,29,29],["+",21,24,18],["*",3,7,35],["+",3,12,12],["+",30,2,36],["-",30,2,30],["-",31,4,4],["-",34,7,31],["+",34,19,34],["+",0,20,20],["*",14,27,36],["+",28,16,16],["+",22,10,10],["*",29,5,22],["*",29,25,28],["*",2,29,29],["-",35,0,2],["-",12,6,37],["+",7,12,38],["-",12,7,39],["-",4,9,9],["+",31,11,11],["-",16,31,16],["-",33,34,33],["+",19,34,40],["-",34,38,34],["*",20,23,23],["+",3,20,3],["+",15,20,20],["+",36,32,41],["-",36,17,36],["+",10,24,24],["-",22,17,10],["/",28,8,8],["+",29,16,42],["*",2,7,7],["+",26,37,2],["*",11,37,42],["*",19,37,43],["-",40,37,37],["*",17,38,38],["+",4,9,9],["-",11,14,11],["-",40,3,44],["-",36,34,34],["-",23,12,23],["-",3,6,45],["*",26,3,3],["*",17,20,20],["-",41,18,41],["*",10,21,21],["+",8,12,12],["+",41,9,9],["*",44,27,27],["-",31,44,31],["-",20,44,20],["*",13,44,44],["-",16,23,23],["+",14,45,16],["*",19,45,45],["-",3,39,3],["/",21,6,19],["+",28,12,12],["+",3,9,9],["+",11,27,27],["-",22,31,11],["*",31,37,37],["-",31,17,17],["+",44,15,15],["*",16,0,44],["+",16,11,16],["+",3,27,27],["+",19,24,24],["-",9,39,39],["*",17,11,11],["+",17,42,42],["-",15,34,34],["+",36,15,15],["+",4,44,4],["*",16,25,25],["-",27,7,7],["-",24,40,40],["-",11,2,2],["-",11,13,13],["-",34,32,32],["+",34,0,34],["-",25,15,15],["-",4,35,35],["-",25,37,37],["-",25,21,21],["+",7,30,25],["-",40,0,0],["+",16,2,2],["-",13,45,45],["-",21,32,32],["+",15,38,15],["-",23,35,23],["-",21,43,43],["-",32,29,32],["-",15,5,5],["-",37,32,37],["+",33,32,32],["-",37,30,30],["+",32,44,44],["-",30,2,2],["+",29,2,29],["+",33,2,2],["-",40,29,40],["-",15,29,29],["+",2,18,18],["-",40,14,14],["*",29,6,6],["+",38,18,18],["-",14,22,22],["-",6,35,35],["-",18,1,1],["-",7,22,7],["-",22,8,8],["+",41,8,8]],"scored_0787":[["+",0,1,1],["+",0,1,3],["+",3,3,4],["-",1,2,5],["-",4,5,6],["+",2,2,2],["-",6,2,7],["-",1,7,8],["-",7,8,9],["*",9,1,10],["*",0,0,11],["+",11,10,12],["+",1,12,13],["*",13,6,14],["-",14,11,15],["+",2,14,16],["-",14,0,17],["+",17,16,18],["-",17,3,17],["*",4,2,18],["*",18,17,17],["+",5,18,17],["+",13,17,19],["*",19,1,1],["*",5,6,20],["-",15,20,21],["*",7,19,22],["+",21,22,22],["-",22,0,0],["/",0,5,5],["*",20,13,13],["-",13,5,13],["*",7,5,13],["+",5,20,13],["*",19,13,13],["-",0,1,0],["+",0,13,1],["*",12,17,1],["+",1,13,1],["+",3,5,1],["-",1,18,5],["*",6,5,5],["+",7,0,0],["*",0,11,5],["-",5,22,5],["*",16,5,11],["*",11,20,11],["+",1,0,11],["*",17,11,13],["+",18,8,17],["-",13,17,13],["*",20,13,13],["-",11,4,11],["+",11,22,13],["*",3,13,13],["-",13,15,13],["+",14,21,13],["/",13,8,13],["*",6,17,6],["-",6,13,13],["-",11,19,15],["+",15,13,17],["-",14,0,0],["-",17,0,0],["-",6,14,6],["-",6,15,15],["+",15,21,18],["*",10,18,10],["+",0,10,0],["*",9,6,0],["-",0,13,0],["+",9,16,6],["+",11,14,9],["-",9,6,9],["+",9,4,4],["*",3,4,3],["+",0,3,3],["+",9,1,1],["+",2,12,1],["-",0,17,0],["+",1,0,2],["-",5,21,2],["*",8,0,0],["+",2,0,0],["*",7,2,0],["+",1,15,0],["*",6,5,0],["+",15,6,0]],"scored_0258":[["/",0,0,2],["+",2,2,3],["+",3,3,4],["*",4,4,5],["+",5,0,6],["-",6,4,7],["-",1,7,8],["+",3,8,9],["*",5,5,10],["-",10,5,11],["*",10,10,12],["-",12,3,13],["+",10,13,14],["-",14,9,15],["*",5,15,16],["*",6,1,17],["*",8,8,18],["-",18,0,19],["-",17,19,20],["/",20,3,21],["-",0,2,22],["+",9,6,23],["*",3,0,24],["-",13,19,25],["/",25,4,26],["+",2,9,27],["-",13,24,28],["+",26,17,29],["+",11,17,30],["+",17,18,31],["+",1,26,1],["*",17,30,30],["-",7,2,32],["+",3,16,33],["-",33,21,34],["*",34,16,34],["-",25,2,35],["-",17,12,36],["*",36,13,37],["-",37,19,38],["*",17,38,17],["+",2,17,17],["*",22,7,22],["+",22,14,14],["*",13,14,13],["+",28,13,13],["*",29,13,13],["+",22,30,38],["-",22,2,2],["*",9,18,39],["+",10,36,40],["*",7,11,41],["+",16,41,42],["*",31,42,31],["-",31,27,43],["*",22,43,44],["-",44,1,44],["*",0,44,0],["+",34,0,0],["*",25,20,34],["*",9,34,34],["*",33,34,33],["*",36,38,34],["+",34,34,38],["*",36,34,34],["-",15,20,36],["*",32,36,45],["*",9,13,13],["-",40,24,24],["-",33,13,13],["*",17,41,13],["*",31,27,27],["+",27,38,27],["-",27,35,46],["-",0,46,0],["+",26,13,13],["+",34,13,13],["+",19,43,13],["+",9,45,34],["*",23,16,43],["+",19,43,46],["-",27,46,27],["-",28,35,28],["+",28,14,47],["*",8,44,44],["+",7,14,14],["-",33,39,33],["*",25,47,33],["*",39,34,44],["-",44,6,44],["*",47,44,44],["+",5,44,44],["*",10,47,10],["*",45,34,34],["+",9,24,44],["*",1,27,27],["-",43,39,27],["+",36,16,36],["*",27,46,46],["+",33,46,46],["-",7,9,9],["*",9,35,47],["*",23,9,9],["+",47,33,33],["-",47,6,6],["+",0,9,0],["+",46,0,0],["*",7,39,0],["*",0,9,9],["*",4,34,47],["-",47,9,9],["*",14,9,9],["+",4,26,26],["*",18,17,47],["+",9,44,9],["*",24,31,9],["*",17,28,17],["-",17,9,9],["-",47,26,17],["+",0,5,47],["-",39,35,39],["-",31,47,31],["/",0,8,0],["+",18,8,8],["+",23,29,23],["*",47,23,47],["+",47,17,17],["+",8,39,47],["*",47,31,31],["*",2,32,47],["-",31,47,31],["+",8,15,31],["-",15,8,8],["-",6,19,15],["*",3,15,15],["-",15,32,32],["*",35,8,35],["+",32,34,34],["*",34,40,34],["+",34,17,17],["+",35,3,3],["*",18,7,17],["+",39,17,17],["+",4,17,4],["-",17,25,34],["-",46,34,35],["-",2,7,7],["+",7,31,46],["+",19,46,47],["+",17,9,9],["*",5,23,17],["+",47,36,23],["*",13,47,47],["+",47,28,47],["+",47,35,35],["-",17,23,17],["*",40,36,35],["*",17,36,47],["+",14,47,14],["-",37,11,47],["*",47,3,3],["+",23,3,3],["+",26,32,3],["+",44,45,23],["*",14,23,14],["*",19,45,19],["-",36,41,36],["*",12,12,41],["+",2,14,2],["*",6,13,2],["+",18,47,14],["-",7,40,7],["+",3,7,3],["+",15,34,18],["*",33,18,18],["-",31,25,34],["*",8,3,40],["*",26,40,26],["-",29,34,40],["-",30,40,30],["-",40,1,1],["*",35,40,40],["+",40,22,22],["*",24,22,22],["+",5,22,5],["*",7,12,5],["-",35,5,5],["*",30,7,24],["*",7,20,7],["*",37,43,37],["+",4,7,40],["+",27,14,27],["+",25,46,25],["-",25,29,45],["-",35,6,35],["+",44,35,35],["+",23,30,44],["+",43,44,43],["+",27,22,22],["*",43,47,27],["+",12,47,12],["-",19,45,19],["*",19,15,19],["+",42,19,19],["*",46,17,17],["+",42,25,42],["*",36,42,43],["+",12,12,12],["+",11,40,11],["*",12,11,11],["-",13,15,12],["*",3,12,12],["+",17,12,12],["+",11,0,0],["-",27,8,8],["-",14,36,11],["-",8,38,13],["+",8,7,15],["+",14,43,17],["*",31,17,17],["+",6,12,6],["+",21,14,6],["+",8,10,8],["-",41,1,1],["+",31,32,8],["-",3,23,3],["-",16,25,10],["*",6,35,6],["+",20,10,10],["*",10,33,10],["-",7,3,3],["*",32,3,3],["+",39,1,1],["+",22,10,7],["+",42,37,7],["-",13,17,10],["+",4,6,4],["-",10,29,10],["+",34,26,10],["+",10,7,7],["-",0,7,0],["-",15,9,7],["-",7,24,7],["-",19,31,9],["-",19,10,9],["-",6,8,6],["+",7,18,6],["+",5,9,5],["+",30,0,0],["-",4,3,0],["+",28,41,0],["-",2,0,2],["*",11,0,0],["-",0,1,0]]}.items():
        _L = verify_program(puzzles[_pid], _pr)
        if _pid not in best or _L < len(best[_pid]):
            best[_pid] = _pr
    assert len(best) == len(puzzles)
    tot_in = sum(len(best[p]) for p in puzzles)
    print(f"IN={tot_in} target_lens={[(p, len(best[p])) for p in TARGET_IDS]}", flush=True)
    save_csv(puzzles, best, OUT_CSV)

    rb_bin = BIN_DIR / "rb_wrs"; ok_rb = compile_cpp(find_file("rb_wrs.cpp"), rb_bin, "c++17")
    ml_bin = BIN_DIR / "mega_lns"; ok_ml = compile_cpp(find_file("mega_lns.cpp"), ml_bin, "c++20")
    hw_bin = BIN_DIR / "hyperwalk"; ok_hw = compile_cpp(find_file("hyperwalk.cpp"), hw_bin, "c++17")
    blk_bin = BIN_DIR / "elf_block_rebuild"; ok_blk = compile_cpp(find_file("elf_block_rebuild.cpp"), blk_bin, "c++17")

    lock = threading.Lock(); wins = []

    def record(tag, pid, prog):
        try: L = verify_program(puzzles[pid], prog)
        except Exception as e:
            print(f"  [{tag}] INVALID {pid}: {e}", flush=True); return False
        with lock:
            old = len(best[pid])
            if L < old:
                best[pid] = prog; wins.append((tag, pid, old, L))
                print(f"  *** WIN [{tag}] {pid}: {old} -> {L} (-{old-L}) ***", flush=True)
                return True
            elif L <= old + 2 and len(variants[pid]) < 20:
                h = vhash(puzzles[pid], prog)
                if h not in vh[pid]: vh[pid].add(h); variants[pid].append(prog)
        return False

    queue = list(TARGET_IDS); rnd = 0
    while queue and (time.time() - T0) < MAX_SECONDS - 180:
        pid = queue.pop(0); rnd += 1
        print(f"\n=== [{rnd}] {pid} len={len(best[pid])} vars={len(variants[pid])} el={time.time()-T0:.0f}s ===", flush=True)
        inp = enc(puzzles[pid], best[pid])
        improved = False

        # 1. Deep rb_wrs (4 parallel seeds x 90s)
        if ok_rb:
            def do_rb(s):
                try:
                    r = subprocess.run([str(rb_bin), "--time", "90", "--maxk", "12", "--beam", "40", "--verbose", "--seed", str(11100 + rnd*31 + s*17)],
                                       input=inp, capture_output=True, text=True, timeout=180)
                except subprocess.TimeoutExpired: return s, None, [], "TIMEOUT"
                rw, vs = parse_r_and_v(r.stdout, pid)
                return s, rw, vs, r.stderr.strip().splitlines()[-1] if r.stderr.strip() else ""
            with ThreadPoolExecutor(max_workers=4) as ex:
                for s, rw, vs, diag in ex.map(do_rb, range(4)):
                    print(f"  [rb_wrs s{s}] {diag}", flush=True)
                    if rw is not None and record(f"rb_s{s}", pid, rw): improved = True
                    for vp in vs: record("rb_v", pid, vp)

        # 2. Deep mega_lns (4 parallel seeds -> V seed sets)
        vlines = []
        if ok_ml:
            def do_ml(s):
                try:
                    r = subprocess.run([str(ml_bin), "48", "20", "3", "8", str(22200 + rnd*19 + s*13)],
                                       input=inp, capture_output=True, text=True, timeout=120)
                except subprocess.TimeoutExpired: return []
                return [ln for ln in r.stdout.splitlines() if ln.startswith(f"V {pid} ")]
            with ThreadPoolExecutor(max_workers=4) as ex:
                for vl in ex.map(do_ml, range(4)): vlines.extend(vl)
            print(f"  [mega_lns] collected {len(vlines)} seed sets", flush=True)

        # 3. Deep hyperwalk (4 parallel diverse chains x 300s, seeded w/ variants + mega_lns!)
        if ok_hw:
            inp_hw = enc(puzzles[pid], best[pid])
            vf = tempfile.NamedTemporaryFile("w", delete=False, suffix=".pfmt")
            for vp in variants[pid][:16]: vf.write(enc(puzzles[pid], vp))
            vf.close()
            sf = None
            extra = ["--variants", vf.name]
            if vlines:
                sf = tempfile.NamedTemporaryFile("w", delete=False, suffix=".vset")
                sf.write("\n".join(vlines[:30]) + "\n"); sf.close()
                extra += ["--seed-sets", sf.name]

            def do_hw(idx_cfg):
                idx, (tag, flags) = idx_cfg
                try:
                    r = subprocess.run([str(hw_bin), "--time", "300", "--seed", str(33300 + rnd*97 + idx*29), "--verbose"] + flags + extra,
                                       input=inp_hw, capture_output=True, text=True, timeout=420)
                except subprocess.TimeoutExpired: return tag, None, "TIMEOUT"
                rw, _ = parse_r_and_v(r.stdout, pid)
                return tag, rw, r.stderr.strip().splitlines()[-1] if r.stderr.strip() else ""
            try:
                with ThreadPoolExecutor(max_workers=4) as ex:
                    for tag, rw, diag in ex.map(do_hw, enumerate(HW_CFGS)):
                        print(f"  [hw {tag}] {diag}", flush=True)
                        if rw is not None and record(f"hw_{tag}", pid, rw): improved = True
            finally:
                for fn in [vf.name] + ([sf.name] if sf else []):
                    try: os.unlink(fn)
                    except OSError: pass

        # 4. Atakan elf_block_rebuild (4 parallel salts x 15s)
        if ok_blk:
            p = puzzles[pid]; t = p["sorted_targets"]; pr = best[pid]
            binp = "\n".join([f"{pid} {p['limit']} {len(p['starts'])} {len(t)} {len(pr)}",
                              " ".join(map(str, p["starts"])), " ".join(map(str, t))] +
                             [f"{op} {a} {b} {d}" for op, a, b, d in pr]) + "\n"
            def do_blk(s):
                try:
                    r = subprocess.run([str(blk_bin), "16", "96", "14", "3", str(44400 + rnd*23 + s*7), "15000"],
                                       input=binp, capture_output=True, text=True, timeout=60)
                except subprocess.TimeoutExpired: return None
                lines = r.stdout.splitlines()
                if len(lines) < 2: return None
                hd = lines[0].split()
                if hd[0] != pid: return None
                m = int(hd[1])
                if len(lines) < m + 1: return None
                return [[x[0], int(x[1]), int(x[2]), int(x[3])] for x in (ln.split() for ln in lines[1:m+1])]
            with ThreadPoolExecutor(max_workers=4) as ex:
                for bp in ex.map(do_blk, range(4)):
                    if bp is not None and record("blk", pid, bp): improved = True

        if improved:
            save_csv(puzzles, best, OUT_CSV)
            queue.insert(0, pid)  # immediate cascade!

    save_csv(puzzles, best, OUT_CSV)
    seen = set(); final_tot = 0
    with open(OUT_CSV, "r", encoding="utf-8", newline="") as f:
        rdr = csv.DictReader(f); assert rdr.fieldnames == ["id", "program"]
        for row in rdr:
            pid = row["id"]; assert pid not in seen; seen.add(pid)
            final_tot += verify_program(puzzles[pid], json.loads(row["program"]))
    assert len(seen) == len(puzzles)
    (WORK / "summary.json").write_text(json.dumps({
        "in_total": tot_in, "final_total": final_tot, "gain": tot_in - final_tot,
        "wins": wins, "elapsed_sec": round(time.time() - T0, 1),
    }, indent=2), encoding="utf-8")
    print(f"=== FINAL VERIFIED === IN={tot_in} FINAL={final_tot} GAIN={tot_in-final_tot} wins={len(wins)} elapsed={time.time()-T0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
