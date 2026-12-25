#!/usr/bin/env python3
"""
Santa 2026 Round 13 (Kaggle CPU, 4 vCPU): cataluna84 MIT Next-Gen C++20 Engines
  Stage 0: Merge & strictly verify all mounted public CSVs (123,792!).
  Stage 1: min_peak_sched -> decompress peak==48 puzzles FIRST (cuts wall-48 rejections dramatically!).
  Stage 2: d3_warm_collapse -> depth-3 warm collapse on top 60 hardest + freshest puzzles!
  Stage 3: triwalk_v10 -> ALL 20 move classes (LLL hub rewiring, implicit ~103M exact-D2,
           6-op D1*D2+-D1, CF 2-target rebuild, Move 19 soft-reg<=52 rescue, Move 20 pair-collapse,
           generational multi-island memetic crossover with --pool-csvs!) on top 40 hardest + freshest!
  Stage 4: Final strict arbitrary-precision Python replay of /kaggle/working/submission.csv.
Credits: Mayank Bhaskar / cataluna84 (MIT License, Rule B.6(a)) + public dataset authors.
"""
import csv, glob, json, os, shutil, subprocess, time
from pathlib import Path

csv.field_size_limit(10 * 1024 * 1024)
WORK = Path("/kaggle/working")
T0 = time.time()
MAX_SECONDS = 90 * 60
VALID_OPS = {"+", "-", "*", "/"}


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
                "id": pid, "starts": st, "targets": tg,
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


def peak_regs(nr: int, prog) -> int:
    live = [0] * nr; pk = 0
    for op, i, j, d in reversed(prog):
        occ = sum(live) + (0 if live[d] else 1)
        if occ > pk: pk = occ
        live[d] = 0; live[i] = 1; live[j] = 1
    return pk


def save_csv(puzzles: dict, best: dict, path: Path):
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "program"])
        for pid in sorted(puzzles):
            cell = json.dumps(best[pid], separators=(",", ":"))
            if len(cell.encode("utf-8")) > 131072: raise ValueError(f"{pid} > 128 KiB")
            w.writerow([pid, cell])
    os.replace(tmp, path)


def merge_cand(tag: str, cand_csv: Path, puzzles: dict, best: dict, wins: list, tie_lower_peak=False) -> int:
    if not cand_csv.exists(): return 0
    gain = 0; decomp = 0
    with open(cand_csv, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pid = row["id"]
            if pid not in puzzles: continue
            try: pr = json.loads(row["program"]); L = verify_program(puzzles[pid], pr)
            except Exception: continue
            old = len(best[pid])
            if L < old:
                gain += old - L
                wins.append((tag, pid, old, L))
                print(f"  *** WIN [{tag}] {pid}: {old} -> {L} (-{old-L}) ***", flush=True)
                best[pid] = pr
            elif tie_lower_peak and L == old:
                if peak_regs(puzzles[pid]["regs"], pr) < peak_regs(puzzles[pid]["regs"], best[pid]):
                    best[pid] = pr; decomp += 1
    if tie_lower_peak:
        print(f"  [{tag}] decompressed peak on {decomp} puzzles", flush=True)
    return gain


def main():
    print("=== Santa 2026 Round 13: CPU cataluna84 (min_peak_sched + d3_warm_collapse + triwalk_v10) ===", flush=True)
    puzzles_csv = find_file("puzzles.csv")
    puzzles = load_puzzles(puzzles_csv)

    best = {}
    pool_csvs = []
    for path in sorted(glob.glob("/kaggle/input/**/*.csv", recursive=True)):
        if any(s in path for s in ["puzzles.csv", "sample_submission.csv", "forensic", "anneal_by_size"]): continue
        try:
            with open(path, "r", encoding="utf-8", newline="") as f:
                rdr = csv.reader(f); hdr = next(rdr, None)
                if not hdr or "id" not in hdr or "program" not in hdr: continue
                ii, ip = hdr.index("id"), hdr.index("program")
                ok = 0
                for row in rdr:
                    if len(row) <= max(ii, ip): continue
                    pid = row[ii].strip()
                    if pid not in puzzles: continue
                    try: pr = json.loads(row[ip]); L = verify_program(puzzles[pid], pr)
                    except Exception: continue
                    ok += 1
                    if pid not in best or L < len(best[pid]): best[pid] = pr
                if ok >= 900 and hdr[:2] == ["id", "program"] and ok <= 1000:
                    pool_csvs.append(path)
                    print(f"  [csv] {Path(path).parent.name}/{Path(path).name}: {ok}", flush=True)
        except Exception:
            pass

    for _pid, _pr in {"scored_0265":[["-",2,0,5],["+",3,3,6],["/",3,5,7],["-",3,7,8],["-",2,7,9],["*",8,9,10],["*",8,2,11],["*",0,6,12],["-",12,10,13],["*",12,11,14],["*",1,11,15],["+",8,13,16],["-",16,9,17],["-",8,5,18],["+",0,17,19],["*",7,15,20],["+",16,19,21],["*",17,21,22],["*",1,20,23],["*",5,13,24],["-",24,11,25],["+",17,22,26],["+",23,22,22],["+",24,19,27],["*",22,22,28],["*",5,26,29],["*",26,22,30],["-",27,7,31],["-",30,5,32],["-",11,19,19],["+",23,18,33],["*",17,30,34],["-",29,2,35],["*",30,6,6],["+",5,28,36],["-",31,7,37],["*",2,19,38],["+",32,25,39],["*",19,10,10],["*",17,29,40],["-",32,13,32],["+",10,35,41],["+",0,39,42],["*",0,34,34],["*",17,31,43],["*",7,41,41],["*",31,36,44],["*",37,20,45],["-",43,26,46],["+",17,33,47],["-",44,4,44],["-",45,35,44],["*",23,35,23],["+",30,8,30],["-",10,15,35],["*",1,39,1],["*",35,44,39],["-",43,47,43],["-",34,21,34],["-",33,38,34],["*",38,33,33],["+",18,31,44],["+",41,30,41],["*",29,40,40],["-",1,33,1],["-",43,24,45],["+",26,47,26],["-",41,32,32],["-",32,26,26],["*",4,46,4],["-",40,24,24],["+",2,15,40],["+",46,40,40],["+",39,24,24],["+",26,25,25],["*",21,33,33],["-",14,21,21],["*",35,25,25],["-",41,15,15],["+",8,44,46],["-",36,46,36],["-",21,46,36],["-",36,46,46],["*",36,39,36],["*",40,6,39],["-",39,1,1],["*",26,33,1],["-",1,20,1],["*",40,40,20],["*",43,43,39],["*",43,22,40],["-",32,27,32],["+",31,19,31],["+",0,20,0],["*",38,38,20],["-",33,12,33],["-",1,22,1],["+",39,19,1],["-",40,9,1],["-",4,46,19],["+",39,18,18],["+",27,30,38],["-",18,13,39],["*",31,38,38],["+",40,44,40],["-",6,12,12],["-",1,9,9],["+",10,19,43],["*",13,12,12],["*",6,45,6],["*",21,39,13],["-",13,28,21],["-",4,11,28],["+",9,33,33],["*",37,42,42],["+",23,24,24],["-",0,43,0],["+",8,28,28],["*",34,29,44],["+",16,43,45],["*",27,38,27],["*",7,1,1],["+",31,6,6],["-",33,14,7],["+",5,1,1],["-",0,34,1],["*",28,9,28],["-",0,32,0],["*",20,1,1],["*",19,15,15],["*",39,45,19],["-",44,37,20],["-",12,42,12],["*",34,7,7],["-",44,40,31],["*",32,31,31],["-",6,20,6],["-",22,8,6],["-",12,0,12],["-",29,10,22],["+",11,7,7],["*",22,18,11],["-",7,6,6],["-",1,16,1],["+",38,24,1],["+",38,11,7],["-",6,7,7],["*",14,30,11],["-",21,26,14],["+",13,15,13],["-",31,43,16],["-",28,11,11],["*",3,7,3],["+",17,13,16],["*",34,20,16],["-",11,7,7],["-",19,25,7],["+",36,15,7],["-",3,14,3],["+",27,6,6],["*",2,9,2],["-",16,12,2],["+",13,1,1],["+",7,2,1],["-",3,35,1],["*",8,4,1],["-",1,5,1],["*",10,1,1],["-",0,41,0],["*",43,0,0],["-",0,23,0],["-",0,1,0]],"scored_0625":[["+",0,0,2],["/",2,0,3],["/",0,3,4],["-",1,3,5],["+",0,5,6],["*",6,0,7],["*",7,0,8],["+",0,8,9],["/",9,4,10],["-",7,3,11],["*",10,11,12],["/",12,3,13],["-",13,10,14],["-",14,8,15],["*",15,3,16],["-",16,9,17],["-",17,4,18],["-",18,3,19],["*",14,19,20],["+",12,20,20],["-",19,13,19],["-",19,3,21],["-",8,4,22],["-",21,22,21],["*",2,2,23],["+",21,17,21],["-",21,23,24],["+",8,24,24],["-",24,12,25],["*",9,25,9],["+",14,21,9],["+",9,24,21],["+",9,11,9],["+",14,9,21],["*",7,21,7],["+",19,22,7],["-",21,7,21],["-",1,0,1],["*",1,21,1],["/",9,0,0],["+",3,0,1],["+",13,18,9],["+",9,7,25],["+",0,9,9],["*",11,9,25],["*",25,13,13],["+",10,9,9],["+",9,24,13],["/",13,4,4],["-",4,15,15],["*",22,15,24],["-",20,21,20],["+",24,20,20],["*",4,12,4],["+",5,13,4],["+",6,4,5],["-",9,7,7],["+",7,5,7],["*",11,8,11],["-",7,11,11],["*",10,22,12],["+",11,12,12],["-",12,13,12],["*",10,12,10],["*",6,19,6],["+",5,6,5],["+",16,11,5],["-",15,14,5],["*",8,7,5],["+",3,18,5],["-",7,5,6],["-",4,14,6],["-",6,3,3],["*",14,3,7],["-",7,0,0],["+",17,4,0],["*",2,0,2],["-",2,6,2],["*",23,6,2],["-",3,9,2],["*",23,2,3],["+",9,3,3],["-",5,2,2],["+",2,1,1],["+",2,0,0]],"scored_0093":[["+",2,2,5],["-",5,0,6],["-",4,6,7],["*",0,7,8],["*",8,0,9],["+",9,9,10],["+",10,0,11],["+",5,11,12],["+",12,10,13],["+",5,13,14],["-",11,4,11],["+",11,14,15],["+",15,7,16],["*",4,16,17],["-",17,15,18],["*",10,0,19],["*",10,19,20],["+",15,20,21],["*",2,6,22],["+",20,21,21],["*",22,21,21],["+",15,22,23],["+",23,21,23],["+",19,2,23],["+",23,18,18],["+",18,2,24],["*",8,24,25],["+",9,18,25],["*",0,25,26],["*",26,6,26],["/",18,6,18],["+",16,0,26],["*",26,18,26],["*",5,18,26],["-",26,3,3],["+",11,3,11],["*",7,4,4],["*",4,11,11],["*",19,3,3],["+",7,8,3],["-",3,5,5],["/",26,6,8],["-",25,8,11],["+",11,15,15],["-",15,5,5],["*",5,20,5],["-",17,1,1],["+",1,8,1],["-",1,0,1],["+",12,11,1],["+",14,8,1],["+",1,22,5],["+",1,8,5],["-",5,13,5],["-",5,9,8],["*",0,8,8],["+",8,12,13],["-",13,1,1],["*",6,1,1],["+",7,1,1],["+",8,21,1],["*",4,1,1],["/",10,0,4],["-",19,4,7],["*",19,7,8],["-",1,8,1],["/",1,2,1],["-",11,0,0],["*",0,16,1],["+",8,1,1],["-",26,23,1],["+",1,0,0],["-",26,17,0],["+",26,0,1],["*",4,1,1],["-",26,14,1],["*",9,1,2],["-",13,1,1],["+",6,13,1],["+",3,1,2],["+",2,24,3],["+",5,7,4],["*",7,4,4],["-",4,3,4],["-",2,11,4],["+",6,4,4],["+",12,4,5],["*",5,20,5],["*",6,0,0],["-",0,4,0],["*",10,0,0],["+",2,3,0],["*",10,9,0],["+",0,1,1],["*",0,18,0]],"scored_0224":[["*",0,0,2],["/",0,0,3],["*",1,0,4],["+",3,3,5],["-",0,3,3],["+",5,5,6],["-",0,5,7],["+",3,2,2],["*",6,6,8],["-",1,6,1],["-",2,5,9],["*",2,8,10],["+",4,2,11],["*",8,8,12],["+",1,11,13],["*",1,12,14],["*",7,9,15],["*",10,0,16],["-",2,12,17],["+",12,0,18],["*",12,12,19],["-",14,7,20],["+",3,14,14],["*",1,16,1],["*",18,7,21],["+",8,19,22],["+",12,19,19],["*",20,6,23],["-",21,12,24],["*",22,6,25],["-",23,22,26],["+",4,22,27],["+",23,6,28],["+",17,23,29],["*",27,24,24],["-",25,3,3],["*",14,25,30],["*",3,25,31],["+",17,25,32],["*",26,32,33],["-",26,14,34],["-",27,20,20],["-",10,27,27],["*",28,11,28],["*",3,29,10],["+",18,29,29],["+",21,24,18],["*",3,7,35],["+",3,12,12],["+",30,2,36],["-",30,2,30],["-",31,4,4],["-",34,7,31],["+",34,19,34],["+",0,20,20],["*",14,27,36],["+",28,16,16],["+",22,10,10],["*",29,5,22],["*",29,25,28],["*",2,29,29],["-",35,0,2],["-",12,6,37],["+",7,12,38],["-",12,7,39],["-",4,9,9],["+",31,11,11],["-",16,31,16],["-",33,34,33],["+",19,34,40],["-",34,38,34],["*",20,23,23],["+",3,20,3],["+",15,20,20],["+",36,32,41],["-",36,17,36],["+",10,24,24],["-",22,17,10],["/",28,8,8],["+",29,16,42],["*",2,7,7],["+",26,37,2],["*",11,37,42],["*",19,37,43],["-",40,37,37],["*",17,38,38],["+",4,9,9],["-",11,14,11],["-",40,3,44],["-",36,34,34],["-",23,12,23],["-",3,6,45],["*",26,3,3],["*",17,20,20],["-",41,18,41],["*",10,21,21],["+",8,12,12],["+",41,9,9],["*",44,27,27],["-",31,44,31],["-",20,44,20],["*",13,44,44],["-",16,23,23],["+",14,45,16],["*",19,45,45],["-",3,39,3],["/",21,6,19],["+",28,12,12],["+",3,9,9],["+",11,27,27],["-",22,31,11],["*",31,37,37],["-",31,17,17],["+",44,15,15],["*",16,0,44],["+",16,11,16],["+",3,27,27],["+",19,24,24],["-",9,39,39],["*",17,11,11],["+",17,42,42],["-",15,34,34],["+",36,15,15],["+",4,44,4],["*",16,25,25],["-",27,7,7],["-",24,40,40],["-",11,2,2],["-",11,13,13],["-",34,32,32],["+",34,0,34],["-",25,15,15],["-",4,35,35],["-",25,37,37],["-",25,21,21],["+",7,30,25],["-",40,0,0],["+",16,2,2],["-",13,45,45],["-",21,32,32],["+",15,38,15],["-",23,35,23],["-",21,43,43],["-",32,29,32],["-",15,5,5],["-",37,32,37],["+",33,32,32],["-",37,30,30],["+",32,44,44],["-",30,2,2],["+",29,2,29],["+",33,2,2],["-",40,29,40],["-",15,29,29],["+",2,18,18],["-",40,14,14],["*",29,6,6],["+",38,18,18],["-",14,22,22],["-",6,35,35],["-",18,1,1],["-",7,22,7],["-",22,8,8],["+",41,8,8]],"scored_0787":[["+",0,1,1],["+",0,1,3],["+",3,3,4],["-",1,2,5],["-",4,5,6],["+",2,2,2],["-",6,2,7],["-",1,7,8],["-",7,8,9],["*",9,1,10],["*",0,0,11],["+",11,10,12],["+",1,12,13],["*",13,6,14],["-",14,11,15],["+",2,14,16],["-",14,0,17],["+",17,16,18],["-",17,3,17],["*",4,2,18],["*",18,17,17],["+",5,18,17],["+",13,17,19],["*",19,1,1],["*",5,6,20],["-",15,20,21],["*",7,19,22],["+",21,22,22],["-",22,0,0],["/",0,5,5],["*",20,13,13],["-",13,5,13],["*",7,5,13],["+",5,20,13],["*",19,13,13],["-",0,1,0],["+",0,13,1],["*",12,17,1],["+",1,13,1],["+",3,5,1],["-",1,18,5],["*",6,5,5],["+",7,0,0],["*",0,11,5],["-",5,22,5],["*",16,5,11],["*",11,20,11],["+",1,0,11],["*",17,11,13],["+",18,8,17],["-",13,17,13],["*",20,13,13],["-",11,4,11],["+",11,22,13],["*",3,13,13],["-",13,15,13],["+",14,21,13],["/",13,8,13],["*",6,17,6],["-",6,13,13],["-",11,19,15],["+",15,13,17],["-",14,0,0],["-",17,0,0],["-",6,14,6],["-",6,15,15],["+",15,21,18],["*",10,18,10],["+",0,10,0],["*",9,6,0],["-",0,13,0],["+",9,16,6],["+",11,14,9],["-",9,6,9],["+",9,4,4],["*",3,4,3],["+",0,3,3],["+",9,1,1],["+",2,12,1],["-",0,17,0],["+",1,0,2],["-",5,21,2],["*",8,0,0],["+",2,0,0],["*",7,2,0],["+",1,15,0],["*",6,5,0],["+",15,6,0]],"scored_0258":[["/",0,0,2],["+",2,2,3],["+",3,3,4],["*",4,4,5],["+",5,0,6],["-",6,4,7],["-",1,7,8],["+",3,8,9],["*",5,5,10],["-",10,5,11],["*",10,10,12],["-",12,3,13],["+",10,13,14],["-",14,9,15],["*",5,15,16],["*",6,1,17],["*",8,8,18],["-",18,0,19],["-",17,19,20],["/",20,3,21],["-",0,2,22],["+",9,6,23],["*",3,0,24],["-",13,19,25],["/",25,4,26],["+",2,9,27],["-",13,24,28],["+",26,17,29],["+",11,17,30],["+",17,18,31],["+",1,26,1],["*",17,30,30],["-",7,2,32],["+",3,16,33],["-",33,21,34],["*",34,16,34],["-",25,2,35],["-",17,12,36],["*",36,13,37],["-",37,19,38],["*",17,38,17],["+",2,17,17],["*",22,7,22],["+",22,14,14],["*",13,14,13],["+",28,13,13],["*",29,13,13],["+",22,30,38],["-",22,2,2],["*",9,18,39],["+",10,36,40],["*",7,11,41],["+",16,41,42],["*",31,42,31],["-",31,27,43],["*",22,43,44],["-",44,1,44],["*",0,44,0],["+",34,0,0],["*",25,20,34],["*",9,34,34],["*",33,34,33],["*",36,38,34],["+",34,34,38],["*",36,34,34],["-",15,20,36],["*",32,36,45],["*",9,13,13],["-",40,24,24],["-",33,13,13],["*",17,41,13],["*",31,27,27],["+",27,38,27],["-",27,35,46],["-",0,46,0],["+",26,13,13],["+",34,13,13],["+",19,43,13],["+",9,45,34],["*",23,16,43],["+",19,43,46],["-",27,46,27],["-",28,35,28],["+",28,14,47],["*",8,44,44],["+",7,14,14],["-",33,39,33],["*",25,47,33],["*",39,34,44],["-",44,6,44],["*",47,44,44],["+",5,44,44],["*",10,47,10],["*",45,34,34],["+",9,24,44],["*",1,27,27],["-",43,39,27],["+",36,16,36],["*",27,46,46],["+",33,46,46],["-",7,9,9],["*",9,35,47],["*",23,9,9],["+",47,33,33],["-",47,6,6],["+",0,9,0],["+",46,0,0],["*",7,39,0],["*",0,9,9],["*",4,34,47],["-",47,9,9],["*",14,9,9],["+",4,26,26],["*",18,17,47],["+",9,44,9],["*",24,31,9],["*",17,28,17],["-",17,9,9],["-",47,26,17],["+",0,5,47],["-",39,35,39],["-",31,47,31],["/",0,8,0],["+",18,8,8],["+",23,29,23],["*",47,23,47],["+",47,17,17],["+",8,39,47],["*",47,31,31],["*",2,32,47],["-",31,47,31],["+",8,15,31],["-",15,8,8],["-",6,19,15],["*",3,15,15],["-",15,32,32],["*",35,8,35],["+",32,34,34],["*",34,40,34],["+",34,17,17],["+",35,3,3],["*",18,7,17],["+",39,17,17],["+",4,17,4],["-",17,25,34],["-",46,34,35],["-",2,7,7],["+",7,31,46],["+",19,46,47],["+",17,9,9],["*",5,23,17],["+",47,36,23],["*",13,47,47],["+",47,28,47],["+",47,35,35],["-",17,23,17],["*",40,36,35],["*",17,36,47],["+",14,47,14],["-",37,11,47],["*",47,3,3],["+",23,3,3],["+",26,32,3],["+",44,45,23],["*",14,23,14],["*",19,45,19],["-",36,41,36],["*",12,12,41],["+",2,14,2],["*",6,13,2],["+",18,47,14],["-",7,40,7],["+",3,7,3],["+",15,34,18],["*",33,18,18],["-",31,25,34],["*",8,3,40],["*",26,40,26],["-",29,34,40],["-",30,40,30],["-",40,1,1],["*",35,40,40],["+",40,22,22],["*",24,22,22],["+",5,22,5],["*",7,12,5],["-",35,5,5],["*",30,7,24],["*",7,20,7],["*",37,43,37],["+",4,7,40],["+",27,14,27],["+",25,46,25],["-",25,29,45],["-",35,6,35],["+",44,35,35],["+",23,30,44],["+",43,44,43],["+",27,22,22],["*",43,47,27],["+",12,47,12],["-",19,45,19],["*",19,15,19],["+",42,19,19],["*",46,17,17],["+",42,25,42],["*",36,42,43],["+",12,12,12],["+",11,40,11],["*",12,11,11],["-",13,15,12],["*",3,12,12],["+",17,12,12],["+",11,0,0],["-",27,8,8],["-",14,36,11],["-",8,38,13],["+",8,7,15],["+",14,43,17],["*",31,17,17],["+",6,12,6],["+",21,14,6],["+",8,10,8],["-",41,1,1],["+",31,32,8],["-",3,23,3],["-",16,25,10],["*",6,35,6],["+",20,10,10],["*",10,33,10],["-",7,3,3],["*",32,3,3],["+",39,1,1],["+",22,10,7],["+",42,37,7],["-",13,17,10],["+",4,6,4],["-",10,29,10],["+",34,26,10],["+",10,7,7],["-",0,7,0],["-",15,9,7],["-",7,24,7],["-",19,31,9],["-",19,10,9],["-",6,8,6],["+",7,18,6],["+",5,9,5],["+",30,0,0],["-",4,3,0],["+",28,41,0],["-",2,0,2],["*",11,0,0],["-",0,1,0]]}.items():
        _L = verify_program(puzzles[_pid], _pr)
        if _pid not in best or _L < len(best[_pid]): best[_pid] = _pr
    assert len(best) == len(puzzles)
    tot_in = sum(len(best[p]) for p in puzzles)
    cur_csv = WORK / "current.csv"
    out_csv = WORK / "submission.csv"
    save_csv(puzzles, best, cur_csv)
    save_csv(puzzles, best, out_csv)

    pk48_before = [p for p in puzzles if peak_regs(puzzles[p]["regs"], best[p]) >= 48]
    print(f"[STAGE 0] IN={tot_in} pk48_before={len(pk48_before)} pool_csvs={len(pool_csvs)}", flush=True)

    src_root = Path(find_file("triwalk_cli.cpp")).parent.parent.parent
    cat = WORK / "cat"
    if cat.exists(): shutil.rmtree(cat)
    shutil.copytree(src_root, cat)

    wins = []
    stage_gains = {}

    # Stage 1: min_peak_sched on ALL peak==48 puzzles!
    mps_dir = cat / "cpp" / "min_peak_sched"
    rb = subprocess.run(["make", "-j", "4", "min_peak_sched", "CXXFLAGS=-O3 -std=c++20 -pthread"],
                        cwd=str(mps_dir), capture_output=True, text=True)
    if rb.returncode == 0:
        mps_out = WORK / "mps_out.csv"
        r = subprocess.run([
            str(mps_dir / "min_peak_sched"), "--puzzles", puzzles_csv, "--init", str(cur_csv),
            "--ids", ",".join(pk48_before), "--out-csv", str(mps_out), "--out-json", str(WORK / "mps_out.json"),
            "--seconds-tier1", "1.5", "--seconds-tier2", "2.5", "--threads", "4", "--seed", "10201",
        ], capture_output=True, text=True, timeout=700)
        print(f"[min_peak_sched rc={r.returncode}] {r.stdout[-300:]} {r.stderr[-300:]}", flush=True)
        stage_gains["min_peak_sched"] = merge_cand("min_peak_sched", mps_out, puzzles, best, wins, tie_lower_peak=True)
        save_csv(puzzles, best, cur_csv)
        pk48_after = sum(1 for p in puzzles if peak_regs(puzzles[p]["regs"], best[p]) >= 48)
        print(f"[STAGE 1 DONE] pk48: {len(pk48_before)} -> {pk48_after}", flush=True)
    else:
        print(f"[min_peak_sched build FAIL] {rb.stderr[-600:]}", flush=True)

    ordered = sorted(puzzles, key=lambda p: -len(best[p]))
    fresh = ["scored_0093", "scored_0224", "scored_0787", "scored_0258", "scored_0379", "scored_0608"]
    top_ids = list(dict.fromkeys(["scored_0265", "scored_0625"] + fresh + ordered[:30]))

    # Stage 2: d3_warm_collapse skipped in v2 (ran 59p @ 0 gain in v1); dedicate full budget to min_peak_sched + triwalk_v10!
    if False:
        d3_dir = cat / "cpp" / "d3_warm_collapse"
    rb = type("X", (), {"returncode": 1, "stderr": "skipped"})()
    if False: subprocess.run(["make", "-j", "4", "d3_warm_collapse", "CXXFLAGS=-O3 -std=c++20 -pthread -fopenmp"],
                        cwd=str(d3_dir), capture_output=True, text=True)
    if rb.returncode == 0:
        d3_out = WORK / "d3_out.csv"
        r = subprocess.run([
            str(d3_dir / "d3_warm_collapse"), "--puzzles", puzzles_csv, "--init", str(cur_csv),
            "--ids", ",".join(top_ids), "--out-csv", str(d3_out),
            "--seconds-per-puzzle", "20", "--threads", "4", "--seed", "30301",
        ], capture_output=True, text=True, timeout=1600)
        print(f"[d3_warm_collapse rc={r.returncode}] {r.stdout[-500:]} {r.stderr[-400:]}", flush=True)
        stage_gains["d3_warm_collapse"] = merge_cand("d3_warm_collapse", d3_out, puzzles, best, wins)
        save_csv(puzzles, best, cur_csv)
        save_csv(puzzles, best, out_csv)
    else:
        print(f"[d3_warm_collapse build FAIL] {rb.stderr[-600:]}", flush=True)

    # Stage 3: triwalk_v10 (ALL 20 move classes + memetic --pool-csvs!) on top 40 hardest + freshest!
    tw_dir = cat / "cpp" / "triwalk_v10"
    rb = subprocess.run(["make", "-j", "4", "triwalk_v10", "CXXFLAGS=-O3 -std=c++20 -fopenmp -pthread"],
                        cwd=str(tw_dir), capture_output=True, text=True)
    if rb.returncode == 0:
        tw_out = WORK / "tw10_out.csv"
        tw_ids = top_ids[:36]
        cmd = [
            str(tw_dir / "triwalk_v10"), "--puzzles", puzzles_csv, "--init", str(cur_csv),
            "--pool-csvs", ",".join(pool_csvs[:8]),
            "--ids", ",".join(tw_ids), "--out-csv", str(tw_out),
            "--seconds-per-puzzle", "120", "--threads", "4", "--seed", "40409",
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=4800)
        print(f"[triwalk_v10 rc={r.returncode}] {r.stdout[-3000:]} {r.stderr[-1500:]}", flush=True)
        stage_gains["triwalk_v10"] = merge_cand("triwalk_v10", tw_out, puzzles, best, wins)
        save_csv(puzzles, best, cur_csv)
        save_csv(puzzles, best, out_csv)
    else:
        print(f"[triwalk_v10 build FAIL] {rb.stderr[-600:]}", flush=True)

    # Final strict replay from disk
    save_csv(puzzles, best, out_csv)
    seen = set(); final_tot = 0
    with open(out_csv, "r", encoding="utf-8", newline="") as f:
        rdr = csv.DictReader(f); assert rdr.fieldnames == ["id", "program"]
        for row in rdr:
            pid = row["id"]; assert pid not in seen; seen.add(pid)
            final_tot += verify_program(puzzles[pid], json.loads(row["program"]))
    assert len(seen) == len(puzzles)
    (WORK / "summary.json").write_text(json.dumps({
        "in_total": tot_in, "final_total": final_tot, "gain": tot_in - final_tot,
        "stage_gains": stage_gains, "wins": wins, "elapsed_sec": round(time.time() - T0, 1),
    }, indent=2), encoding="utf-8")
    print(f"=== FINAL VERIFIED === IN={tot_in} FINAL={final_tot} GAIN={tot_in-final_tot} STAGE_GAINS={stage_gains} elapsed={time.time()-T0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
