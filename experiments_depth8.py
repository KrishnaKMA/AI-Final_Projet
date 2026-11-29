# Experiments for the depth 8 AI in search.py
#
# Every match starts from all 49 two move openings and each one is played twice
# with the AIs swapping who goes first, 98 games per matchup
# Each game gets its own seed so the random tie breaks are repeatable
#
# Run with: python experiments_depth8.py
# Saves to results/depth8_results.json

import json
import os
import statistics
import time
from concurrent.futures import ProcessPoolExecutor

import search as S
from load_game import load_engine

E = load_engine()
Connect4 = E["Connect4"]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
OPENINGS = [(a, b) for a in range(7) for b in range(7)]


# cfg is (depth, heuristic, alpha_beta, endgame)
# Returns winner (0 draw, 1 first player, 2 second), game length and stats per move
def play(cfg_first, cfg_second, opening, seed=0):
    g = Connect4()
    for c in opening:
        g.play(c)
    engines = {1: S.SearchEngine(*cfg_first, seed=2 * seed),
               2: S.SearchEngine(*cfg_second, seed=2 * seed + 1)}
    moves = {1: [], 2: []}
    while not g.is_over():
        e = engines[g.current]
        p = g.current
        g.play(e.choose_move(g))
        moves[p].append((e.stats["nodes"], e.stats["time_s"]))
    return (g.winner or 0), g.moves_played, moves[1], moves[2]


def _job(args):
    return play(*args)


def match(pool, a, b):
    jobs = ([(a, b, o, i) for i, o in enumerate(OPENINGS)]
            + [(b, a, o, i + len(OPENINGS)) for i, o in enumerate(OPENINGS)])
    res = list(pool.map(_job, jobs, chunksize=1))
    aw = bw = d = 0
    a_moves = []
    for i, (w, _, m1, m2) in enumerate(res):
        a_first = i < len(OPENINGS)
        a_moves += m1 if a_first else m2
        if w == 0:
            d += 1
        elif (w == 1) == a_first:
            aw += 1
        else:
            bw += 1
    return {"a": f"d{a[0]}-{a[1]}", "b": f"d{b[0]}-{b[1]}", "games": len(res),
            "a_wins": aw, "b_wins": bw, "draws": d,
            "a_avg_nodes": statistics.mean(m[0] for m in a_moves),
            "a_avg_ms": 1000 * statistics.mean(m[1] for m in a_moves),
            "a_max_ms": 1000 * max(m[1] for m in a_moves)}


def _cost_job(args):
    opening, alpha_beta = args
    g = Connect4()
    for c in opening:
        g.play(c)
    e = S.SearchEngine(8, "B", alpha_beta=alpha_beta, seed=0)
    e.choose_move(g)
    best = {c for c, v in e.root_scores.items() if v == e.stats["score"]}
    return dict(e.stats, best_moves=best)


def main():
    os.makedirs(OUT, exist_ok=True)
    R = {}
    t0 = time.perf_counter()
    with ProcessPoolExecutor() as pool:
        print("[1] Depth 8: Minimax vs Minimax + Alpha-Beta (same 16 positions) ...")
        positions = [(3, 3, a, b) for a in range(7) for b in range(7) if (a, b) != (3, 3)][:16]
        ab = list(pool.map(_cost_job, [(p, True) for p in positions]))
        mm = list(pool.map(_cost_job, [(p, False) for p in positions]))
        R["pruning_d8"] = {
            "positions": len(positions),
            # plain minimax scores every move exactly so it knows all the tied best moves
            "same_result_every_time": all(x["score"] == y["score"] and x["move"] in y["best_moves"]
                                          for x, y in zip(ab, mm)),
            "ab_avg_nodes": statistics.mean(x["nodes"] for x in ab),
            "mm_avg_nodes": statistics.mean(x["nodes"] for x in mm),
            "ab_avg_s": statistics.mean(x["time_s"] for x in ab),
            "mm_avg_s": statistics.mean(x["time_s"] for x in mm),
            "ab_avg_pruned": statistics.mean(x["pruned_branches"] for x in ab),
        }
        print("   ", R["pruning_d8"])

        print("[2] Our AI vs plain shallower searches, and Heuristic A vs B ...")
        # (depth, heuristic, alpha_beta, endgame)
        # No time limit here so the results come out the same every run
        our_ai = (8, "B", True, 16)
        R["matches"] = []
        for a, b in [(our_ai, (2, "B", True, 0)), (our_ai, (4, "B", True, 0)),
                     (our_ai, (6, "B", True, 0)), (our_ai, (8, "A", True, 16))]:
            m = match(pool, a, b)
            R["matches"].append(m)
            print(f"    {m['a']} vs {m['b']}: {m['a_wins']}-{m['b_wins']}-{m['draws']}  "
                  f"avg {m['a_avg_ms']:.0f} ms/move, max {m['a_max_ms']:.0f} ms")

    print("[3] Speed on the 100 positions the old AI found slowest (one at a time) ...")
    with open(os.path.join(OUT, "hardest_positions.json")) as f:
        hardest = json.load(f)
    rows = []
    for p in hardest:
        g = Connect4()
        for c in p["moves"]:
            g.play(c)
        fixed = S.SearchEngine(8, seed=0)
        fixed.choose_move(g)
        timed = S.SearchEngine(8, time_limit=1.0, seed=0)
        timed.choose_move(g)
        rows.append((p["old_nodes"], fixed.stats, timed.stats))
    R["hardest_positions"] = {
        "positions": len(rows),
        "old_avg_nodes": statistics.mean(r[0] for r in rows),
        "old_max_nodes": max(r[0] for r in rows),
        "depth8_avg_nodes": statistics.mean(r[1]["nodes"] for r in rows),
        "depth8_max_nodes": max(r[1]["nodes"] for r in rows),
        "depth8_max_s": max(r[1]["time_s"] for r in rows),
        "with_1s_limit_max_s": max(r[2]["time_s"] for r in rows),
        "with_1s_limit_avg_depth": statistics.mean(r[2]["depth"] for r in rows),
    }
    print("   ", R["hardest_positions"])

    R["runtime_s"] = time.perf_counter() - t0
    with open(os.path.join(OUT, "depth8_results.json"), "w") as f:
        json.dump(R, f, indent=1)
    print(f"Done in {R['runtime_s']:.0f}s")


if __name__ == "__main__":
    main()
