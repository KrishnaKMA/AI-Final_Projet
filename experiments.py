# Early experiments for the Connect 4 AI
# Uses the real game from Connect_4.ipynb and saves:
#   results/results.json   all the raw numbers
#   results/*.png          charts for the slides
#
# Run with: python experiments.py

import json
import math
import os
import random
import statistics
import time
from concurrent.futures import ProcessPoolExecutor

from load_game import load_engine

E = load_engine()
Connect4, ROW, COL, EMPTY, P1, P2 = (E[k] for k in ("Connect4", "ROW", "COL", "EMPTY", "P1", "P2"))

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
CENTER_ORDER = [3, 2, 4, 1, 5, 0, 6]  # centre first so we prune more
WIN_SCORE = 1_000_000


# Helpers
# Take back the top piece in col, the game class has no undo
def undo(game, col, player):
    for r in range(ROW):
        if game.board[r][col] != EMPTY:
            game.board[r][col] = EMPTY
            break
    game.moves_played -= 1
    game.winner = None
    game.current = player


def other(p):
    return P2 if p == P1 else P1


# Heuristic
def _score_window(w, me):
    opp = other(me)
    m, o, e = w.count(me), w.count(opp), w.count(EMPTY)
    if m == 3 and e == 1:
        return 5
    if m == 2 and e == 2:
        return 2
    if o == 3 and e == 1:
        return -4
    return 0


def evaluate(game, me):
    b = game.board
    score = 3 * sum(1 for r in range(ROW) if b[r][COL // 2] == me)
    for r in range(ROW):
        for c in range(COL - 3):
            score += _score_window([b[r][c + i] for i in range(4)], me)
    for c in range(COL):
        for r in range(ROW - 3):
            score += _score_window([b[r + i][c] for i in range(4)], me)
    for r in range(ROW - 3):
        for c in range(COL - 3):
            score += _score_window([b[r + i][c + i] for i in range(4)], me)
            score += _score_window([b[r + 3 - i][c + i] for i in range(4)], me)
    return score


# Search
class Searcher:
    def __init__(self, depth, pruning=True):
        self.depth, self.pruning, self.nodes = depth, pruning, 0

    def minimax(self, game, depth, alpha, beta, maximizing, me):
        self.nodes += 1
        if game.winner is not None:
            return (WIN_SCORE + depth) if game.winner == me else -(WIN_SCORE + depth)
        if game.moves_played == ROW * COL:
            return 0
        if depth == 0:
            return evaluate(game, me)

        best = -math.inf if maximizing else math.inf
        for col in CENTER_ORDER:
            if not game.is_valid_move(col):
                continue
            mover = game.current
            game.play(col)
            val = self.minimax(game, depth - 1, alpha, beta, not maximizing, me)
            undo(game, col, mover)
            if maximizing:
                best = max(best, val)
                alpha = max(alpha, val)
            else:
                best = min(best, val)
                beta = min(beta, val)
            if self.pruning and alpha >= beta:
                break
        return best

    def choose(self, game, rng):
        me = game.current
        scores = {}
        for col in CENTER_ORDER:
            if not game.is_valid_move(col):
                continue
            game.play(col)
            # no pruning at the top so tied columns get real scores and the random pick is fair
            scores[col] = self.minimax(game, self.depth - 1, -math.inf, math.inf, False, me)
            undo(game, col, me)
        best = max(scores.values())
        return rng.choice([c for c, s in scores.items() if s == best])


# Agents
def random_agent(game, rng):
    return rng.choice(game.valid_moves())


# Win now if possible, otherwise block the opponent, otherwise random
def greedy_agent(game, rng):
    me = game.current
    for col in game.valid_moves():
        game.play(col)
        won = game.winner == me
        undo(game, col, me)
        if won:
            return col
    opp = other(me)
    for col in game.valid_moves():
        game.current = opp
        game.play(col)
        opp_won = game.winner == opp
        undo(game, col, opp)
        game.current = me
        if opp_won:
            return col
    return rng.choice(game.valid_moves())


def make_agent(name):
    if name == "Random":
        return random_agent
    if name == "Greedy":
        return greedy_agent
    if name.startswith("Minimax-d"):
        s = Searcher(int(name.split("d")[-1]))
        return s.choose
    raise ValueError(name)


# Game runner
# a plays first and b plays second
# Returns (winner 0/1/2, number of moves, move times for each side)
def play_game(a_name, b_name, seed):
    rng = random.Random(seed)
    agents = {P1: make_agent(a_name), P2: make_agent(b_name)}
    times = {P1: [], P2: []}
    g = Connect4()
    while not g.is_over():
        p = g.current
        t0 = time.perf_counter()
        col = agents[p](g, rng)
        times[p].append(time.perf_counter() - t0)
        assert g.play(col)
    return (g.winner or 0), g.moves_played, times[P1], times[P2]


def _match_job(args):
    return play_game(*args)


# Half the games a goes first, half b goes first, stats are from a's side
def run_match(pool, a, b, games):
    half = games // 2
    jobs = [(a, b, 1000 + i) for i in range(half)] + [(b, a, 5000 + i) for i in range(half)]
    res = list(pool.map(_match_job, jobs, chunksize=1))
    a_w = b_w = d = 0
    lengths, a_times = [], []
    for i, (w, n, t1, t2) in enumerate(res):
        a_first = i < half
        lengths.append(n)
        a_times += t1 if a_first else t2
        if w == 0:
            d += 1
        elif (w == P1) == a_first:
            a_w += 1
        else:
            b_w += 1
    return {"a": a, "b": b, "games": len(res), "a_wins": a_w, "b_wins": b_w, "draws": d,
            "avg_length": statistics.mean(lengths),
            "a_avg_move_ms": 1000 * statistics.mean(a_times)}


# Experiments
def exp_random_baseline(n=5000):
    rng = random.Random(42)
    p1 = p2 = d = 0
    lengths = []
    t0 = time.perf_counter()
    for _ in range(n):
        g = Connect4()
        while not g.is_over():
            g.play(rng.choice(g.valid_moves()))
        lengths.append(g.moves_played)
        if g.winner == P1:
            p1 += 1
        elif g.winner == P2:
            p2 += 1
        else:
            d += 1
    el = time.perf_counter() - t0
    return {"games": n, "p1_wins": p1, "p2_wins": p2, "draws": d,
            "avg_length": statistics.mean(lengths), "lengths": lengths,
            "games_per_sec": n / el, "moves_per_sec": sum(lengths) / el}


def sample_positions(n=25, opening_moves=8, seed=7):
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        g = Connect4()
        seq = []
        for _ in range(opening_moves):
            c = rng.choice(g.valid_moves())
            g.play(c)
            seq.append(c)
            if g.is_over():
                break
        if not g.is_over():
            out.append(seq)
    return out


def _depth_job(args):
    seq, depth, pruning = args
    g = Connect4()
    for c in seq:
        g.play(c)
    s = Searcher(depth, pruning)
    t0 = time.perf_counter()
    s.choose(g, random.Random(0))
    return s.nodes, time.perf_counter() - t0


def exp_depth_scaling(pool, positions, max_depth_ab=7, max_depth_plain=5):
    rows = []
    for pruning, maxd in ((True, max_depth_ab), (False, max_depth_plain)):
        for d in range(1, maxd + 1):
            res = list(pool.map(_depth_job, [(p, d, pruning) for p in positions]))
            nodes = [r[0] for r in res]
            secs = [r[1] for r in res]
            rows.append({"depth": d, "alpha_beta": pruning,
                         "avg_nodes": statistics.mean(nodes),
                         "avg_ms": 1000 * statistics.mean(secs),
                         "max_ms": 1000 * max(secs)})
            print(f"  depth {d} {'AB ' if pruning else 'MM '} nodes={statistics.mean(nodes):,.0f} "
                  f"ms={1000*statistics.mean(secs):.1f}")
    return rows


def _tactic_job(args):
    name, seq, expected = args
    g = Connect4()
    for c in seq:
        g.play(c)
    picks = {}
    for agent in ("Greedy", "Minimax-d2", "Minimax-d4"):
        picks[agent] = make_agent(agent)(g, random.Random(1))
    return name, expected, picks


# Hand made puzzles, does each agent find the right move
def exp_tactics(pool):
    puzzles = [
        ("Win horizontally", [0, 0, 1, 1, 2, 2], [3]),
        ("Win vertically", [4, 5, 4, 5, 4, 5], [4]),
        ("Block horizontal", [0, 6, 1, 6, 2], [3]),
        ("Block vertical", [0, 2, 1, 2, 0, 2], [2]),
        ("Win diagonally", [0, 1, 1, 2, 2, 3, 2, 3, 3, 6], [3]),
        ("Win > block", [0, 6, 1, 6, 2, 6], [3]),
        ("Stop open-ended 3", [6, 2, 6, 3], [1, 4]),  # O has _ O O _ _ so it has to be broken up
    ]
    out = []
    for name, expected, picks in pool.map(_tactic_job, [(n, s, e) for n, s, e in puzzles]):
        out.append({"puzzle": name, "expected": expected, "picks": picks,
                    "correct": {a: (c in expected) for a, c in picks.items()}})
    return out


# Charts
def make_charts(R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    C_WIN, C_LOSS, C_DRAW, C_ACC = "#2a78d6", "#d64545", "#9a9a9a", "#e09a1a"

    # Chart 1 tournament heat map, row agent win % vs column agent
    names = R["agents"]
    M = np.full((len(names), len(names)), np.nan)
    for m in R["tournament"]:
        i, j = names.index(m["a"]), names.index(m["b"])
        M[i, j] = 100 * m["a_wins"] / m["games"]
        M[j, i] = 100 * m["b_wins"] / m["games"]
    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(names)), names, rotation=20)
    ax.set_yticks(range(len(names)), names)
    for i in range(len(names)):
        for j in range(len(names)):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.0f}%", ha="center", va="center",
                        color="white" if M[i, j] > 60 else "black", fontweight="bold")
            else:
                ax.text(j, i, "—", ha="center", va="center", color="#888")
    ax.set_xlabel("Opponent")
    ax.set_ylabel("Agent")
    ax.set_title("Win rate of row agent vs column agent")
    fig.colorbar(im, ax=ax, label="Win %")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "tournament_heatmap.png"), dpi=160)
    plt.close(fig)

    # Charts 2 and 3, states searched and time per move at each depth
    for key, ylabel, title, fname in (
            ("avg_nodes", "Nodes searched per move (log scale)",
             "Search cost grows exponentially; pruning cuts it sharply", "nodes_vs_depth.png"),
            ("avg_ms", "Avg time per move (ms, log scale)",
             "Thinking time per move (Python)", "time_vs_depth.png")):
        fig, ax = plt.subplots(figsize=(8, 5))
        for ab, color, label in ((False, C_LOSS, "Plain minimax"), (True, C_WIN, "Minimax + alpha-beta")):
            rows = [r for r in R["depth_scaling"] if r["alpha_beta"] == ab]
            ax.plot([r["depth"] for r in rows], [r[key] for r in rows], "o-",
                    color=color, label=label, linewidth=2)
        if key == "avg_ms":
            ax.axhline(1000, color=C_ACC, linestyle="--", linewidth=1.5)
            ax.text(1.05, 1150, "1 second budget", color=C_ACC)
        ax.set_yscale("log")
        ax.set_xlabel("Search depth (plies)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(frameon=False, loc="lower right" if key == "avg_ms" else "best")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, fname), dpi=160)
        plt.close(fig)

    # Chart 4 random vs random results and game lengths
    rb = R["random_baseline"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5), gridspec_kw={"width_ratios": [1, 1.6]})
    vals = [rb["p1_wins"], rb["p2_wins"], rb["draws"]]
    pct = [100 * v / rb["games"] for v in vals]
    bars = a1.bar(["P1 (first)", "P2", "Draw"], pct, color=[C_WIN, C_LOSS, C_DRAW])
    for b_, p in zip(bars, pct):
        a1.text(b_.get_x() + b_.get_width() / 2, p + 1, f"{p:.1f}%", ha="center", fontweight="bold")
    a1.set_ylabel("% of games")
    a1.set_ylim(0, 70)
    a1.set_title(f"Random vs Random ({rb['games']:,} games)")
    a2.hist(rb["lengths"], bins=range(7, 44), color=C_WIN, alpha=0.85, edgecolor="white")
    a2.axvline(rb["avg_length"], color=C_ACC, linestyle="--", linewidth=2)
    a2.text(rb["avg_length"] + 0.5, a2.get_ylim()[1] * 0.9, f"mean = {rb['avg_length']:.1f}", color=C_ACC)
    a2.set_xlabel("Game length (moves)")
    a2.set_ylabel("Games")
    a2.set_title("Game length distribution")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "random_baseline.png"), dpi=160)
    plt.close(fig)

    # Chart 5 win rate vs Random for each agent
    vs_rand = [m for m in R["tournament"] if m["b"] == "Random"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = [m["a"] for m in vs_rand]
    w = [100 * m["a_wins"] / m["games"] for m in vs_rand]
    bars = ax.bar(labels, w, color=C_WIN)
    for b_, p in zip(bars, w):
        ax.text(b_.get_x() + b_.get_width() / 2, p + 1.5, f"{p:.0f}%", ha="center", fontweight="bold")
    ax.set_ylim(0, 110)
    ax.set_ylabel("Win % vs Random")
    ax.set_title("Every AI agent beats the random baseline")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "win_vs_random.png"), dpi=160)
    plt.close(fig)


# Main
def main():
    os.makedirs(OUT, exist_ok=True)
    R = {}
    t_all = time.perf_counter()

    print("[1] Random vs Random baseline ...")
    R["random_baseline"] = exp_random_baseline()

    with ProcessPoolExecutor() as pool:
        print("[2] Tactical puzzles ...")
        R["tactics"] = exp_tactics(pool)

        print("[3] Depth scaling (nodes / time) ...")
        R["depth_scaling"] = exp_depth_scaling(pool, sample_positions())

        print("[4] Round-robin tournament ...")
        agents = ["Random", "Greedy", "Minimax-d2", "Minimax-d4", "Minimax-d5"]
        R["agents"] = agents
        R["tournament"] = []
        for i in range(len(agents)):
            for j in range(i + 1, len(agents)):
                a, b = agents[j], agents[i]  # stronger agent as "a"
                games = 200 if "d5" not in a + b else 60
                m = run_match(pool, a, b, games)
                R["tournament"].append(m)
                print(f"  {a:>11} vs {b:<11} {m['a_wins']}-{m['b_wins']}-{m['draws']} "
                      f"(avg len {m['avg_length']:.1f})")

    R["total_runtime_s"] = time.perf_counter() - t_all
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(R, f, indent=1)
    make_charts(R)
    print(f"Done in {R['total_runtime_s']:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
