# The Connect 4 AI, minimax with alpha beta pruning
# Always looks at least 8 moves ahead
#
# How to use it:
#   engine = SearchEngine(depth=8, time_limit=1.0)
#   col = engine.choose_move(game)   # game is the Connect4 object from the notebook
#   engine.stats                     # depth, states looked at, branches pruned, time
#
# Settings:
#   depth        moves to look ahead, always finished (default 8)
#   heuristic    "A" or "B", or your own function(ai, opp, mask, ai_first)
#   alpha_beta   False turns off pruning, same answer but much slower
#   speedups     False turns off the extras below so alpha beta can be measured on its own
#                (saved scores table, shortcuts, trying the last best move first,
#                searching 1 then 2 then 3 deep, endgame), middle columns still go first
#   endgame      when this many empty cells are left, look all the way to the end (default 16, 0 = off)
#   time_limit   seconds, any time left over is used to look deeper
#   seed         same seed = same random picks between equal moves

import math
import random
import time

from bitboard import BOARD, can_play, column_of, drop, from_game, is_win, playable, winning_cells
from heuristic import HEURISTICS

MOVE_ORDER = (3, 2, 4, 1, 5, 0, 6)  # middle columns first, good moves first means more pruning
WIN_SCORE = 1_000_000

# What a score saved in the table means
EXACT, LOWER, UPPER = 0, 1, 2   # the real score, at least this, at most this


# Used to stop the search when time runs out
class TimeUp(Exception):
    pass


class SearchEngine:
    def __init__(self, depth=8, heuristic="B", alpha_beta=True, endgame=16,
                 time_limit=None, seed=None, speedups=True):
        if depth < 1:
            raise ValueError("depth must be at least 1")
        self.depth = depth
        self.heuristic = HEURISTICS.get(heuristic, heuristic)
        self.alpha_beta = alpha_beta
        self.speedups = speedups and alpha_beta   # plain minimax never uses them
        self.endgame = endgame
        self.time_limit = time_limit
        self.rng = random.Random(seed)
        self.stats = {}

    # Best column for whoever's turn it is
    def choose_move(self, game):
        col, _ = self.search(*from_game(game))
        return col

    # Same thing but takes bitboards, returns (column, score)
    def search(self, ai, opp, mask):
        if mask == BOARD or is_win(ai) or is_win(opp):
            raise ValueError("the game is already over")
        self.ai_first = ai.bit_count() == opp.bit_count()
        self.nodes = 0
        self.pruned = 0
        self.best_move = {}   # best column found for each position, tried first next time
        self.table = {}       # scores of positions we already searched
        self.deadline = None
        t0 = time.perf_counter()

        if self.speedups:
            col, score, reached = self.deepen(ai, opp, mask, t0)
        else:
            col, score = self.root(ai, opp, mask, self.depth)
            reached = self.depth

        self.stats = {"depth": reached, "move": col, "score": score,
                      "nodes": self.nodes, "pruned_branches": self.pruned,
                      "time_s": time.perf_counter() - t0}
        return col, score

    # Search depth 1, then 2, then 3 and so on
    # Each search tells the next one which moves to try first so it ends up faster
    def deepen(self, ai, opp, mask, t0):
        # Near the end of the game just look all the way to the end
        empty = (BOARD ^ mask).bit_count()
        target = max(self.depth, empty) if empty <= self.endgame else self.depth

        for d in range(1, target + 1):
            col, score = self.root(ai, opp, mask, d)
        reached = target

        # Time left? keep going deeper until it runs out
        # A search that gets cut off is thrown away, we keep the last full one
        if self.time_limit:
            self.deadline = t0 + self.time_limit
            while reached < empty and abs(score) < WIN_SCORE:
                try:
                    col, score = self.root(ai, opp, mask, reached + 1)
                except TimeUp:
                    break
                reached += 1
        return col, score, reached

    # Score every column we could play now and pick the best
    # If columns tie we pick one at random so games are different
    def root(self, ai, opp, mask, depth):
        if self.speedups:
            moves = self.ordered_moves(opp, mask, (ai, mask))
        else:
            moves = [c for c in MOVE_ORDER if can_play(mask, c)]

        best, ties = -math.inf, []
        self.root_scores = {}
        for col in moves:
            stone = drop(mask, col)
            if is_win(ai | stone):
                val = WIN_SCORE + depth
            else:
                # best minus 1 so a column that ties still gets its real score
                alpha = best - 1 if self.alpha_beta else -math.inf
                val = self.minimax(ai | stone, opp, mask | stone,
                                   depth - 1, alpha, math.inf, maximizing=False)
            self.root_scores[col] = val
            if val > best:
                best, ties = val, [col]
            elif val == best:
                ties.append(col)

        col = self.rng.choice(ties)
        self.best_move[(ai, mask)] = col
        return col, best

    # AI is MAX and wants a high score, opponent is MIN and wants a low one
    def minimax(self, ai, opp, mask, depth, alpha, beta, maximizing):
        self.nodes += 1
        if self.deadline and not self.nodes & 1023 and time.perf_counter() > self.deadline:
            raise TimeUp                                         # check the clock every 1024 states
        if mask == BOARD:
            return 0                                             # board full, draw
        if depth == 0:
            return self.heuristic(ai, opp, mask, self.ai_first)  # cant look further so guess

        if not self.speedups:
            moves = [c for c in MOVE_ORDER if can_play(mask, c)]
            return self.try_moves(ai, opp, mask, depth, alpha, beta, maximizing, moves)

        key = (ai, mask)
        saved = self.lookup(key, depth, alpha, beta)
        if saved is not None:
            return saved

        moves = self.shortcut(ai, opp, mask, depth, maximizing)
        if not isinstance(moves, list):
            return moves                                         # already know the score

        best = self.try_moves(ai, opp, mask, depth, alpha, beta, maximizing, moves)
        if best <= alpha:
            kind = UPPER      # real score could be even lower
        elif best >= beta:
            kind = LOWER      # stopped early, real score could be even higher
        else:
            kind = EXACT
        self.table[key] = (depth, best, kind)
        return best

    # Same position reached by a different move order? reuse its score
    def lookup(self, key, depth, alpha, beta):
        saved = self.table.get(key)
        if saved and saved[0] == depth:
            _, val, kind = saved
            if kind == EXACT or (kind == LOWER and val >= beta) or (kind == UPPER and val <= alpha):
                return val
        return None

    # Quick checks that save searching every move
    # Returns the score if we already know it, otherwise the list of moves to search
    def shortcut(self, ai, opp, mask, depth, maximizing):
        me, them = (ai, opp) if maximizing else (opp, ai)
        sign = 1 if maximizing else -1
        free = playable(mask)

        if winning_cells(me, mask) & free:
            return sign * (WIN_SCORE + depth)                    # we can win right now
        must_block = winning_cells(them, mask) & free
        if must_block and depth >= 2:
            if must_block & (must_block - 1):
                return -sign * (WIN_SCORE + depth - 1)           # two threats, cant block both
            self.pruned += sum(can_play(mask, c) for c in MOVE_ORDER) - 1
            return [column_of(must_block)]                       # have to block, only one move
        return self.ordered_moves(them, mask, (ai, mask))

    # Legal columns with the most likely best first
    # 1) the best move from last time we searched this position
    # 2) middle columns before edge columns
    # 3) moves right under an opponent threat last, they let the opponent win on top
    def ordered_moves(self, them, mask, key):
        under_threat = winning_cells(them, mask) >> 1
        first = self.best_move.get(key)
        front, back = [], []
        for c in MOVE_ORDER:
            if not can_play(mask, c):
                continue
            if c == first:
                front.insert(0, c)
            elif drop(mask, c) & under_threat:
                back.append(c)
            else:
                front.append(c)
        return front + back

    # Play each move and score it, MAX keeps the highest and MIN the lowest
    # Once alpha >= beta the other moves cant change the answer so we skip them
    def try_moves(self, ai, opp, mask, depth, alpha, beta, maximizing, moves):
        best = -math.inf if maximizing else math.inf
        best_col = moves[0]
        for i, col in enumerate(moves):
            stone = drop(mask, col)
            if maximizing:
                if is_win(ai | stone):
                    val = WIN_SCORE + depth                      # winning sooner scores higher
                else:
                    val = self.minimax(ai | stone, opp, mask | stone, depth - 1, alpha, beta, False)
                if val > best:
                    best, best_col = val, col
                alpha = max(alpha, val)
            else:
                if is_win(opp | stone):
                    val = -(WIN_SCORE + depth)                   # losing sooner scores lower
                else:
                    val = self.minimax(ai, opp | stone, mask | stone, depth - 1, alpha, beta, True)
                if val < best:
                    best, best_col = val, col
                beta = min(beta, val)
            if self.alpha_beta and alpha >= beta:
                self.pruned += len(moves) - i - 1                # moves we skipped
                break

        if self.speedups:
            self.best_move[(ai, mask)] = best_col
        return best
