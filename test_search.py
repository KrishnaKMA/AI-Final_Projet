# Tests for the AI: bitboard.py, heuristic.py and search.py
# Run with: python -m unittest test_search -v

import random
import unittest

import bitboard as B
import heuristic as H
import search as S
from load_game import load_engine

E = load_engine()
Connect4, ROW, COL, EMPTY = E["Connect4"], E["ROW"], E["COL"], E["EMPTY"]


def game_from(moves):
    g = Connect4()
    for c in moves:
        assert g.play(c)
    return g


# Random positions from legal play that arent finished yet
def random_positions(n, seed, min_moves=4, max_moves=24):
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        g = Connect4()
        for _ in range(rng.randint(min_moves, max_moves)):
            g.play(rng.choice(g.valid_moves()))
            if g.is_over():
                break
        if not g.is_over():
            out.append(g)
    return out


# Slow simple versions to check the fast bitboard ones against

# Same scoring as heuristic A but just looping over the 6x7 list
def ref_window_score(board, me):
    opp = 2 if me == 1 else 1
    lines = []
    for r in range(ROW):
        for c in range(COL - 3):
            lines.append([board[r][c + i] for i in range(4)])
    for c in range(COL):
        for r in range(ROW - 3):
            lines.append([board[r + i][c] for i in range(4)])
    for r in range(ROW - 3):
        for c in range(COL - 3):
            lines.append([board[r + i][c + i] for i in range(4)])
            lines.append([board[r + 3 - i][c + i] for i in range(4)])
    score = 0
    for w in lines:
        m, o, e = w.count(me), w.count(opp), w.count(EMPTY)
        if m == 3 and e == 1:
            score += 5
        elif m == 2 and e == 2:
            score += 2
        elif o == 3 and e == 1:
            score -= 4
    return score


# Empty cells where player would make four (ignores gravity)
def ref_winning_cells(game, player):
    cells = set()
    for r in range(ROW):
        for c in range(COL):
            if game.board[r][c] == EMPTY:
                game.board[r][c] = player
                if game._wins_at(r, c):
                    cells.add((r, c))
                game.board[r][c] = EMPTY
    return cells


def bits_to_cells(bits):
    return {(ROW - 1 - (i % B.H1), i // B.H1) for i in range(bits.bit_length()) if bits >> i & 1}


# Bitboard

class TestBitboard(unittest.TestCase):
    def test_conversion_matches_notebook_board(self):
        for g in random_positions(200, seed=1):
            me, opp, mask = B.from_game(g)
            for r in range(ROW):
                for c in range(COL):
                    bit = 1 << (c * B.H1 + ROW - 1 - r)
                    v = g.board[r][c]
                    self.assertEqual(bool(me & bit), v == g.current)
                    self.assertEqual(bool(opp & bit), v not in (EMPTY, g.current))

    def test_drop_and_win_match_notebook_rules(self):
        rng = random.Random(2)
        for _ in range(300):
            g = Connect4()
            while not g.is_over():
                col = rng.choice(g.valid_moves())
                me, opp, mask = B.from_game(g)
                stone = B.drop(mask, col)
                g.play(col)
                r, c = g.last_move
                self.assertEqual(stone, 1 << (c * B.H1 + ROW - 1 - r))
                self.assertEqual(B.is_win(me | stone), g.winner is not None)

    def test_full_column_not_playable(self):
        g = game_from([0] * ROW)
        _, _, mask = B.from_game(g)
        self.assertFalse(B.can_play(mask, 0))
        self.assertTrue(B.can_play(mask, 1))


# Heuristics

class TestHeuristics(unittest.TestCase):
    def test_heuristic_a_matches_reference(self):
        for g in random_positions(300, seed=3):
            ai, opp, mask = B.from_game(g)
            self.assertEqual(H.heuristic_a(ai, opp, mask), ref_window_score(g.board, g.current))

    def test_winning_cells_match_reference(self):
        for g in random_positions(300, seed=4):
            ai, opp, mask = B.from_game(g)
            other = 2 if g.current == 1 else 1
            self.assertEqual(bits_to_cells(B.winning_cells(ai, mask)), ref_winning_cells(g, g.current))
            self.assertEqual(bits_to_cells(B.winning_cells(opp, mask)), ref_winning_cells(g, other))

    # P1 in the centre, P2 in the corner, P1 to move
    def test_heuristic_b_rewards_centre(self):
        ai, opp, mask = B.from_game(game_from([3, 0]))
        self.assertGreater(H.heuristic_b(ai, opp, mask), H.heuristic_a(ai, opp, mask))

    # Bottom cell of column 2 -> the 5 cells above it in column 2 and nothing else
    def test_cells_above_stays_in_its_column(self):
        above = H.cells_above(1 << (2 * B.H1))
        self.assertEqual(bits_to_cells(above), {(r, 2) for r in range(ROW - 1)})

    # Bottom row is X X X _ X so X has a threat on row 1
    # Row 1 is odd so that threat should count for more if X is the first player
    def test_heuristic_b_prefers_threats_on_good_rows(self):
        ai, opp, mask = B.from_game(game_from([0, 6, 1, 6, 2, 5, 4, 5]))
        self.assertTrue(B.winning_cells(ai, mask))
        as_first = H.heuristic_b(ai, opp, mask, ai_first=True)
        as_second = H.heuristic_b(ai, opp, mask, ai_first=False)
        self.assertGreater(as_first, as_second)


# Search

class TestSearch(unittest.TestCase):
    # Faster search must still give the same answer as plain minimax
    # Minimax scores every column so it knows every tied best move
    def check_same_as_minimax(self, positions, heuristic, **settings):
        for g in positions:
            bits = B.from_game(g)
            fast = S.SearchEngine(4, heuristic, seed=0, **settings)
            mm = S.SearchEngine(4, heuristic, alpha_beta=False)
            col, score = fast.search(*bits)
            _, score_mm = mm.search(*bits)
            best_mm = {c for c, v in mm.root_scores.items() if v == score_mm}
            self.assertEqual(score, score_mm)
            self.assertIn(col, best_mm)
            self.assertLessEqual(fast.nodes, mm.nodes)
            self.assertEqual(fast.stats["depth"], 4)

    # Our full AI, endgame=0 so it searches exactly depth 4 like minimax
    def test_alpha_beta_gives_same_result_as_plain_minimax(self):
        for h in ("A", "B"):
            self.check_same_as_minimax(random_positions(40, seed=5), h, endgame=0)

    # Only alpha beta on, the other speedups off
    def test_plain_alpha_beta_gives_same_result_as_minimax(self):
        self.check_same_as_minimax(random_positions(40, seed=8), "B", speedups=False)

    def test_default_depth_is_8(self):
        self.assertEqual(S.SearchEngine().depth, 8)

    # Even with almost no time it still finishes depth 8
    def test_always_searches_at_least_depth_8(self):
        e = S.SearchEngine(8, time_limit=0.001)
        e.choose_move(game_from([3, 3, 2, 4]))
        self.assertGreaterEqual(e.stats["depth"], 8)

    # With spare time it looks deeper than 8
    def test_spare_time_goes_deeper(self):
        e = S.SearchEngine(8, time_limit=1.0, seed=0)
        e.choose_move(game_from([3, 4, 4, 3, 4, 3, 4, 4, 3, 3, 0, 2, 0, 3, 6, 4, 0, 0]))
        self.assertGreater(e.stats["depth"], 8)
        self.assertLess(e.stats["time_s"], 2.0)

    # 14 empty cells left, so it searches right to the end of the game
    def test_endgame_searches_to_the_end(self):
        moves = [3, 4, 4, 3, 4, 3, 4, 4, 3, 3, 0, 2, 0, 3, 6, 4, 0, 0, 6, 2, 2, 2, 2, 2, 6, 6, 0, 0]
        e = S.SearchEngine(8, seed=0)
        e.choose_move(game_from(moves))
        self.assertEqual(e.stats["depth"], 42 - len(moves))

    # With a heuristic that scores everything 0 every column ties, so the pick should vary
    def test_ties_are_picked_at_random(self):
        picks = {S.SearchEngine(2, heuristic=lambda *args: 0, seed=s).choose_move(Connect4())
                 for s in range(20)}
        self.assertGreater(len(picks), 1)

    def test_refuses_finished_game(self):
        g = game_from([0, 1, 0, 1, 0, 1, 0])
        engine = S.SearchEngine()
        with self.assertRaises(ValueError):
            engine.choose_move(g)

    def test_returns_legal_move(self):
        e = S.SearchEngine(8)
        for g in random_positions(15, seed=6):
            self.assertIn(e.choose_move(g), g.valid_moves())

    def test_takes_immediate_win(self):
        self.assertEqual(S.SearchEngine(8).choose_move(game_from([0, 0, 1, 1, 2, 2])), 3)

    def test_win_before_block(self):
        self.assertEqual(S.SearchEngine(8).choose_move(game_from([0, 6, 1, 6, 2, 6])), 3)

    def test_blocks_immediate_loss(self):
        self.assertEqual(S.SearchEngine(8).choose_move(game_from([0, 6, 1, 6, 2])), 3)
        self.assertEqual(S.SearchEngine(8).choose_move(game_from([0, 2, 1, 2, 0, 2])), 2)

    # Bottom row is _ _ O O _ _ X so it has to break it up with column 1 or 4
    # Column 6 is fine too, it makes three in a column so O has to block that first
    # Searches from depth 4 to 12 all agree only 1, 4 and 6 dont lose
    def test_stops_open_ended_three(self):
        for seed in range(5):
            move = S.SearchEngine(8, seed=seed).choose_move(game_from([6, 2, 6, 3]))
            self.assertIn(move, (1, 4, 6))

    def test_beats_random_player(self):
        rng = random.Random(7)
        e = S.SearchEngine(8)
        for i in range(10):
            g = Connect4()
            ai_player = 1 if i % 2 == 0 else 2
            while not g.is_over():
                col = e.choose_move(g) if g.current == ai_player else rng.choice(g.valid_moves())
                g.play(col)
            self.assertEqual(g.winner, ai_player)


if __name__ == "__main__":
    unittest.main(verbosity=2)
