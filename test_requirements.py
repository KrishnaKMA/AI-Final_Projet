# Requirement tests for the game and the finished AI
# These check goals for the project, a failing one means a goal isnt met yet
#
# Speed is tested on the AI we play with (depth 8 minimum + 1 second to look deeper),
# one move at a time like in a real game
# Strength matches use the same AI without the extra second, so the results
# come out exactly the same every run (how deep it gets in 1 second depends on the computer)
# The opponents are plain searches that look exactly 2 or 6 moves ahead and nothing else
#
# TestQuickRequirements runs in seconds
# TestSpeedRequirement takes about a minute
# TestMatchRequirements plays 294 games on all CPU cores (a few minutes)
# Run with: python -m unittest test_requirements -v

import json
import os
import unittest
from concurrent.futures import ProcessPoolExecutor

from experiments_depth8 import match
from load_game import load_engine
from search import SearchEngine

E = load_engine()
Connect4 = E["Connect4"]
HERE = os.path.dirname(os.path.abspath(__file__))

# (depth, heuristic, alpha_beta, endgame)
OUR_AI = (8, "B", True, 16)
OUR_AI_WITH_A = (8, "A", True, 16)
PLAIN_DEPTH_2 = (2, "B", True, 0)
PLAIN_DEPTH_6 = (6, "B", True, 0)
TIME_LIMIT = 1.0

MAX_MOVE_SECONDS = 2.0
MIN_WIN_RATE_VS_DEPTH2 = 0.90
MIN_WIN_RATE_VS_DEPTH6 = 0.60
MIN_WIN_RATE_B_VS_A = 0.55


def ai_vs_ai_moves():
    g = Connect4()
    engines = {1: SearchEngine(), 2: SearchEngine()}
    moves = []
    while not g.is_over():
        col = engines[g.current].choose_move(g)
        g.play(col)
        moves.append(col)
    return moves


# Quick ones

class TestQuickRequirements(unittest.TestCase):
    # Bad input should just be rejected, not crash the game
    def test_non_integer_column_rejected(self):
        for bad in ("3", 2.5, None):
            with self.subTest(column=bad):
                self.assertFalse(Connect4().play(bad))

    # The AI shouldnt pick a move once someone has already won
    def test_ai_refuses_finished_game(self):
        g = Connect4()
        for c in [0, 1, 0, 1, 0, 1, 0]:
            g.play(c)
        engine = SearchEngine()
        with self.assertRaises(ValueError):
            engine.choose_move(g)

    # Two AI vs AI games from an empty board should not be move for move identical
    def test_ai_vs_ai_games_vary(self):
        self.assertNotEqual(ai_vs_ai_moves(), ai_vs_ai_moves(),
                            "both games were exactly the same")


# Speed

class TestSpeedRequirement(unittest.TestCase):
    # The 100 positions the old depth 8 AI found slowest in 294 test games
    # (up to 1.7 million states and 98 seconds for one move)
    # Every one should now take under 2 seconds with the AI we play with
    def test_every_move_under_2_seconds(self):
        with open(os.path.join(HERE, "results", "hardest_positions.json")) as f:
            positions = json.load(f)
        slowest = 0
        for p in positions:
            g = Connect4()
            for c in p["moves"]:
                g.play(c)
            engine = SearchEngine(depth=8, time_limit=TIME_LIMIT, seed=0)
            engine.choose_move(g)
            slowest = max(slowest, engine.stats["time_s"])
        self.assertLess(slowest, MAX_MOVE_SECONDS, f"slowest move took {slowest:.2f}s")


# Slow ones that play full matches

class TestMatchRequirements(unittest.TestCase):
    # Play the matches once and share the results between the tests
    # Each match is 49 two move openings x 2 sides = 98 games
    @classmethod
    def setUpClass(cls):
        with ProcessPoolExecutor() as pool:
            cls.vs_depth2 = match(pool, OUR_AI, PLAIN_DEPTH_2)
            cls.vs_depth6 = match(pool, OUR_AI, PLAIN_DEPTH_6)
            cls.b_vs_a = match(pool, OUR_AI, OUR_AI_WITH_A)

    # Strength: our AI should beat plain depth 2 in at least 90% of games
    def test_ai_beats_depth2_90_percent(self):
        m = self.vs_depth2
        rate = m["a_wins"] / m["games"]
        self.assertGreaterEqual(rate, MIN_WIN_RATE_VS_DEPTH2,
                                f"won {m['a_wins']}/{m['games']} ({rate:.0%}), "
                                f"lost {m['b_wins']}, drew {m['draws']}")

    # Strength: our AI should beat plain depth 6 in at least 60% of games
    def test_ai_beats_depth6_60_percent(self):
        m = self.vs_depth6
        rate = m["a_wins"] / m["games"]
        self.assertGreaterEqual(rate, MIN_WIN_RATE_VS_DEPTH6,
                                f"won {m['a_wins']}/{m['games']} ({rate:.0%}), "
                                f"lost {m['b_wins']}, drew {m['draws']}")

    # Heuristic: B should beat A in more than 55% of games, everything else the same
    def test_heuristic_b_beats_a(self):
        m = self.b_vs_a
        rate = m["a_wins"] / m["games"]
        self.assertGreater(rate, MIN_WIN_RATE_B_VS_A,
                           f"B won {m['a_wins']}/{m['games']} ({rate:.0%}), "
                           f"A won {m['b_wins']}, drew {m['draws']}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
