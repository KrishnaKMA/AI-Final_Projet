# Unit tests for the Connect4 game
# Run with: python -m unittest test_game -v

import unittest

from load_game import load_engine

E = load_engine()
Connect4, ROW, COL, EMPTY, P1, P2 = (E[k] for k in ("Connect4", "ROW", "COL", "EMPTY", "P1", "P2"))


def play_all(game, cols):
    for c in cols:
        assert game.play(c), f"move {c} got rejected"


# Board setup

class TestBoardSetup(unittest.TestCase):
    def test_empty_board(self):
        g = Connect4()
        self.assertEqual(len(g.board), ROW)
        self.assertTrue(all(len(r) == COL for r in g.board))
        self.assertTrue(all(cell == EMPTY for r in g.board for cell in r))
        self.assertEqual(g.current, P1)
        self.assertIsNone(g.winner)
        self.assertEqual(g.valid_moves(), list(range(COL)))


# Moves

class TestMoves(unittest.TestCase):
    def test_piece_falls_to_bottom(self):
        g = Connect4()
        g.play(3)
        self.assertEqual(g.board[ROW - 1][3], P1)
        self.assertEqual(g.last_move, (ROW - 1, 3))

    def test_pieces_stack(self):
        g = Connect4()
        play_all(g, [3, 3])
        self.assertEqual(g.board[ROW - 1][3], P1)
        self.assertEqual(g.board[ROW - 2][3], P2)

    def test_turns_alternate(self):
        g = Connect4()
        g.play(0)
        self.assertEqual(g.current, P2)
        g.play(1)
        self.assertEqual(g.current, P1)

    def test_out_of_range_rejected(self):
        g = Connect4()
        self.assertFalse(g.play(-1))
        self.assertFalse(g.play(COL))
        self.assertEqual(g.moves_played, 0)

    def test_full_column_rejected(self):
        g = Connect4()
        play_all(g, [0] * ROW)
        self.assertFalse(g.is_valid_move(0))
        self.assertFalse(g.play(0))
        self.assertNotIn(0, g.valid_moves())

    def test_no_moves_after_win(self):
        g = Connect4()
        play_all(g, [0, 1, 0, 1, 0, 1, 0])
        self.assertEqual(g.winner, P1)
        self.assertFalse(g.play(2))
        self.assertEqual(g.valid_moves(), [])

    def test_winner_stays_current(self):
        g = Connect4()
        play_all(g, [0, 1, 0, 1, 0, 1, 0])
        self.assertEqual(g.current, P1)


# Win detection

class TestWinDetection(unittest.TestCase):
    def test_horizontal(self):
        g = Connect4()
        play_all(g, [0, 0, 1, 1, 2, 2, 3])
        self.assertEqual(g.winner, P1)

    def test_vertical(self):
        g = Connect4()
        play_all(g, [6, 5, 6, 5, 6, 5, 6])
        self.assertEqual(g.winner, P1)

    def test_diagonal_up_right(self):
        g = Connect4()
        play_all(g, [0, 1, 1, 2, 2, 3, 2, 3, 3, 6, 3])
        self.assertEqual(g.winner, P1)

    def test_diagonal_down_right(self):
        g = Connect4()
        play_all(g, [6, 5, 5, 4, 4, 3, 4, 3, 3, 0, 3])
        self.assertEqual(g.winner, P1)

    def test_player2_can_win(self):
        g = Connect4()
        play_all(g, [0, 6, 1, 6, 0, 6, 1, 6])
        self.assertEqual(g.winner, P2)

    # X X _ X then X fills the gap
    def test_win_by_filling_middle_gap(self):
        g = Connect4()
        play_all(g, [0, 0, 1, 1, 3, 3, 2])
        self.assertEqual(g.winner, P1)

    def test_three_is_not_a_win(self):
        g = Connect4()
        play_all(g, [0, 0, 1, 1, 2])
        self.assertIsNone(g.winner)

    def test_broken_line_not_a_win(self):
        g = Connect4()
        play_all(g, [0, 6, 1, 6, 2, 3, 4, 5])
        self.assertIsNone(g.winner)


# Draw and reset

class TestDrawAndReset(unittest.TestCase):
    # Fills the whole board without anyone getting 4 in a row
    DRAW_SEQ = [0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0,
                2, 3, 2, 3, 2, 3, 3, 2, 3, 2, 3, 2,
                4, 5, 4, 5, 4, 5, 5, 4, 5, 4, 5, 4,
                6, 6, 6, 6, 6, 6]

    def test_full_board_draw(self):
        g = Connect4()
        play_all(g, self.DRAW_SEQ)
        self.assertIsNone(g.winner)
        self.assertTrue(g.is_draw())
        self.assertTrue(g.is_over())
        self.assertEqual(g.valid_moves(), [])

    def test_not_over_at_start(self):
        self.assertFalse(Connect4().is_over())

    def test_reset(self):
        g = Connect4()
        play_all(g, [0, 1, 0, 1, 0, 1, 0])
        g.reset()
        self.assertIsNone(g.winner)
        self.assertEqual(g.moves_played, 0)
        self.assertEqual(g.current, P1)
        self.assertTrue(all(cell == EMPTY for r in g.board for cell in r))


if __name__ == "__main__":
    unittest.main(verbosity=2)
