# Heuristics for the AI
# Guesses how good an unfinished board is, higher is better for the AI
#
# Each one takes (ai, opp, mask, ai_first)
# ai_first is True when the AI went first (Player 1)

from bitboard import BOARD, CENTRE_MASK, DIRECTIONS, EVEN_ROWS, ODD_ROWS, winning_cells


# Count the lines of 4 that have 3 of my pieces, and the ones that have 2
# Lines with any of their pieces dont count
# Shifting lines up all 4 cells of every line at once
def window_counts(me, opp):
    free = BOARD & ~opp
    threes = twos = 0
    for s in DIRECTIONS:
        start = free & (free >> s) & (free >> 2 * s) & (free >> 3 * s)
        x0, x1, x2, x3 = me, me >> s, me >> 2 * s, me >> 3 * s
        a, b = x0 ^ x1, x0 & x1   # first pair has 1 piece / 2 pieces
        c, d = x2 ^ x3, x2 & x3   # second pair has 1 piece / 2 pieces
        threes += (start & ((b & c) | (d & a))).bit_count()
        twos += (start & ((b & ~(c | d)) | (d & ~(a | b)) | (a & c))).bit_count()
    return threes, twos


# Heuristic A, window scoring only
# 3 AI + 1 empty = +5, 2 AI + 2 empty = +2, 3 opponent + 1 empty = -4
def heuristic_a(ai, opp, mask, ai_first=True):
    ai3, ai2 = window_counts(ai, opp)
    opp3, _ = window_counts(opp, ai)
    return 5 * ai3 + 2 * ai2 - 4 * opp3


# Every cell above these ones in the same column
def cells_above(cells):
    above = 0
    up = (cells << 1) & BOARD
    while up:
        above |= up
        up = (up << 1) & BOARD
    return above


# Heuristic B = heuristic A + centre bonus + threats
#
# Centre: +3 for each AI piece in the middle column
#
# A threat is an empty cell where one more piece wins
# 1) A threat above the other player's threat in the same column is dead,
#    the lower one gets used first
# 2) Player 1 wants threats on odd rows, Player 2 wants them on even rows,
#    when the board fills up that decides who gets to use theirs
# 3) Two threats right on top of each other are nearly a win,
#    blocking the bottom one lets you play the top one
#
#   AI threat               +4, or +12 on a good row for the AI
#   opponent threat         -6, or -16 on a good row for the opponent
#   two threats stacked     +20 for the AI, -25 for the opponent
def heuristic_b(ai, opp, mask, ai_first=True):
    score = heuristic_a(ai, opp, mask)
    score += 3 * (ai & CENTRE_MASK).bit_count()

    ai_good, opp_good = (ODD_ROWS, EVEN_ROWS) if ai_first else (EVEN_ROWS, ODD_ROWS)
    ai_t = winning_cells(ai, mask)
    opp_t = winning_cells(opp, mask)
    ai_live = ai_t & ~cells_above(opp_t)
    opp_live = opp_t & ~cells_above(ai_t)

    score += 4 * ai_live.bit_count() + 8 * (ai_live & ai_good).bit_count()
    score -= 6 * opp_live.bit_count() + 10 * (opp_live & opp_good).bit_count()
    score += 20 * (ai_t & (ai_t << 1)).bit_count()
    score -= 25 * (opp_t & (opp_t << 1)).bit_count()
    return score


HEURISTICS = {"A": heuristic_a, "B": heuristic_b}
