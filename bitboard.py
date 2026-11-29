# Board helpers for the AI
#
# The AI keeps the board as bitboards because it is much faster than the 6x7 list
# Each player's pieces are the 1 bits of one number
# Cell (col, row) is bit col * 7 + row, row 0 is the bottom
# Each column has a 7th bit that stays empty so a line cant wrap into the next column

ROWS, COLS = 6, 7
H1 = ROWS + 1                                     # bits per column
BOTTOM = sum(1 << (c * H1) for c in range(COLS))  # bottom cell of each column
BOARD = BOTTOM * ((1 << ROWS) - 1)                # all 42 real cells
COL_MASK = [((1 << ROWS) - 1) << (c * H1) for c in range(COLS)]
TOP_CELL = [1 << (c * H1 + ROWS - 1) for c in range(COLS)]
CENTRE_MASK = COL_MASK[COLS // 2]

# Odd rows are 1, 3 and 5 counting from the bottom, even rows are 2, 4 and 6
ODD_ROWS = BOTTOM * 0b010101
EVEN_ROWS = BOARD ^ ODD_ROWS

DIRECTIONS = (1, H1, H1 - 1, H1 + 1)  # vertical, horizontal, both diagonals


# Bit where a piece dropped in col lands
def drop(mask, col):
    return (mask + (1 << (col * H1))) & COL_MASK[col]


def can_play(mask, col):
    return not (mask & TOP_CELL[col])


# Every cell a piece could be dropped into right now
def playable(mask):
    return (mask + BOTTOM) & BOARD


# Which column a single bit is in
def column_of(bit):
    return (bit.bit_length() - 1) // H1


# Does p have four in a row
# Shifting lines each piece up with its neighbour in one direction
def is_win(p):
    for s in DIRECTIONS:
        m = p & (p >> s)
        if m & (m >> (2 * s)):
            return True
    return False


# Empty cells where one more piece of p makes four
def winning_cells(p, mask):
    r = (p << 1) & (p << 2) & (p << 3)  # vertical only from below
    for s in (H1, H1 - 1, H1 + 1):
        pair = (p << s) & (p << 2 * s)
        r |= pair & (p << 3 * s)
        r |= pair & (p >> s)
        pair = (p >> s) & (p >> 2 * s)
        r |= pair & (p << s)
        r |= pair & (p >> 3 * s)
    return r & (BOARD ^ mask)


# Turn the notebook board into (me, opponent, mask)
# me is whoever's turn it is, mask is every filled cell
def from_game(game):
    me = opp = 0
    for r in range(ROWS):
        for c in range(COLS):
            v = game.board[r][c]
            if v:
                bit = 1 << (c * H1 + (ROWS - 1 - r))  # notebook row 0 is the top
                if v == game.current:
                    me |= bit
                else:
                    opp |= bit
    return me, opp, me | opp
