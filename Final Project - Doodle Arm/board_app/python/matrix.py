# Doodle Arm - LED matrix text (13 x 8). Python does the font and scrolling and sends whole frames to the
# MCU with Bridge.call("frame", r0..r7): one int per row, bit c = column c (bit 0 = leftmost).
import time

SCROLL_S = 0.09        # seconds per one-column scroll step
TOP_ROW = 2            # the 5-row font sits on matrix rows 2..6

# ---- 3x5 font: one int per row, bit 2 = leftmost column ----
FONT = {
    "A": (2, 5, 7, 5, 5), "B": (6, 5, 6, 5, 6), "C": (3, 4, 4, 4, 3), "D": (6, 5, 5, 5, 6),
    "E": (7, 4, 6, 4, 7), "F": (7, 4, 6, 4, 4), "G": (3, 4, 5, 5, 3), "H": (5, 5, 7, 5, 5),
    "I": (7, 2, 2, 2, 7), "J": (1, 1, 1, 5, 2), "K": (5, 5, 6, 5, 5), "L": (4, 4, 4, 4, 7),
    "M": (5, 7, 7, 5, 5), "N": (6, 5, 5, 5, 5), "O": (2, 5, 5, 5, 2), "P": (6, 5, 6, 4, 4),
    "Q": (2, 5, 5, 6, 3), "R": (6, 5, 6, 5, 5), "S": (3, 4, 2, 1, 6), "T": (7, 2, 2, 2, 2),
    "U": (5, 5, 5, 5, 7), "V": (5, 5, 5, 5, 2), "W": (5, 5, 7, 7, 5), "X": (5, 5, 2, 5, 5),
    "Y": (5, 5, 2, 2, 2), "Z": (7, 1, 2, 4, 7),
    "0": (7, 5, 5, 5, 7), "1": (2, 6, 2, 2, 7), "2": (7, 1, 7, 4, 7), "3": (7, 1, 7, 1, 7),
    "4": (5, 5, 7, 1, 1), "5": (7, 4, 7, 1, 7), "6": (7, 4, 7, 5, 7), "7": (7, 1, 2, 2, 2),
    "8": (7, 5, 7, 5, 7), "9": (7, 5, 7, 1, 7),
    " ": (0, 0, 0, 0, 0), "!": (2, 2, 2, 0, 2), "?": (6, 1, 2, 0, 2), ".": (0, 0, 0, 0, 2),
    ",": (0, 0, 0, 2, 4), "-": (0, 0, 7, 0, 0), ":": (0, 2, 0, 2, 0), "'": (2, 2, 0, 0, 0),
    "+": (0, 2, 7, 2, 0), "/": (1, 1, 2, 4, 4), "=": (0, 7, 0, 7, 0), "#": (5, 7, 5, 7, 5),
}


def text_to_cols(text):
    """Text -> list of matrix columns (5 bits each, bit 0 = top row), 1 blank column between letters."""
    cols = []
    for ch in text.upper():
        glyph = FONT.get(ch, FONT["?"])
        for x in range(3):
            cols.append(sum(((glyph[r] >> (2 - x)) & 1) << r for r in range(5)))
        cols.append(0)
    return cols[:-1]


# idle picture: a pencil pointing right (5 rows, drawn on matrix rows 2..6)
PENCIL_ART = (
    ".XXXXXXXX..",
    "X.......XX.",
    "X........XX",
    "X.......XX.",
    ".XXXXXXXX..",
)
PENCIL = [sum((PENCIL_ART[r][c] == "X") << r for r in range(5)) for c in range(len(PENCIL_ART[0]))]


class Matrix:
    """Shows text: centered if it fits in 13 columns, otherwise scrolling right to left forever.
    `shown` turns True once the whole text has been on screen (right away, or after one full scroll)."""

    def __init__(self, send):
        self.send = send                     # function(rows) that puts 8 row ints on the matrix
        self.cols, self.offset, self.scrolling, self.shown = [], 0, False, True
        self.next_step = 0
        self.dirty = True

    def show(self, text):
        self.show_cols(text_to_cols(text))

    def idle(self):
        """Nothing to show: the pencil, so the matrix never looks dead."""
        self.show_cols(PENCIL)

    def show_cols(self, cols):
        self.cols = list(cols)
        self.scrolling = len(self.cols) > 13
        self.offset = -13 if self.scrolling else -((13 - len(self.cols)) // 2)
        self.shown = not self.scrolling
        self.dirty = True

    def tick(self):
        now = time.time()
        if self.scrolling and now >= self.next_step:
            self.next_step = now + SCROLL_S
            self.offset += 1
            if self.offset > len(self.cols):     # text has fully left the screen: start over
                self.offset = -13
                self.shown = True
            self.dirty = True
        if self.dirty:
            rows = [0] * 8
            for c in range(13):
                i = self.offset + c
                if 0 <= i < len(self.cols):
                    for r in range(5):
                        if (self.cols[i] >> r) & 1:
                            rows[TOP_ROW + r] |= 1 << c
            self.send(rows)
            self.dirty = False
