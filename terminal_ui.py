"""True Color na terminalach RGB. Klawiaturę, zmianę rozmiaru i wyjście obsługuje curses."""

import curses
import os
import sys
import unicodedata
from functools import lru_cache
from itertools import groupby
from operator import itemgetter


BACKGROUND = 0x000000
SELECTION = 0x24352C
TEXT = 0xCCCCCC


def supports_rgb():
    return (os.getenv("COLORTERM", "").lower() in ("truecolor", "24bit")
            and os.getenv("LMTOP_COLOR", "auto") != "256"
            and sys.stdout.isatty() and curses.has_colors() and curses.COLORS >= 256)


def blend(a, b, fraction):
    return sum(round(((a >> shift) & 255) * (1 - fraction) + ((b >> shift) & 255) * fraction) << shift
               for shift in (16, 8, 0))


def rgb(value):
    return "%d;%d;%d" % (value >> 16, (value >> 8) & 255, value & 255)


class RGBScreen:
    """Bufor wierszy. Każda klatka wysyła tylko zmienione wiersze w jednym zapisie."""

    def __init__(self, window):
        self.window = window
        self.terminal = False
        self.styles = [(TEXT, BACKGROUND)]
        self.previous = []
        self.size = None

    def palette(self, terminal):
        self.terminal = terminal
        self.styles = [(9, None)] if terminal else [(TEXT, BACKGROUND)]
        self.escape.cache_clear()
        self.size = None

    def style(self, fg, bg=BACKGROUND):
        self.styles.append((fg, bg))
        return len(self.styles) - 1

    @lru_cache(maxsize=256)
    def escape(self, style):
        flags = curses.A_BOLD | curses.A_DIM | curses.A_REVERSE
        fg, bg = self.styles[style & ~flags]
        ink = str(30 + fg) if self.terminal else "38;2;%s;48;2;%s" % (rgb(fg), rgb(bg))
        codes = ["0", ink]
        for flag, code in ((curses.A_BOLD, "1"), (curses.A_DIM, "2"), (curses.A_REVERSE, "7")):
            if style & flag:
                codes.append(code)
        return "\x1b[" + ";".join(codes) + "m"

    def getmaxyx(self):
        return self.window.getmaxyx()

    def getch(self):
        return self.window.getch()

    def erase(self):
        h, w = self.getmaxyx()
        if self.size != (h, w):
            self.window.erase()
            self.window.refresh()
            self.size = (h, w)
            self.previous = [None] * h
        self.rows = [[(" ", 0)] * w for _ in range(h)]

    def addstr(self, y, x, text, style):
        # Żadnych sekwencji sterujących z nazw modeli ani komunikatów CLI.
        row = self.rows[y]
        for ch in text:
            if x >= len(row):
                break
            if not ch.isprintable():
                ch = " "
            if unicodedata.combining(ch):
                continue
            wide = unicodedata.east_asian_width(ch) in ("W", "F")
            if wide and x + 1 == len(row):
                break
            row[x] = ch, style
            x += 1
            if wide:
                row[x] = "", style
                x += 1

    def refresh(self):
        chunks = []
        for i, row in enumerate(self.rows):
            if row == self.previous[i]:
                continue
            chunks.append("\x1b[%d;1H" % (i + 1))
            for style, cells in groupby(row, itemgetter(1)):
                chunks.append(self.escape(style))
                chunks.append("".join(ch for ch, _ in cells))
        self.previous = self.rows
        if chunks:
            sys.stdout.write("".join(chunks) + "\x1b[0m")
            sys.stdout.flush()
