"""Render the captioned video from the recorded games in traces/ (see record_games.py). Needs numpy, Pillow, ffmpeg.

  python make_video.py                 render every scene and join them into minesweeper_agent.mp4
  python make_video.py --stills DIR    save one picture per caption instead (quick check)

Every board, risk color and click is taken from a recorded game of the trained HRM-Medium. Win rates come from
6_paper/final_report.tex.
"""
import argparse
import functools
import json
import math
import multiprocessing as mp
import os
import pickle
import subprocess
import tempfile
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
W, H, FPS = 1920, 1080, 30
CAP_Y = 930                                              # the caption band fills the frame below this line
PAPER, INK, MUTED, LINE = '#f7f7f4', '#1b2333', '#5d6675', '#d5d9df'
BLUE, ORANGE, GREEN, RED, GRAY = '#257de0', '#e8710a', '#14866d', '#c7304a', '#98a1ae'
COVER, OPEN = '#b9c3d0', '#ffffff'
NUM = {1: '#257de0', 2: '#14866d', 3: '#c7304a', 4: '#5b3fa8', 5: '#96451c', 6: '#0f7f8c', 7: '#1b2333', 8: '#5d6675'}
HEAT = [(0, '#2fa98a'), (.08, '#8ccf9c'), (.25, '#f3d679'), (.5, '#f0934e'), (1, '#c7304a')]
WEIGHT = dict(bold=0, demi=2, medium=5, regular=7)


# ---------------------------------------------------------------------------------------------- drawing helpers
def rgb(c):
    return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) if isinstance(c, str) else tuple(c)


def mix(a, b, t):
    return tuple(round(x + (y - x) * t) for x, y in zip(rgb(a), rgb(b)))


def heat(p):
    for (a, ca), (b, cb) in zip(HEAT, HEAT[1:]):
        if p <= b:
            return mix(ca, cb, (p - a) / (b - a))
    return rgb(HEAT[-1][1])


def ease(t):
    t = min(1, max(0, t))
    return t * t * (3 - 2 * t)


@functools.lru_cache(None)
def font(size, weight='medium'):
    return ImageFont.truetype('/System/Library/Fonts/Avenir Next.ttc', size, index=WEIGHT[weight])


def text(im, xy, s, size=36, weight='medium', color=INK, anchor='la'):
    ImageDraw.Draw(im).text(xy, s, font=font(size, weight), fill=rgb(color), anchor=anchor, spacing=size * .35)


def wrap(s, size, width, weight='medium'):
    out = ['']
    for w in s.split():
        t = (out[-1] + ' ' + w).strip()
        if font(size, weight).getlength(t) > width:
            out.append(w)
        else:
            out[-1] = t
    return out


def para(im, xy, s, size, width, weight='medium', color=INK, lead=1.35):
    for i, l in enumerate(wrap(s, size, width, weight)):
        text(im, (xy[0], xy[1] + i * size * lead), l, size, weight, color)


@functools.lru_cache(4096)
def shape(w, h, r, fill, line, lw):
    k = 4
    s = Image.new('RGBA', (w * k, h * k), rgb(line or fill or '#ffffff') + (0,))
    ImageDraw.Draw(s).rounded_rectangle((0, 0, w * k - 1, h * k - 1), r * k, fill=rgb(fill) + (255,) if fill else None,
                                        outline=rgb(line) + (255,) if line else None, width=lw * k)
    return s.resize((w, h), Image.LANCZOS)


def box(im, x, y, w, h, r=10, fill=None, line=None, lw=2, alpha=1.0):
    if w < 1 or h < 1:
        return
    s = shape(round(w), round(h), min(r, round(min(w, h) / 2)), fill, line, lw)
    a = s.getchannel('A')
    im.paste(s.convert('RGB'), (round(x), round(y)), a.point(lambda v: int(v * alpha)) if alpha < 1 else a)


def arrow(im, x0, y, x1, color=MUTED, lw=4):
    k, w = 4, round(x1 - x0)
    s = Image.new('RGBA', (w * k, 24 * k), rgb(color) + (0,))
    d = ImageDraw.Draw(s)
    d.line((0, 12 * k, (w - 12) * k, 12 * k), fill=rgb(color) + (255,), width=lw * k)
    d.polygon([((w - 18) * k, 2 * k), (w * k, 12 * k), ((w - 18) * k, 22 * k)], fill=rgb(color) + (255,))
    s = s.resize((w, 24), Image.LANCZOS)
    im.paste(s, (round(x0), round(y - 12)), s)


def faded(im, a, draw):
    """Draw onto im with opacity a."""
    if a >= 1:
        draw(im)
    elif a > 0:
        top = im.copy()
        draw(top)
        im.paste(Image.blend(im, top, a))


# ---------------------------------------------------------------------------------------------- the board
@functools.lru_cache(20000)
def tile(cell, kind, color=None, label=None, tcolor=None):
    """One square: kind 'cover', 'open' or 'mine'."""
    im = Image.new('RGB', (cell, cell), rgb(PAPER))
    r = max(1, cell // 9)
    if kind == 'open':
        box(im, 0, 0, cell - 1, cell - 1, r, OPEN, LINE, 1)
    else:
        box(im, 0, 0, cell - 1, cell - 1, r, color or COVER)
    if kind == 'mine' or kind == 'minex':
        q = round(cell * .5)
        box(im, (cell - 1 - q) / 2, (cell - 1 - q) / 2, q, q, q, INK if kind == 'minex' else '#6d7786')
    if label:
        big = kind == 'open' or label in 'abc'
        text(im, (cell / 2 - .5, cell / 2), label, max(7, round(cell * (.6 if big else .29))), 'demi', tcolor or INK, 'mm')
    return im


def order(m):
    """When each newly opened square appears (0..1): the wave starts at the clicked squares."""
    if 'order' not in m:
        new, cl = np.argwhere(m['after'] & ~m['before']), np.argwhere(m['click'])
        d = {tuple(c): float(np.abs(cl - c).max(1).min()) for c in new}
        top = max(d.values(), default=0) or 1
        m['order'] = {c: .65 * v / top for c, v in d.items()}
    return m['order']


def board(im, G, m, x0, y0, cell, look=0., opened=0., pick=0., labels=False, risk=None, end=0., mines=False):
    """Draw one move. look: strength of the risk colors, pick: of the click outline, opened: progress of the opening
    wave, end: progress of the reveal of all mines once the game is over."""
    p = m['steps'][-1] if risk is None else risk
    o = order(m)
    for y in range(p.shape[0]):
        for x in range(p.shape[1]):
            v, xy = int(G['counts'][y, x]), (x0 + x * cell, y0 + y * cell)
            op = tile(cell, 'open', None, str(v) if v else None, NUM.get(v))
            if m['before'][y, x]:
                im.paste(op, xy)
                continue
            q = float(p[y, x])
            lab = (f'{q * 100:.0f}%' if q >= .005 else '0%') if labels and look > .6 else None
            hit = m['hit'] and m['click'][y, x]
            if hit and opened > .3:
                t = tile(cell, 'minex', RED)
            elif G['mines'][y, x] and end > 0:
                t = tile(cell, 'mine', mix(COVER, '#d9dee5', round(end * 4) / 4))
            else:
                c = mix(COVER, heat(round(q, 3 if q < .1 else 2)), round(look * 6) / 6)
                t = tile(cell, 'cover', c, lab, '#ffffff' if q > .8 else None)
            if (y, x) in o and opened > 0:
                a = round(min(1, max(0, (opened - o[(y, x)]) / .35)) * 5) / 5
                t = op if a == 1 else Image.blend(t, op, a) if a > 0 else t
            im.paste(t, xy)
    if pick > 0:
        col = ORANGE if m['guess'] else INK
        g = 3 if cell > 20 else 1
        for y, x in np.argwhere(m['click']):
            box(im, x0 + x * cell - g, y0 + y * cell - g, cell - 1 + 2 * g, cell - 1 + 2 * g, cell // 9 + g, None, col,
                max(2, cell // 12), pick)


@functools.lru_cache(None)
def games(name):
    with open(os.path.join(HERE, 'traces', name + '.pkl'), 'rb') as f:       # our own files, from record_games.py
        return pickle.load(f)['games']


class Play:
    """A stretch of one game on the clock: moves a..b-1, each with a look (risk colors) and an opening phase."""
    def __init__(s, G, spans, a, b, t0):
        s.G, s.ev, t = G, [], t0
        for k in range(a, b):
            look, op = spans(k, G['moves'][k])
            s.ev.append((t, look, op, k))
            t += look + op
        s.t0, s.end = t0, t

    def at(s, t):
        """(move index, keyword arguments for board())"""
        if t < s.t0:
            return s.ev[0][3], {}
        for t0, look, op, k in s.ev:
            if t < t0 + look:
                u = t - t0
                return k, dict(look=ease(u / .2), pick=ease((u - look * .35) / .15))
            if t < t0 + look + op:
                u = (t - t0 - look) / op
                return k, dict(look=1 - ease((u - .5) / .5), opened=min(1, u * 1.25), pick=1 - ease(u * 2.5))
        return s.ev[-1][3], dict(opened=1., end=ease((t - s.end) / .6))

    def sounds(s):
        out = []
        for t0, look, op, k in s.ev:
            m = s.G['moves'][k]
            if m['guess'] and look > 1:
                out.append((t0 + look * .35, 'ask'))
            out.append((t0 + look, 'thud' if m['hit'] else 'tick'))
        last = s.ev[-1][3]
        if s.G['won'] and last == len(s.G['moves']) - 1:
            out.append((s.end + .1, 'win'))
        return out


# ---------------------------------------------------------------------------------------------- scenes
class Scene:
    """caps: (start, end, text). draw(im, t) paints everything above the caption band."""
    title = None
    sounds = ()

    def __init__(s):
        s.caps = []
        s.build()
        s.dur = s.caps[-1][1]

    def say(s, words, dur=None, until=None):
        t0 = s.caps[-1][1] if s.caps else 0.
        need = max(2.6, len(words) / 16 + .9)            # reading time
        t1 = until if until is not None else t0 + (dur or need)
        s.caps.append((t0, t1, words))
        return t1

    def frame(s, t):
        im = Image.new('RGB', (W, H), rgb(PAPER))
        if s.title:
            text(im, (60, 40), s.title, 44, 'demi')
        s.draw(im, t)
        d = ImageDraw.Draw(im)
        d.rectangle((0, CAP_Y, W, H), fill=rgb(INK))
        for a, b, words in s.caps:
            if a <= t < b and words:
                lines = wrap(words, 40, 1640)
                if len(lines) == 2:                       # even out the two lines
                    lines = next(l for w in range(700, 1660, 20) if len(l := wrap(words, 40, w)) == 2)
                k = min(1, (t - a) / .15)
                for i, l in enumerate(lines):
                    text(im, (W / 2, CAP_Y + 75 + (i - (len(lines) - 1) / 2) * 54), l, 40, 'medium',
                         mix(INK, '#ffffff', k), 'mm')
        a = min(1, t / .35, (s.dur - t) / .35)               # soft cut between scenes
        return Image.blend(Image.new('RGB', (W, H), rgb(PAPER)), im, max(0, ease(a))) if a < 1 else im


class Title(Scene):
    def build(s):
        s.G = games('30x16x99_s2')[2]
        s.p = Play(s.G, lambda k, m: (.09, .06), 0, len(s.G['moves']), .2)
        s.say('A neural network learned to judge the odds in Minesweeper. Watch it play.', 6.)

    def draw(s, im, t):
        k, kw = s.p.at(t)
        board(im, s.G, s.G['moves'][k], 960, 217, 31, **{**kw, 'pick': 0})
        text(im, (80, 270), 'Learning to play', 84, 'bold')
        text(im, (80, 370), 'Minesweeper', 84, 'bold')
        para(im, (80, 510), 'A neural network that reads the clues, estimates the risk of every square, and picks its own '
             'moves', 36, 760, color=MUTED)
        text(im, (80, 740), 'Han Wang, Nikolaus Salvatore, Sachan Patel, Sam Kappala', 28, 'demi')
        text(im, (80, 782), 'CS 530 final project', 28, color=MUTED)


class Rules(Scene):
    title = 'The game in 30 seconds'

    def build(s):
        s.t = [s.say('Minesweeper hides mines under a grid of squares. Open every safe square and you win. Open a mine '
                     'and you lose.'),
               s.say('A number counts the mines touching it. This 1 touches only a and b, so one of them hides a mine.'),
               s.say('The second 1 touches a, b and c. The mine under a or b already accounts for it.'),
               s.say('So c must be safe. Chains of small deductions like this are the whole game.'),
               s.say('But sometimes the clues run out, and you have to guess. That is the hard part.')]
        s.sounds = [(s.t[2] + .6, 'tick')]

    def draw(s, im, t):
        c, x0, y0 = 210, 240, 270
        a, b, d, e, _ = s.t
        two, safe = t >= b, t >= d
        for i, l in enumerate('abc'):
            on = t >= a and (i < 2 or two)
            col = '#f0934e' if on and i < 2 else COVER
            if i == 2 and safe:
                col = '#2fa98a'
            im.paste(tile(c, 'cover', rgb(col), l, '#ffffff' if i == 2 and safe else INK), (x0 + i * c, y0))
        for i in range(2):
            im.paste(tile(c, 'open', None, '1', NUM[1]), (x0 + i * c, y0 + c))
        if a <= t < b:
            box(im, x0 - 6, y0 - 6, 2 * c + 11, 2 * c + 11, 28, None, BLUE, 7)
        elif b <= t < d:
            box(im, x0 - 6, y0 - 6, 3 * c + 11, 2 * c + 11, 28, None, BLUE, 7)
        text(im, (x0, y0 + 2 * c + 40), 'The corner of a board. Gray squares are covered.', 28, color=MUTED)
        rows = [(0, 'Goal', 'Open every safe square.', INK), (a, 'First clue', 'One mine under a or b.', INK),
                (b, 'Second clue', 'Still one mine, among a, b and c.', INK), (d, 'Conclusion', 'c is safe.', GREEN),
                (e, 'And when clues run out?', 'Guess, as wisely as you can.', ORANGE)]
        for i, (t0, h, body, col) in enumerate(rows):
            def f(q, i=i, h=h, body=body, col=col):
                text(q, (1060, 205 + i * 132), h, 28, 'demi', MUTED)
                text(q, (1060, 243 + i * 132), body, 42, 'demi', col)
            faded(im, ease((t - t0) / .4), f)


def legend(im, x, y, w):
    for i in range(w):
        ImageDraw.Draw(im).line((x + i, y, x + i, y + 18), fill=heat(i / (w - 1)))
    text(im, (x, y + 28), 'Safe', 24, color=MUTED)
    text(im, (x + w, y + 28), 'Mine', 24, color=MUTED, anchor='ra')


def status(im, x, y, m, kw):
    """What the agent is doing on this move."""
    if not kw or kw.get('end', 0) > 0:
        return
    r = float(m['steps'][-1][m['click']].min())
    if m['guess']:
        text(im, (x, y), 'Guess', 30, 'demi', ORANGE)
        text(im, (x, y + 34), f'{r * 100:.0f}%' if r >= .01 else f'{r * 100:.1f}%', 92, 'bold', ORANGE)
        text(im, (x, y + 146), 'estimated risk of a mine', 26, color=MUTED)
    else:
        n = int(m['click'].sum())
        text(im, (x, y), 'Confident', 30, 'demi', GREEN)
        text(im, (x, y + 34), str(n), 92, 'bold', GREEN)
        text(im, (x, y + 146), f'square{"s" * (n > 1)} rated under 0.2% risk', 26, color=MUTED)


def progress(im, x, y, w, n, total):
    text(im, (x, y), 'Safe squares open', 26, color=MUTED)
    text(im, (x + w, y - 2), f'{n} / {total}', 28, 'demi', anchor='ra')
    box(im, x, y + 44, w, 16, 8, LINE)
    box(im, x, y + 44, w * n / total, 16, 8, BLUE)


class Beginner(Scene):
    title = 'Watch it think: a beginner board'

    def build(s):
        s.G = games('9x9x10_s1')[6]
        t = s.say('This is our trained agent on a 9 by 9 board with 10 mines. The top-left square is free.')
        spans = {0: (6.6, .8), 1: (2.6, .7), 2: (2.6, .7), 3: (2.2, .7), 4: (1.5, .7), 5: (1.2, .7), 6: (1.2, .7),
                 7: (1.4, 1.2), 8: (2.6, 1.0), 9: (2.6, 1.0)}
        s.p = Play(s.G, lambda k, m: spans[k], 0, 10, t)
        at = {k: a for a, _, _, k in s.p.ev}
        s.say('It gives every covered square a chance of hiding a mine. One clue settles nothing, so it takes the '
              'lowest risk: 9%.', until=at[1])
        s.say('Two more small risks, 9% and 7%. It survives all three.', until=at[3])
        s.say('Now the clues overlap. Some squares drop to 0%, and it opens only those.', until=at[6])
        s.say('Every opened number feeds the next look at the board.', until=at[8])
        s.say('The red squares are mines it has worked out from the numbers. Nobody marked them.', until=s.p.end)
        s.say('Solved. In our tests it won 89.9% of 3,000 games at this size.', 4.6)
        s.sounds = s.p.sounds()

    def draw(s, im, t):
        k, kw = s.p.at(t)
        m = s.G['moves'][k]
        board(im, s.G, m, 160, 125, 86, labels=True, **kw)
        x = 1080
        n = int((m['after'] if kw.get('opened', 0) > .5 else m['before']).sum())
        if t < s.p.t0:
            para(im, (x, 180), 'The colors you are about to see are the network\'s own risk estimates.', 36, 640)
        elif t >= s.p.end:
            text(im, (x, 180), 'Won', 92, 'bold', GREEN)
            text(im, (x, 300), '10 moves, 3 of them guesses', 32, color=MUTED)
        else:
            text(im, (x, 130), f'Move {k + 1}', 30, 'demi', MUTED)
            status(im, x, 190, m, kw)
        text(im, (x, 480), 'Estimated risk of a mine', 26, color=MUTED)
        legend(im, x, 522, 560)
        progress(im, x, 670, 560, n, 71)


class Inside(Scene):
    title = 'Inside one move'

    def build(s):
        s.m = games('9x9x10_s1')[6]['moves'][7]
        s.G = games('9x9x10_s1')[6]
        a = s.say('The board goes in as 12 numbers per square: which clue it shows, whether it is covered, and how '
                  'dense the mines are.')
        s.t0 = a
        s.step = 1.0
        b = s.say('Then two small networks take turns. A fast one works through the clues twice, a slow one updates the '
                  'overall picture.', until=a + 8.0)
        c = s.say('They repeat this four times per move. The risk map on the right is read out after each slow update.',
                  until=a + 14.5)
        s.c = c
        s.say('It is a Hierarchical Reasoning Model with 5.7 million parameters, and it carries its memory from move to '
              'move.')
        s.d = s.caps[-1][1]
        s.say('It trained on simulated games. The simulator knows where the mines are, so every wrong estimate could be '
              'corrected.')
        s.say('No human games, and no hand-written solver. It had to learn the logic from examples.')

    def draw(s, im, t):
        c = 44
        y0 = 250
        cy = y0 + 4.5 * c
        zero = np.zeros((9, 9), np.float32)
        board(im, s.G, s.m, 70, y0, c)
        text(im, (70 + 4.5 * c, y0 - 32), 'What it sees', 28, 'demi', anchor='mm')
        # 12 updates: fast, fast, slow, repeated four times
        u = (t - s.t0 - .3) / s.step
        k = -1 if u < 0 else min(12, int(u))
        arrow(im, 490, cy, 590, BLUE if k < 0 else MUTED)
        box(im, 610, y0 - 10, 700, 9 * c + 20, 24, '#ffffff', LINE, 2)
        fast, slow = 0 <= k < 12 and k % 3 < 2, 0 <= k < 12 and k % 3 == 2
        for x, on, name, sub, col in ((650, fast, 'Fast module', 'works through clues', BLUE),
                                      (990, slow, 'Slow module', 'keeps the big picture', ORANGE)):
            box(im, x, y0 + 40, 280, 170, 18, mix(col, '#ffffff', 0 if on else .88), col, 3)
            text(im, (x + 140, y0 + 104), name, 34, 'demi', '#ffffff' if on else INK, 'mm')
            text(im, (x + 140, y0 + 150), sub, 24, 'medium', '#ffffff' if on else MUTED, 'mm')
        arrow(im, 936, y0 + 125, 984, MUTED)
        text(im, (960, y0 + 246), 'One move = 12 updates', 26, color=MUTED, anchor='mm')
        for i in range(12):
            col = ORANGE if i % 3 == 2 else BLUE
            box(im, 664 + i * 50, y0 + 278, 42, 42, 10, col if i <= k else mix(col, '#ffffff', .8))
            text(im, (685 + i * 50, y0 + 300), 'S' if i % 3 == 2 else 'F', 24, 'demi', '#ffffff' if i <= k else col, 'mm')
        n = min(4, max(0, k // 3)) if k >= 0 else 0           # finished slow updates
        arrow(im, 1330, cy, 1430, ORANGE if n else MUTED)
        x1 = 1450
        board(im, s.G, s.m, x1, y0, c, look=1. if n else 0., risk=s.m['steps'][n - 1] if n else zero, labels=False,
              pick=1. if n == 4 else 0.)
        text(im, (x1 + 4.5 * c, y0 - 32), f'Risk map, reading {n} of 4' if n else 'Risk map', 28, 'demi', anchor='mm')
        if n == 4:
            text(im, (x1 + 4.5 * c, y0 + 9 * c + 28), 'Outlined: opened next', 26, color=MUTED, anchor='mm')
        facts = [('5.7 million', 'parameters'), ('3 × 3', 'convolutions over neighbors'),
                 ('7.3 hours', 'of GPU training'), ('776,004', 'training updates')]
        for i, (big, small) in enumerate(facts):
            def f(q, i=i, big=big, small=small):
                text(q, (70 + i * 455, 752), big, 48, 'bold')
                text(q, (70 + i * 455, 818), small, 25, color=MUTED)
            faded(im, ease((t - (s.c if i < 2 else s.d)) / .4), f)


class Expert(Scene):
    title = 'Expert level: 480 squares, 99 mines'

    def build(s):
        s.G = games('30x16x99_s1')[4]
        t = s.say('Now the expert board: 30 by 16 squares and 99 mines. Same network, nothing added.')

        def spans(k, m):
            if k in (35, 36):
                return 6.4, .9
            if k == 8:
                return 5.4, .7
            if k == 0:
                return 2.0, .8
            if m['guess']:
                return 1.5, .5
            return .55, .5
        s.p = Play(s.G, spans, 0, 37, t)
        at = {k: a for a, _, _, k in s.p.ev}
        s.say('Each flash of color is one look at the whole board. It opens every square it rates below 0.2% risk.',
              until=at[8])
        s.say('Here nothing is that safe, so it has to guess. It takes the smallest risk it sees, 11%.', until=at[9])
        s.say('The guess pays off. A long run of confident moves follows, up to 16 squares at a time.', until=at[17])
        s.say('Red squares are mines it has located. It simply leaves them alone.', until=at[23])
        s.say('The last corners are harder. Few clues reach them, so the small risks add up.', until=at[35])
        s.say('A sealed pocket on the top edge. Four mine layouts fit the clues, and no choice is safer than a coin flip.',
              until=at[36])
        s.say('It survives, and faces a second coin flip. The network says 41%. The exact answer is 50%.', until=s.p.end)
        s.say('It wins. 381 safe squares, 37 moves, 9 guesses, and some luck: one chance in four on those last two.', 6.6)
        s.sounds = s.p.sounds()

    def draw(s, im, t):
        k, kw = s.p.at(t)
        m, c, x0, y0 = s.G['moves'][k], 46, 60, 130
        board(im, s.G, m, x0, y0, c, **kw)
        x = 1490
        if t >= s.p.end:
            text(im, (x, 180), 'Won', 92, 'bold', GREEN)
        elif t >= s.p.t0:
            text(im, (x, 130), f'Move {k + 1}', 30, 'demi', MUTED)
            status(im, x, 180, m, kw)
        n = int((m['after'] if kw.get('opened', 0) > .5 else m['before']).sum())
        progress(im, x, 420, 370, n, 381)
        text(im, (x, 540), 'Guesses survived', 26, color=MUTED)
        done = [e for e in s.G['moves'][:k + (kw.get('opened', 0) > .5)] if e['guess']]
        for i, e in enumerate(done):
            r = float(e['steps'][-1][e['click']].min())
            box(im, x + i % 4 * 94, 584 + i // 4 * 58, 84, 46, 12, mix(ORANGE, '#ffffff', .85 - min(.6, r * 1.4)))
            text(im, (x + i % 4 * 94 + 42, 608 + i // 4 * 58), f'{r * 100:.0f}%' if r >= .01 else '<1%', 25, 'demi',
                 anchor='mm')
        legend(im, x, 806, 370)
        if k >= 35 and t < s.p.end and kw.get('pick', 0) > 0:
            y, xx = np.argwhere(m['click'])[0]
            box(im, x0 + 3 * c - 5, y0 - 5, 10 * c + 9, 3 * c + 9, 10, None, ORANGE, 4, kw['pick'])


class Loss(Scene):
    title = 'One square from winning'

    def build(s):
        s.G = games('30x16x99_s3')[5]
        t = s.say('Another expert game, 51 moves in. It has opened 380 of the 381 safe squares.')
        s.p = Play(s.G, lambda k, m: (11.5, .9), 51, 52, t)
        s.say('Two squares are left in the corner: one safe, one mine. The numbers around them fit either way.', until=t + 7)
        s.say('No amount of thinking can separate them. It has to pick one.', until=s.p.end - .9)
        s.say('Mine. Game over. The same coin flip that went its way in the last game went against it here.')
        s.say('So one game tells you little about a player. You have to watch many.')
        s.sounds = s.p.sounds()

    def draw(s, im, t):
        k, kw = s.p.at(t)
        m = s.G['moves'][k]
        board(im, s.G, m, 60, 130, 46, **kw)
        # close-up of the bottom-left corner
        c, X, Y = 82, 1480, 210
        sub = dict(G=dict(mines=s.G['mines'][12:, :5], counts=s.G['counts'][12:, :5]),
                   m=dict(before=m['before'][12:, :5], after=m['after'][12:, :5], click=m['click'][12:, :5],
                          steps=m['steps'][:, 12:, :5], guess=True, hit=True))
        text(im, (X, 150), 'Bottom-left corner', 28, 'demi', MUTED)
        board(im, sub['G'], sub['m'], X, Y, c - 4, labels=True, **kw)
        box(im, 60 - 5, 130 + 12 * 46 - 5, 5 * 46 + 9, 4 * 46 + 9, 10, None, ORANGE, 4)
        if t < s.p.t0:
            return
        if t < s.p.end - .6:
            text(im, (X, 590), '50 / 50', 80, 'bold', ORANGE)
            text(im, (X, 700), 'exact risk of either square', 26, color=MUTED)
        else:
            text(im, (X, 590), 'Lost', 80, 'bold', RED)
            text(im, (X, 700), '380 of 381 squares open', 26, color=MUTED)


class Many(Scene):
    title = '32 expert games at once'

    def build(s):
        s.g = [G for i in (1, 2, 3, 4) for G in games(f'30x16x99_s{i}')]
        s.t0, s.per = 1.2, .19
        s.stop = s.t0 + s.per * max(len(G['moves']) for G in s.g)
        early = sum(not G['won'] and len(G['moves']) <= 3 for G in s.g)
        assert early == 9 and sum(G['won'] for G in s.g) == 11
        s.say('Here are 32 games side by side. Nine end within three moves, because only the first square is guaranteed.',
              until=6.9)
        s.say('Others fall at the very last guess. Green frames are wins.', until=s.stop + .3)
        s.say('This batch: 11 wins out of 32. Over 1,500 test games, the agent wins 31.5%.', 5.6)
        s.sounds = [(s.t0 + s.per * len(G['moves']), 'win' if G['won'] else 'soft') for G in s.g]

    def draw(s, im, t):
        c, n = 7, 0
        lost = 0
        for i, G in enumerate(s.g):
            x, y = 64 + i % 8 * 228, 145 + i // 8 * 190
            u = (t - s.t0) / s.per
            k = min(len(G['moves']) - 1, max(0, int(u)))
            over = u >= len(G['moves'])
            m = G['moves'][k]
            if over:
                n, lost = n + G['won'], lost + (not G['won'])
                box(im, x - 7, y - 7, 30 * c + 13, 16 * c + 13, 8, GREEN if G['won'] else RED)
            board(im, G, m, x, y, c, look=0 if over or u < 0 else .9, opened=1. if over else 0.)
        text(im, (1856, 46), f'{n} won   {lost} lost   {32 - n - lost} playing', 32, 'demi', anchor='ra')


def bars(im, x, y, rows, scale, grow, h=54, gap=20, name=430):
    for i, (label, v, col) in enumerate(rows):
        yy = y + i * (h + gap)
        text(im, (x + name - 24, yy + h / 2), label, 30, 'medium', INK, 'rm')
        w = v * scale * ease(grow)
        box(im, x + name, yy, w, h, 6, col)
        text(im, (x + name + w + 16, yy + h / 2), f'{v * min(1, max(0, grow)):.1f}%', 34, 'demi', INK, 'lm')


class Results(Scene):
    title = 'How good is it?'

    def build(s):
        a = s.say('We tested it on thousands of fresh boards against a classical solver: hand-written logic that counts the '
                  'possibilities.')
        s.a = a
        b = s.say('On beginner and intermediate boards the two are close. On expert, the network trails by 2.9 points.')
        s.b = b
        s.say('Among published learned players we found, the next best reports 21.5% on expert. Test setups differ '
              'slightly.')
        s.say('Nobody programmed the deductions. The network learned them from examples.')

    def draw(s, im, t):
        lv = [('Beginner', '9 × 9, 10 mines', 89.9, 91.5), ('Intermediate', '16 × 16, 40 mines', 76.8, 76.3),
              ('Expert', '30 × 16, 99 mines', 31.5, 34.4)]
        text(im, (60, 112), 'Games won', 28, color=MUTED)
        for i, (n, sub, h, c) in enumerate(lv):
            y = 185 + i * 205
            text(im, (60, y + 6), n, 42, 'demi')
            text(im, (60, y + 64), sub, 27, color=MUTED)
            rows = [('Our network', h, BLUE), ('Classical solver', c, GRAY)]
            bars(im, 330, y, rows, 11.2, (t - .4 - i * .5) / .8, 52, 14, 290)
        def f(q):
            bars(q, 330, 185 + 2 * 205 + 132, [('Best other learned', 21.5, '#c9ced6')], 11.2, (t - s.b) / .8, 52, 14, 290)
        faded(im, ease((t - s.b) / .3), f)


@functools.lru_cache(None)
def layouts():
    p = os.path.join(ROOT, '4_generalization_branch/results/08_generalization_v1/test/configs.jsonl')
    with open(p) as f:
        cfg = [json.loads(l) for l in f]
    return [(cfg[i], n) for i, n in ((294, 'Blob'), (115, 'Ellipse'), (614, 'Cross'), (644, 'Ring'), (208, 'Carved'))]


class Lessons(Scene):
    title = 'What we learned'

    def build(s):
        s.a = s.say('First: practice has to be varied. We tested on 24,000 games with new layouts, most of them oddly shaped.')
        s.a2 = s.say('More training on rectangles left it at 10.8%. Training on varied boards raised that to 17.4%.')
        s.b = s.say('Second: how you guess matters. We gave the guesses to an exact solver and changed only how it chose.')
        s.b2 = s.say('Always taking the lowest risk won 35.9% of 16,000 games. Planning to survive two clicks won 40.0%.')
        s.say('Third: the fast and slow split was not the secret. Trained equally long, simpler networks that also loop '
              'did as well.')
        s.say('Looping over the board did help. The best looping networks beat a similar-sized one that reads it only once.')

    def draw(s, im, t):
        if t < s.a2:
            text(im, (60, 130), '1.  Varied practice transfers', 50, 'bold')
            for i, (b, n) in enumerate(layouts()):
                k = 9
                cx = 250 + i * 355
                x0, y0 = cx - b['width'] * k / 2, 375 - b['height'] * k / 2
                d = ImageDraw.Draw(im)
                for q in b['mask']:
                    x, y = x0 + q % b['width'] * k, y0 + q // b['width'] * k
                    d.rectangle((x, y, x + k - 2, y + k - 2), fill=rgb(ORANGE if n == 'Carved' else BLUE))
                text(im, (cx, 545), n, 28, 'demi', anchor='mm')
            def f(q):
                bars(q, 60, 650, [('Extra training: rectangles', 10.8, GRAY), ('Extra training: varied', 17.4, BLUE)], 46,
                     (t - s.a) / .8)
            faded(im, ease((t - s.a) / .3), f)
        elif t < s.b2:
            text(im, (60, 130), '2.  A good guess looks one step ahead', 50, 'bold')
            para(im, (60, 230), 'Both players below know the exact odds. They play the same 16,000 expert boards and differ '
                 'only in which risk they take.', 36, 1500, color=MUTED)
            def f(q):
                bars(q, 60, 430, [('Lowest risk now', 35.9, GRAY), ('Survive two clicks', 40.0, BLUE)], 28, (t - s.b) / .8,
                     80, 34)
                text(q, (490, 680), '+4.1 points, or 662 more games won', 38, 'demi', GREEN)
            faded(im, ease((t - s.b) / .3), f)
        else:
            text(im, (60, 130), '3.  Looping helps. Hierarchy, not clearly.', 50, 'bold')
            text(im, (60, 215), 'Expert games won after six hours of training from scratch', 34, color=MUTED)
            bars(im, 60, 300, [('One block, looped', 27.4, BLUE), ('TRM: one module, looped', 27.4, BLUE),
                               ('HRM, full gradient', 27.1, BLUE), ('HRM, standard', 22.2, BLUE),
                               ('No loop, similar size', 21.2, GRAY)], 38, (t - s.b2) / .8, 72, 28, 470)
            text(im, (60, 838), 'The player in this video comes from a separate, longer training run (31.5%).', 28, color=MUTED)


class End(Scene):
    def build(s):
        s.G = games('30x16x99_s1')[4]
        s.say('Every game you saw is a real recording of the trained network. Thanks for watching.', 7.)

    def draw(s, im, t):
        board(im, s.G, s.G['moves'][-1], 960, 217, 31, opened=1., end=1.)
        text(im, (80, 250), 'It learned to read', 72, 'bold')
        text(im, (80, 338), 'the clues. Some', 72, 'bold')
        text(im, (80, 426), 'games still need luck.', 72, 'bold')
        text(im, (80, 580), 'Code and report', 28, color=MUTED)
        text(im, (80, 618), 'github.com/ashersamuel8/', 34, 'demi', BLUE)
        text(im, (80, 662), 'cs530-minesweeper-hrm', 34, 'demi', BLUE)
        text(im, (80, 760), 'Han Wang, Nikolaus Salvatore, Sachan Patel, Sam Kappala', 28, 'demi')


SCENES = [Title, Rules, Beginner, Inside, Expert, Loss, Many, Results, Lessons, End]


# ---------------------------------------------------------------------------------------------- sound and rendering
def tone(freqs, dur, decay, vol, sr=48000):
    t = np.arange(int(dur * sr)) / sr
    return vol * sum(np.sin(2 * math.pi * f * t) for f in freqs) / len(freqs) * np.exp(-t / decay) * np.minimum(1, t / .004)


def soundtrack(scenes, path, sr=48000):
    fx = {'tick': tone([660, 1320], .12, .025, .16), 'ask': tone([392, 494], .7, .2, .12), 'soft': tone([150], .25, .06, .16),
          'thud': tone([82, 110], .9, .22, .55)}
    chime = np.zeros(int(1.6 * sr))
    for i, f in enumerate((523.25, 659.25, 783.99)):
        n = tone([f, 2 * f], 1.2, .35, .14)
        chime[int(i * .11 * sr):][:len(n)] += n
    fx['win'] = chime
    out, t0 = np.zeros(int((sum(s.dur for s in scenes) + 3) * sr)), 0.
    for s in scenes:
        q = .35 if isinstance(s, Many) else 1.
        for t, k in s.sounds:
            i = int((t0 + t) * sr)
            out[i:i + len(fx[k])] += q * fx[k]
        t0 += round(s.dur * FPS) / FPS
    out = np.tanh(out[:int(t0 * sr)])
    with wave.open(path, 'wb') as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(sr)
        w.writeframes((out * 32000).astype('<i2').tobytes())


def render(job):
    i, a, b, path = job                                       # frames a..b-1 of scene i
    s = SCENES[i]()
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r',
                          str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '17', '-threads', '1',
                          '-pix_fmt', 'yuv420p', path], stdin=subprocess.PIPE)
    for f in range(a, b):
        p.stdin.write(s.frame(f / FPS).tobytes())
    p.stdin.close()
    if p.wait():
        raise RuntimeError(f'ffmpeg failed on {path}')
    return path


def still(job):
    i, j, path = job
    s = SCENES[i]()
    a, b, _ = s.caps[j]
    s.frame(a + .75 * (b - a)).save(path)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stills')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    scenes = [S() for S in SCENES]
    print('  '.join(f'{type(s).__name__} {s.dur:.1f}' for s in scenes), f'| total {sum(s.dur for s in scenes):.0f} s')
    for s in scenes:
        for t0, t1, words in s.caps:
            if t1 - t0 < len(words) / 18:
                print(f'short caption ({t1 - t0:.1f} s): {words}')
    with mp.Pool(a.workers) as pool, tempfile.TemporaryDirectory() as tmp:
        if a.stills:
            os.makedirs(a.stills, exist_ok=True)
            pool.map(still, [(i, j, os.path.join(a.stills, f'{i}{type(s).__name__}_{j}.png'))
                             for i, s in enumerate(scenes) for j in range(len(s.caps))], 1)
        else:
            jobs = []
            for i, s in enumerate(scenes):
                n = round(s.dur * FPS)
                for f in range(0, n, 150):
                    jobs.append((i, f, min(n, f + 150), os.path.join(tmp, f'{i:02d}_{f:05d}.mp4')))
            parts = pool.map(render, jobs, 1)
            with open(os.path.join(tmp, 'list.txt'), 'w') as f:
                f.writelines(f"file '{p}'\n" for p in parts)
            soundtrack(scenes, os.path.join(tmp, 'a.wav'))
            out = os.path.join(HERE, 'minesweeper_agent.mp4')
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', os.path.join(tmp, 'list.txt'),
                            '-i', os.path.join(tmp, 'a.wav'), '-c:v', 'copy', '-c:a', 'aac', '-b:a', '160k', '-movflags',
                            '+faststart', '-shortest', out], check=True)
            print('wrote', out)
