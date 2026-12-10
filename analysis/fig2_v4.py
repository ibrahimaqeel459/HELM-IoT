"""Figure 2, redrawn for print, in the same system as Figure 1.

Coordinates are inches, so measured text widths stay valid while the canvas is
resized at the end. No title inside the image, one accent colour on a grey
ground, Liberation Serif throughout.
"""
import matplotlib
import os
os.makedirs('out/figs', exist_ok=True)   # all outputs go to ./out

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

SERIF = 'Liberation Serif'
INK, RULE, MUTE = '#1a1a1a', '#3f3f3f', '#6e6e6e'
ACCENT, WARM = '#1f5c8b', '#8c5115'

plt.rcParams.update({'font.family': SERIF, 'font.size': 8.4, 'text.color': INK,
                     'savefig.dpi': 600, 'figure.dpi': 200})

W0, H0 = 14.0, 10.0
fig = plt.figure(figsize=(W0, H0))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W0)
ax.set_ylim(0, H0)
ax.axis('off')
R = fig.canvas.get_renderer()

TS, LS = 9.4, 8.2
CELL_PX, CELL_PY = 0.15, 0.085      # padding inside a leaf box
BAND_PX, BAND_PY = 0.16, 0.12       # padding inside a layer band
CELL_GAP = 0.13
TITLE_H, LINE_H = 0.20, 0.155
BAND_GAP = 0.44                     # vertical room for the inter-layer arrows
MARGIN = 0.06


def tw(s, size, weight='normal', style='normal'):
    t = ax.text(0, 0, s, fontsize=size, fontweight=weight, fontstyle=style,
                fontfamily=SERIF)
    bb = t.get_window_extent(renderer=R).transformed(ax.transData.inverted())
    t.remove()
    return bb.width


class Cell:
    """A leaf box inside a layer band; its label may be one or two lines."""

    def __init__(self, lines):
        self.lines = lines if isinstance(lines, (list, tuple)) else [lines]
        self.w = max(tw(l, LS) for l in self.lines) + 2 * CELL_PX
        self.h = 2 * CELL_PY + LINE_H * len(self.lines)

    def draw(self, x0, y0, w, h):
        ax.add_patch(Rectangle((x0, y0), w, h, facecolor='white',
                               edgecolor=RULE, linewidth=0.85, zorder=4))
        y = y0 + h / 2 + LINE_H * (len(self.lines) - 1) / 2
        for ln in self.lines:
            ax.text(x0 + w / 2, y, ln, ha='center', va='center', fontsize=LS,
                    zorder=5)
            y -= LINE_H


class Band:
    def __init__(self, tag, title, cells, note=None, fill='#f5f7f9',
                 edge='#9aa5ad', title_colour=INK):
        self.tag, self.title, self.note = tag, title, note
        self.cells = [Cell(c) for c in cells]
        self.fill, self.edge, self.title_colour = fill, edge, title_colour
        self.ch = max(c.h for c in self.cells)
        self.inner_w = sum(c.w for c in self.cells) + CELL_GAP * (len(self.cells) - 1)
        need = tw(title, TS, 'bold') + (tw(note, LS - 0.4, style='italic') + 0.5
                                        if note else 0)
        self.w = max(self.inner_w, need) + 2 * BAND_PX
        self.h = 2 * BAND_PY + TITLE_H + 0.09 + self.ch

    def draw(self, x0, y0, w, tag_x):
        ax.add_patch(Rectangle((x0, y0), w, self.h, facecolor=self.fill,
                               edgecolor=self.edge, linewidth=0.9, zorder=2))
        ty = y0 + self.h - BAND_PY - TITLE_H / 2
        ax.text(x0 + w / 2, ty, self.title, ha='center', va='center',
                fontsize=TS, fontweight='bold', color=self.title_colour, zorder=5)
        if self.note:
            ax.text(x0 + w - BAND_PX, ty, self.note, ha='right', va='center',
                    fontsize=LS - 0.4, fontstyle='italic', color=MUTE, zorder=5)
        # leaf boxes, spread evenly across the band
        n = len(self.cells)
        tot = sum(c.w for c in self.cells)
        if n >= 3:
            gap = (w - 2 * BAND_PX - tot) / (n - 1)
            x = x0 + BAND_PX
        else:                                   # few cells read better grouped
            gap = CELL_GAP * 3
            x = x0 + (w - tot - gap * (n - 1)) / 2
        cy0 = y0 + BAND_PY
        for c in self.cells:
            c.draw(x, cy0, c.w, self.ch)
            x += c.w + gap
        # the layer tag, to the left of the band
        ax.text(tag_x, y0 + self.h / 2, self.tag, ha='left', va='center',
                fontsize=TS, fontweight='bold', color=MUTE, zorder=5)


def arrow(p, q, color=ACCENT, dashed=False):
    ax.add_patch(FancyArrowPatch(
        p, q, arrowstyle='-|>', mutation_scale=8, linewidth=1.0, color=color,
        linestyle=(0, (3.6, 2.4)) if dashed else '-', zorder=6,
        shrinkA=0, shrinkB=0))


# -------------------------------------------------------------------- bands
bands = [
    Band('L4', 'Cloud–fog integration layer',
         ['Longitudinal\nrecord', 'Progression\nanalytics', 'Off-line\nretraining',
          'Clinician\nview'],
         note='not evaluated here', fill='#f7f7f5'),
    Band('L3', 'Runtime optimisation layer — CARO',
         [['Energy gate', '(e vs ε₁)'],
          ['Per-sample escalation', '(no accuracy gain, §6.3)']],
         fill='#faf6f0', edge='#c2a07a'),
    Band('L2', 'Edge intelligence layer — HELM',
         ['Temporal\nCNN', 'LSTM', 'Multi-stream\nST-GCN', 'Random\nforest',
          'RBF\nSVM'],
         fill='#f2f6fa', edge='#9ab4cc'),
    Band('L1', 'Sensing layer',
         ['Skeletal\ncapture', '64-frame\nresampling', 'Joint\ninterpolation',
          'Spine\ncentring'],
         fill='#f2f6fa', edge='#9ab4cc'),
]
for b in bands:
    b.cells = [Cell(c.lines[0].split('\n')) if len(c.lines) == 1 and
               '\n' in c.lines[0] else c for c in b.cells]

BAND_W = max(b.w for b in bands)
SIDE_L = tw('cheap-path confidence', LS) + 0.30
SIDE_R = tw('residual energy  e(t)', LS) + 0.30
TAG_W = 0.42

TAG_X = MARGIN + 0.04
x0 = MARGIN + TAG_W + SIDE_L
y = MARGIN
ys = []
for b in reversed(bands):                     # bottom-up so L1 sits lowest
    ys.append(y)
    y += b.h + BAND_GAP
ys = list(reversed(ys))
top = ys[0] + bands[0].h

Wu = x0 + BAND_W + SIDE_R + MARGIN
Hu = top + MARGIN
fig.set_size_inches(Wu, Hu)
ax.set_xlim(0, Wu)
ax.set_ylim(0, Hu)

for b, by in zip(bands, ys):
    b.draw(x0, by, BAND_W, TAG_X)

# data flows up the left of centre, control flows down the right of centre
xd, xc = x0 + BAND_W * 0.38, x0 + BAND_W * 0.62
for upper, lower in zip(bands[:-1], bands[1:]):
    iu, il = bands.index(upper), bands.index(lower)
    ytop_l, ybot_u = ys[il] + lower.h, ys[iu]
    arrow((xd, ytop_l), (xd, ybot_u))
    ax.text(xd - 0.05, (ytop_l + ybot_u) / 2, 'data', ha='right', va='center',
            fontsize=7.5, color=ACCENT, zorder=7)
    arrow((xc, ybot_u), (xc, ytop_l), color='#8d8d8d', dashed=True)
    ax.text(xc + 0.05, (ytop_l + ybot_u) / 2, 'control', ha='left', va='center',
            fontsize=7.5, color='#7a7a7a', zorder=7)

# the two signals the controller reads
l3y = ys[1] + bands[1].h / 2
ax.text(x0 - 0.22, l3y, 'cheap-path confidence', ha='right', va='center',
        fontsize=LS, color=ACCENT, zorder=7)
arrow((x0 - 0.18, l3y), (x0, l3y))
ax.text(x0 + BAND_W + 0.22, l3y, 'residual energy  e(t)', ha='left',
        va='center', fontsize=LS, color=WARM, zorder=7)
arrow((x0 + BAND_W + 0.18, l3y), (x0 + BAND_W, l3y), color=WARM, dashed=True)

fig.savefig('out/figs/fig2_architecture.png', bbox_inches='tight',
            pad_inches=0.05, facecolor='white')
print(f'wrote fig2_architecture.png  ({Wu:.2f} x {Hu:.2f} in)')
