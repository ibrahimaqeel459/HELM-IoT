"""Figure 1, drawn for print.

The coordinate system is INCHES: the axes span the figure and the limits equal
the figure size, so one data unit is one inch however the canvas is resized at
the end. That keeps every measured text width valid through the layout.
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
FILL_EDGE, FILL_BOX = '#f5f7f9', '#ffffff'

plt.rcParams.update({'font.family': SERIF, 'font.size': 8.4, 'text.color': INK,
                     'savefig.dpi': 600, 'figure.dpi': 200})

W0, H0 = 12.0, 8.0                      # roomy provisional canvas, in inches
fig = plt.figure(figsize=(W0, H0))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W0)
ax.set_ylim(0, H0)
ax.axis('off')
R = fig.canvas.get_renderer()

TS, LS = 9.2, 8.2                       # title and line point sizes
PAD_X, PAD_Y, LEAD = 0.13, 0.10, 0.158  # inches
EPAD, TOP_BAND = 0.17, 0.27
MIN_GAP, VGAP, MARGIN = 0.52, 0.72, 0.06


def tw(s, size, weight='normal', style='normal'):
    t = ax.text(0, 0, s, fontsize=size, fontweight=weight, fontstyle=style,
                fontfamily=SERIF)
    bb = t.get_window_extent(renderer=R).transformed(ax.transData.inverted())
    t.remove()
    return bb.width


class Box:
    def __init__(self, title, lines=(), sub=None, foot=None):
        self.title, self.lines, self.sub, self.foot = title, list(lines), sub, foot
        w = tw(title, TS, 'bold')
        if sub:
            w = max(w, tw(sub, LS - 0.4, style='italic'))
        for ln in self.lines:
            w = max(w, tw(ln, LS))
        if foot:
            w = max(w, tw(foot, LS - 0.4))
        self.w = w + 2 * PAD_X
        n = 1 + len(self.lines) + (1 if sub else 0) + (1 if foot else 0)
        self.h = 2 * PAD_Y + LEAD * n + (0.05 if foot else 0)

    def place(self, cx, cy):
        self.cx, self.cy = cx, cy
        self.x0, self.y0 = cx - self.w / 2, cy - self.h / 2
        self.x1, self.y1 = self.x0 + self.w, self.y0 + self.h
        return self

    def shift(self, dx, dy):
        return self.place(self.cx + dx, self.cy + dy)

    def draw(self):
        ax.add_patch(Rectangle((self.x0, self.y0), self.w, self.h,
                               facecolor=FILL_BOX, edgecolor=RULE,
                               linewidth=0.9, zorder=3))
        y = self.y1 - PAD_Y - LEAD * 0.55
        ax.text(self.cx, y, self.title, ha='center', va='center', fontsize=TS,
                fontweight='bold', zorder=4)
        y -= LEAD
        if self.sub:
            ax.text(self.cx, y, self.sub, ha='center', va='center',
                    fontsize=LS - 0.4, fontstyle='italic', color=MUTE, zorder=4)
            y -= LEAD
        for ln in self.lines:
            ax.text(self.x0 + PAD_X, y, ln, ha='left', va='center',
                    fontsize=LS, zorder=4)
            y -= LEAD
        if self.foot:
            ax.plot([self.x0 + PAD_X, self.x1 - PAD_X], [y + LEAD * 0.58] * 2,
                    color='#d8d8d8', lw=0.7, zorder=4)
            ax.text(self.cx, y - 0.01, self.foot, ha='center', va='center',
                    fontsize=LS - 0.4, color=MUTE, zorder=4)


def arrow(p, q, color=ACCENT, dashed=False):
    ax.add_patch(FancyArrowPatch(
        p, q, arrowstyle='-|>', mutation_scale=8, linewidth=1.0, color=color,
        linestyle=(0, (3.6, 2.4)) if dashed else '-', zorder=5,
        shrinkA=0, shrinkB=0))


def lab(x, y, s, color=ACCENT, ha='center', va='bottom', size=7.5,
        style='normal'):
    ax.text(x, y, s, ha=ha, va=va, fontsize=size, color=color, zorder=6,
            fontstyle=style)


# ------------------------------------------------------------------- content
home = Box('Home', ['depth sensor, 25 joints', '64-frame windows',
                    'no video leaves the home'])
cheap = Box('Cheap path', ['temporal CNN', 'random forest',
                           'RBF support vector machine'],
            sub='always executed',
            foot='0.30 ms neural · 1.16 ms end-to-end')
ctrl = Box('Runtime controller (CARO)',
           ['energy gate:  e < ε₁ → cheap path only',
            'escalation:  low confidence → full ensemble'])
full = Box('Full ensemble', ['+ LSTM', '+ multi-stream ST-GCN',
                             '+ Level-2 fusion head'],
           sub='executed on escalation',
           foot='3.88 ms neural · 4.74 ms end-to-end')
tier = Box('Analytics tier', ['assessment outcomes only',
                              'longitudinal progression', 'clinician review'],
           sub='off the runtime path')

L_IN, L_MID, L_OUT = 'skeletal\nwindow', 'prediction,\nconfidence', 'assessment'
ELAB = 'residual energy  e(t)'


def gap_for(label):
    return max(MIN_GAP, max(tw(p, 7.5) for p in label.split('\n')) + 0.22)


# ------------------------------------------------------------------- layout
ytop = 0.0
cheap.place(MARGIN + EPAD + cheap.w / 2, ytop)
ctrl.place(cheap.x1 + gap_for(L_MID) + ctrl.w / 2, ytop)
full.place(ctrl.cx, ytop - ctrl.h / 2 - VGAP - full.h / 2)
tier.place(ctrl.x1 + EPAD + gap_for(L_OUT) + tier.w / 2, ytop)

ex0, ex1 = cheap.x0 - EPAD, ctrl.x1 + EPAD
ey1 = ytop + max(cheap.h, ctrl.h) / 2 + EPAD + TOP_BAND
elab_y = cheap.y0 - 0.34
ey0 = min(full.y0, elab_y - 0.14) - EPAD
home.place(cheap.cx, ey1 + 0.52 + home.h / 2)

BOXES = (home, cheap, ctrl, full, tier)

dy = MARGIN - ey0
for b in BOXES:
    b.shift(0, dy)
ey0, ey1, ytop, elab_y = ey0 + dy, ey1 + dy, ytop + dy, elab_y + dy

Wu = max(tier.x1, home.x1) + MARGIN
Hu = max(home.y1, ey1) + MARGIN
fig.set_size_inches(Wu, Hu)
ax.set_xlim(0, Wu)
ax.set_ylim(0, Hu)

# ------------------------------------------------------------------ drawing
ax.add_patch(Rectangle((ex0, ey0), ex1 - ex0, ey1 - ey0, facecolor=FILL_EDGE,
                       edgecolor='#9aa5ad', linewidth=0.8,
                       linestyle=(0, (4, 2.6)), zorder=1))
lab((ex0 + ex1) / 2, ey1 - TOP_BAND / 2, 'Edge device — battery powered',
    color='#55606a', va='center', size=8.4, style='italic')

for b in BOXES:
    b.draw()

arrow((home.cx, home.y0), (cheap.cx, cheap.y1))
lab(home.cx + 0.07, (home.y0 + ey1) / 2, L_IN.replace('\n', ' '),
    ha='left', va='center')

for a, bx, text in ((cheap.x1, ctrl.x0, L_MID), (ctrl.x1, tier.x0, L_OUT)):
    arrow((a, ytop), (bx, ytop))
    lab((a + bx) / 2, ytop + 0.055, text)

xd, xu = ctrl.cx - 0.55, ctrl.cx + 0.55
arrow((xd, ctrl.y0), (xd, full.y1), color=WARM, dashed=True)
lab(xd - 0.05, (ctrl.y0 + full.y1) / 2, 'escalate', color=WARM, ha='right',
    va='center')
arrow((xu, full.y1), (xu, ctrl.y0))
lab(xu + 0.05, (ctrl.y0 + full.y1) / 2, 'logits', ha='left', va='center')

lab(cheap.cx, elab_y, ELAB, color=WARM, va='center')
arrow((cheap.cx + tw(ELAB, 7.5) / 2 + 0.10, elab_y),
      (ctrl.x0 + 0.22, ctrl.y0 - 0.02), color=WARM, dashed=True)

fig.savefig('out/figs/fig1_overview.png', bbox_inches='tight',
            pad_inches=0.05, facecolor='white')
print(f'wrote fig1_overview.png  ({Wu:.2f} x {Hu:.2f} in)')
