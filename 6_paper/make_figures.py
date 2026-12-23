"""Draws the paper's figures into figures/. Run from anywhere: python3 make_figures.py (needs numpy and matplotlib).

With the argument "short", draws them into figures/short/ in the palette of final_report.tex instead."""
import csv, json, os, sys
import matplotlib
import numpy as np
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.patheffects import withStroke

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, 'figures')
INK, MUTED, GRID = '#191919', '#666666', '#e3e3e3'
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
OUTCOMES = ((BLUE, 'white'), (ORANGE, INK), (AQUA, INK))         # won, lost on a guess, lost on a trusted cell: fill, label
CURVES = {'hrm_medium': '#00a087', 'hrm_large': '#9b1b5a'}
CURVE_FONT = {'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'STIXGeneral'],
              'axes.edgecolor': 'black', 'axes.linewidth': .7, 'axes.labelcolor': 'black',
              'xtick.color': 'black', 'ytick.color': 'black', 'text.color': 'black'}
GRAY = '#7d7d7d'                                                # classical solvers and other non-HRM references
RISK = LinearSegmentedColormap.from_list('risk', ['#cce3fd', '#6aabf1', '#257de0', '#0e3d7e'])
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                     'font.size': 8, 'pdf.fonttype': 42, 'text.color': INK, 'axes.labelcolor': MUTED,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.edgecolor': '#bbbbbb', 'axes.linewidth': .6})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches='tight', pad_inches=.03)
    plt.close(fig)


def example_game():
    g = json.load(open(os.path.join(HERE, 'figures', 'example_game.json')))
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 3.0), layout='constrained')
    for ax, key, title in zip(axes, ('deduction', 'guess'), ('(a) Safe move: 14 cells at once', '(b) Forced guess')):
        m = g[key]
        for r in range(16):
            for c in range(16):
                rev, p = m['revealed'][r][c], m['risk'][r][c]
                ax.add_patch(Rectangle((c, r), 1, 1, fc='white' if rev else RISK(p), ec='#d5d5d5', lw=.4))
                if rev and g['counts'][r][c]:
                    ax.text(c + .5, r + .54, g['counts'][r][c], ha='center', va='center', fontsize=6.5, color=INK)
        for r in range(16):
            for c in range(16):
                if m['click'][r][c]:
                    ax.add_patch(Rectangle((c + .08, r + .08), .84, .84, fill=False, ec=ORANGE, lw=1.6, zorder=3))
        ax.set(xlim=(-.05, 16.05), ylim=(16.05, -.05), aspect='equal')
        ax.axis('off')
        ax.set_title(title, fontsize=8.5, loc='left', color=INK)
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=RISK), ax=axes, location='bottom', shrink=.5, aspect=30, pad=.03)
    cb.set_ticks([0, .25, .5, .75, 1], labels=['0%', '25%', '50%', '75%', '100%'])
    cb.set_label('Predicted chance that a covered cell is a mine')
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0)
    save(fig, 'example_game.pdf')


def board_shapes():
    path = os.path.join(ROOT, '4_generalization_branch/results/08_generalization_v1/test/configs.jsonl')
    cfg = [json.loads(l) for l in open(path)]
    show = [(466, 'Rectangle'), (294, 'Blob'), (115, 'Ellipse'), (614, 'Cross'), (742, 'L-shape'), (644, 'Ring'),
            (208, 'Carved')]
    fig, axes = plt.subplots(1, 7, figsize=(5.5, 1.02))
    fig.subplots_adjust(0, 0, 1, .74, wspace=.12)
    for ax, (i, name) in zip(axes, show):
        b, col = cfg[i], ORANGE if name == 'Carved' else BLUE
        for k in b['mask']:
            ax.add_patch(Rectangle((k % b['width'], k // b['width']), 1, 1, fc=col, ec=col, lw=.2))
        ax.set(xlim=(b['width'] / 2 - 15, b['width'] / 2 + 15), ylim=(30, 0), aspect='equal')
        ax.axis('off')
        ax.set_title(name, fontsize=7.5, color=INK, pad=2)
    def head(a, b, text):
        x0, x1 = axes[a].get_position().x0, axes[b].get_position().x1
        fig.add_artist(plt.Line2D([x0, x1], [.95, .95], color='#999999', lw=.6))
        fig.text((x0 + x1) / 2, .98, text, ha='center', va='bottom', fontsize=7.5, color=MUTED)
    head(0, 0, 'Training')
    head(1, 5, 'Familiar to the benchmark, new to HRM-Medium')
    head(6, 6, 'New shape')
    save(fig, 'board_shapes.pdf')


def expert_outcomes():
    d = json.load(open(os.path.join(HERE, 'architecture_results.json')))
    names = [('hrm', 'HRM'), ('hrm_fullgrad', 'HRM, full gradient'), ('hrm_ms2', 'HRM, multi-scale'),
             ('hrm_ms_ctl', 'HRM, multi-scale control'), ('trm', 'TRM'), ('trm_ms2', 'TRM, multi-scale'),
             ('trm_ms_ctl', 'TRM, multi-scale control'), ('prop', 'Propagation network'),
             ('ff', 'Feed-forward, 8 blocks'), ('ff_deep', 'Feed-forward, 48 blocks')]
    names = [n for n in names if n[0] in d]                    # TRM appears once its results are added to the file
    fig, ax = plt.subplots(figsize=(5.5, .22 * len(names) + .5))
    for y, (k, _) in enumerate(names):
        f = d[k]['final']['Expert 30x16/99']
        won, guess = 100 * f['wins'] / f['games'], 100 * f['guess_deaths'] / f['games']
        x = 0
        for v, (col, label) in zip((won, guess, 100 - won - guess), OUTCOMES):
            ax.barh(y, v, left=x, height=.74, color=col, ec='white', lw=1.2)
            ax.text(x + v / 2, y + .03, f'{v:.1f}', ha='center', va='center', fontsize=7,
                    color=label)
            x += v
    ax.set_yticks(range(len(names)), [n for _, n in names], color=INK)
    ax.set(xlim=(0, 100), ylim=(len(names) - .5, -.5), xlabel='Share of expert games (%)')
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    h = [Rectangle((0, 0), 1, 1, fc=c) for c, _ in OUTCOMES]
    ax.legend(h, ['Won', 'Lost on a guess', 'Lost on a cell judged safe'], ncol=3, frameon=False,
              loc='lower center', bbox_to_anchor=(.4, 1), fontsize=7.5, handlelength=1, handleheight=1)
    save(fig, 'expert_outcomes.pdf')


def training_curves(panels=(0, 1), out='training_curves.pdf'):
    # panels: 0 = by training time, 1 = by updates. The main text uses the time row alone.
    res = os.path.join(ROOT, '3_code_and_results/results')
    rows = list(csv.DictReader(open(os.path.join(res, '08_4090_continue_19h/curve.csv'))))
    B = ['9x9/10', '16x16/40', '30x16/99']
    # Full evaluations at the end of each stage: (hours, thousand updates, win rates). The 7.3 h ones are in
    # results/07_4090_continue/README.md, the last ones in results/08_4090_continue_19h/README.md.
    ends = {'hrm_medium': [(7.35, 776.004, [90.4, 77.0, 33.7]), (19.5, 3792.742, [89.9, 76.8, 31.5])],
            'hrm_large': [(7.27, 273.582, [90.9, 72.5, 29.3]), (19.2, 1327.898, [89.2, 75.0, 30.1])]}
    pts = {}
    for run in ends:
        f = json.load(open(os.path.join(res, f'03_kaggle_5h_hrm_large_vs_medium/results_{run}.json')))
        five = [100 * next(v['win_rate'] for k, v in f['final'].items() if k.endswith(b)) for b in B]
        for j, b in enumerate(B):
            p = [(h, u, w[j]) for h, u, w in ends[run] + [(5.0, f['meta']['updates'] / 1000, five)]]
            for r in rows:
                v = r['live ' + b] if r['stage'] == 'T4 5h' else r['ema ' + b]
                if r['run'] == run and v:
                    p.append((float(r['train_hours']), int(r['updates']) / 1000, 100 * float(v)))
            pts[run, b] = sorted(p)
    style = {'hrm_medium': ('HRM-Medium', CURVES['hrm_medium'], '^', 3.4), 'hrm_large': ('HRM-Large', CURVES['hrm_large'], 'D', 2.7)}
    lim = {'9x9/10': (70, 95), '16x16/40': (0, 90), '30x16/99': (0, 60)}
    with plt.rc_context(CURVE_FONT):
        fig, axes = plt.subplots(len(panels), 3, figsize=(5.5, 1.75 * len(panels) - .1), constrained_layout=True, squeeze=False)
        for j, (b, name, csp) in enumerate(zip(B, ('Beginner 9×9', 'Intermediate 16×16', 'Expert 30×16'), (91.5, 76.3, 34.4))):
            for row, i in enumerate(panels):
                ax = axes[row, j]
                for run in sorted(style, key=lambda r: -pts[r, b][-1][2]):      # legend: better final result first
                    label, col, mark, size = style[run]
                    x, y = [p[i] for p in pts[run, b]], [p[2] for p in pts[run, b]]
                    ax.plot(x, y, color=col, lw=1, marker=mark, ms=size, mec='white', mew=.3,
                            label=f'{label} {y[-1]:.1f}%')
                ax.axhline(csp, color='#555555', lw=.8, ls=(0, (4, 2)), zorder=1)
                ax.text(.03, csp + .012 * (lim[b][1] - lim[b][0]), f'CSP {csp}%', color='#555555', fontsize=7.5,
                        va='bottom', transform=ax.get_yaxis_transform(), zorder=5,
                        path_effects=[withStroke(linewidth=2, foreground='white')])
                ax.set_ylim(*lim[b])
                ax.set_xlim(0, 20.5 if i == 0 else 4000)
                ax.set_xticks([0, 5, 10, 15, 20] if i == 0 else [0, 1000, 2000, 3000, 4000])
                ax.grid(axis='y', color=GRID, lw=.5)
                ax.set_axisbelow(True)
                ax.tick_params(length=2.5, width=.7, labelsize=7.5)
                for s in ('top', 'right'):
                    ax.spines[s].set_visible(False)
                ax.legend(frameon=False, fontsize=7.5, loc='upper right' if j == 2 else 'lower right', handlelength=1.8,
                          labelspacing=.25, borderaxespad=.1, handletextpad=.5)
                if i == 0:
                    ax.set_title(name, fontsize=9.5)
                if j == 0:
                    ax.set_ylabel('Win rate (%)', fontsize=9)
                ax.set_xlabel('Training time (h)' if i == 0 else 'Updates (thousands)', fontsize=9)
        save(fig, out)


def bare(ax, keep=()):
    for s, sp in ax.spines.items():
        sp.set_visible(s in keep)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)


def standalone_results():
    # Published win rates, our rerun of the solver, and our final evaluation (results/08_4090_continue_19h/summary.csv)
    groups = [('Classical solvers', GRAY, [('PSEQ-D256', 81.8, 78.2, 40.1), ('PAFR', 87.9, 78.2, 39.7),
                                           ('CSP, published', 91.3, 75.9, 32.9), ('CSP, our rerun', 91.5, 76.3, 34.4)]),
              ('Earlier learning-based', ORANGE, [('Multi-armed bandit', 77.0, 57.9, 4.1), ('CNN', 88.4, 68.8, 21.5)]),
              ('Ours', BLUE, [('HRM-Medium (5.7M)', 89.9, 76.8, 31.5), ('HRM-Large (22.6M)', 89.2, 75.0, 30.1)])]
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.0), sharey=True)
    fig.subplots_adjust(0, 0, 1, 1, wspace=.1)
    ys, names, y = [], [], 0
    for _, col, rows in groups:
        for name, *v in rows:
            for ax, x in zip(axes, v):
                ax.barh(y, x, height=.7, color=col)
                ax.text(x + 2, y + .03, f'{x:.1f}', va='center', fontsize=7.5, color=INK)
            ys.append(y); names.append(name); y += 1
        y += .45
    for ax, t in zip(axes, ('Beginner', 'Intermediate', 'Expert')):
        bare(ax, ('left',))
        ax.set(xlim=(0, 112), ylim=(y - .9, -.55), xticks=[])
        ax.set_title(t, fontsize=8.5, color=INK, loc='left')
    axes[0].set_yticks(ys, names, color=INK)
    fig.legend([Rectangle((0, 0), 1, 1, fc=c) for _, c, _ in groups], [g for g, _, _ in groups], ncol=3, frameon=False,
               loc='lower center', bbox_to_anchor=(.4, 1.09), fontsize=7.5, handlelength=1, handleheight=1)
    save(fig, 'standalone_results.pdf')


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    m, h = (p + z * z / (2 * n)) / d, z * (p * (1 - p) / n + z * z / (4 * n * n)) ** .5 / d
    return 100 * (m - h), 100 * (m + h)


def mcts_results():
    # Wins from 4_generalization_branch/results/13_hrm_mcts_pilot
    sets = [(96, [('HRM', 26, BLUE), ('HRM + MCTS, 12 simulations', 28, ORANGE), ('HRM + MCTS, 40 simulations', 27, ORANGE),
                  ('HRM + clue deduction', 29, BLUE), ('CSP solver', 34, GRAY)]),
            (240, [('HRM', 70, BLUE), ('HRM + clue deduction', 72, BLUE), ('HRM + clue deduction + MCTS', 70, ORANGE),
                   ('CSP solver', 97, GRAY)])]
    fig, axes = plt.subplots(2, 1, figsize=(3.7, 2.4), sharex=True, gridspec_kw=dict(height_ratios=[5, 4], hspace=.4))
    for ax, (n, rows) in zip(axes, sets):
        for y, (name, k, col) in enumerate(rows):
            ax.barh(y, 100 * k / n, height=.62, color=col)
            ax.text(100 * k / n + .8, y, f'{100 * k / n:.1f}%', va='center', fontsize=7.5, color=INK)
        bare(ax)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows], color=INK)
        ax.set(xlim=(0, 50), ylim=(len(rows) - .5, -.5), xticks=[])
        ax.set_title(f'{n} boards', fontsize=8.5, color=INK, loc='left', pad=5)
    axes[0].legend([Rectangle((0, 0), 1, 1, fc=c) for c in (BLUE, ORANGE, GRAY)], ['No search', 'With search', 'Solver'],
                   ncol=3, frameon=False, fontsize=7.5, loc='lower center', bbox_to_anchor=(.3, 1.14), handlelength=1, handleheight=1)
    save(fig, 'mcts_results.pdf')


def guessing_results():
    won = json.load(open(os.path.join(ROOT, '3_code_and_results/learned_guessing/results/results.json')))['per_board']
    won = {k: np.array([int(c) for c in v['won'][:4000]]) for k, v in won.items()}
    rows = [('greedy', 'Exact inference, lowest-risk guess'), ('outcome', 'Outcome network'),
            ('value', 'Value network, one-step lookahead'), ('scalar_value', 'Same lookahead without the HRM'),
            ('two_step', 'Two-click survival rule, no learning')]
    fig, ax = plt.subplots(figsize=(3.3, 1.6))
    base = won['hrm_alone']
    for y, (k, _) in enumerate(rows):
        # Paired 95% interval only decides the colour: blue when it excludes zero, gray when within noise
        d = 100. * (won[k] - base)
        m, h = d.mean(), 1.96 * d.std(ddof=1) / len(d) ** .5
        col = BLUE if abs(m) > h else GRAY
        print(f'{k:13s} {won[k].sum()} wins {100 * won[k].mean():.1f}% {m:+.1f} ({m - h:+.1f} to {m + h:+.1f})')
        ax.barh(y, m, height=.62, color=col)
        ax.text(max(m, 0) + .12, y, f'{m:+.1f}'.replace('-', '−'), va='center', fontsize=7.5, color=INK)
    ax.axvline(0, color=MUTED, lw=.8)
    bare(ax)
    ax.grid(axis='x', color=GRID, lw=.5)
    ax.set_yticks(range(len(rows)), [r[1] for r in rows], color=INK)
    ax.set(xlim=(0, 7), ylim=(len(rows) - .5, -.5), xticks=[0, 2, 4, 6])
    ax.set_xlabel(f'Gain over HRM alone ({100 * base.mean():.1f}%), percentage points')
    save(fig, 'guessing_results.pdf')


def generalization_results():
    hrm = json.load(open(os.path.join(HERE, 'generalization_test_hrm.json')))
    csp = json.load(open(os.path.join(ROOT, '4_generalization_branch/results/08_generalization_v1/csp_test_full/summary.json')))
    fam = dict(size='familiar', density='familiar', shape='familiar')
    rows = [('Familiar size, density, and shape', {}), ('Sizes between familiar ones', dict(size='interior')),
            ('Larger sizes (a side of 41–50 cells)', dict(size='extrapolation')), ('Mine density of 19–21%', dict(density='interior')),
            ('Mine density of 27–30%', dict(density='extrapolation')), ('New shapes (randomly carved boards)', dict(shape='carving')),
            ('All 18 test groups', None)]
    fig, ax = plt.subplots(figsize=(3.6, 2.9))
    ys = [0, 1.35, 2.35, 3.35, 4.35, 5.35, 6.7]
    for y, (name, change) in zip(ys, rows):
        key = change if change is None else '__'.join(f'{a}-{b}' for a, b in {**fam, **change}.items())
        for suites, overall, col, dy in ((csp['groups']['suite'], csp['overall'], GRAY, -.19), (hrm['suites'], hrm['overall'], BLUE, .19)):
            rate = 100 * (suites[key] if key else overall)['win_rate']
            ax.barh(y + dy, rate, height=.36, color=col)
            ax.text(rate + 1, y + dy, f'{rate:.1f}', va='center', fontsize=7, color=INK)
    for y in (.68, 6.02):
        ax.axhline(y, color='#bbbbbb', lw=.6)
    bare(ax)
    ax.set_yticks(ys, [r[0] for r in rows], color=INK)
    ax.set(xlim=(0, 62), ylim=(7.2, -.5), xticks=[], xlabel='Win rate (%)')
    ax.legend([Rectangle((0, 0), 1, 1, fc=c) for c in (GRAY, BLUE)], ['CSP solver', 'HRM-Medium'],
              ncol=2, frameon=False, fontsize=7.5, loc='lower center', bbox_to_anchor=(.3, 1), handlelength=1, handleheight=1)
    save(fig, 'generalization_results.pdf')


if __name__ == '__main__':
    if sys.argv[1:] == ['short']:                              # same data, colors of make_short_figures.py
        OUT = os.path.join(OUT, 'short')
        INK, MUTED, GRID, GRAY = '#172d46', '#49617a', '#d5e0ea', '#8093a6'
        BLUE, ORANGE, AQUA = '#226dcc', '#b34b1a', '#007b69'
        OUTCOMES = ((BLUE, 'white'), ('#d5e0ea', INK), (ORANGE, 'white'))
        CURVES, CURVE_FONT = {'hrm_medium': BLUE, 'hrm_large': AQUA}, {}
        plt.rcParams.update({'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'], 'text.color': INK,
                             'axes.labelcolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED})
    example_game(); board_shapes(); expert_outcomes(); training_curves(); training_curves((0,), 'training_curves_time.pdf')
    standalone_results(); mcts_results(); guessing_results(); generalization_results()
