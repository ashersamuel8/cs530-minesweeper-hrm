"""Draws the paper's figures into figures/. Run from anywhere: python3 make_figures.py (needs numpy and matplotlib)."""
import csv, json, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, 'figures')
INK, MUTED, GRID = '#191919', '#666666', '#e3e3e3'
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
RISK = LinearSegmentedColormap.from_list('risk', ['#cce3fd', '#6aabf1', '#257de0', '#0e3d7e'])
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                     'font.size': 8, 'pdf.fonttype': 42, 'text.color': INK, 'axes.labelcolor': MUTED,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.edgecolor': '#bbbbbb', 'axes.linewidth': .6})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches='tight', pad_inches=.03)
    plt.close(fig)


def example_game():
    g = json.load(open(os.path.join(OUT, 'example_game.json')))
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
    fig, axes = plt.subplots(1, 7, figsize=(5.5, 1.25))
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
        for v, col in ((won, BLUE), (guess, ORANGE), (100 - won - guess, AQUA)):
            ax.barh(y, v, left=x, height=.74, color=col, ec='white', lw=1.2)
            ax.text(x + v / 2, y + .03, f'{v:.1f}', ha='center', va='center', fontsize=7,
                    color='white' if col == BLUE else INK)
            x += v
    ax.set_yticks(range(len(names)), [n for _, n in names], color=INK)
    ax.set(xlim=(0, 100), ylim=(len(names) - .5, -.5), xlabel='Share of expert games (%)')
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    h = [Rectangle((0, 0), 1, 1, fc=c) for c in (BLUE, ORANGE, AQUA)]
    ax.legend(h, ['Won', 'Lost on a forced guess', 'Lost on a cell judged safe'], ncols=3, frameon=False,
              loc='lower center', bbox_to_anchor=(.4, 1), fontsize=7.5, handlelength=1, handleheight=1)
    save(fig, 'expert_outcomes.pdf')


def training_curves():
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
    style = {'hrm_medium': ('HRM-Medium', '#00a087', '^', 3.4), 'hrm_large': ('HRM-Large', '#9b1b5a', 'D', 2.7)}
    lim = {'9x9/10': (70, 95), '16x16/40': (0, 90), '30x16/99': (0, 60)}
    with plt.rc_context({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'STIXGeneral'],
                         'axes.edgecolor': 'black', 'axes.linewidth': .7, 'axes.labelcolor': 'black',
                         'xtick.color': 'black', 'ytick.color': 'black', 'text.color': 'black'}):
        fig, axes = plt.subplots(2, 3, figsize=(5.5, 3.4), constrained_layout=True)
        for j, (b, name, csp) in enumerate(zip(B, ('Beginner 9×9', 'Intermediate 16×16', 'Expert 30×16'), (91.5, 76.3, 34.4))):
            for i in (0, 1):
                ax = axes[i, j]
                for run in sorted(style, key=lambda r: -pts[r, b][-1][2]):      # legend: better final result first
                    label, col, mark, size = style[run]
                    x, y = [p[i] for p in pts[run, b]], [p[2] for p in pts[run, b]]
                    ax.plot(x, y, color=col, lw=1, marker=mark, ms=size, mec='white', mew=.3,
                            label=f'{label} {y[-1]:.1f}%')
                ax.axhline(csp, color='#555555', lw=.8, ls=(0, (4, 2)), zorder=1)
                ax.text(.03, csp + .012 * (lim[b][1] - lim[b][0]), f'CSP {csp}%', color='#555555', fontsize=7.5,
                        va='bottom', transform=ax.get_yaxis_transform())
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
        save(fig, 'training_curves.pdf')


if __name__ == '__main__':
    example_game(); board_shapes(); expert_outcomes(); training_curves()
