"""Fill the tables of results_section.md from architecture_results.json (the final evaluations of the iLab runs)."""
import json, math, os
here = os.path.dirname(os.path.abspath(__file__))
o = json.load(open(os.path.join(here, 'architecture_results.json')))
N = dict(hrm='HRM', hrm_fullgrad='HRM, full gradient', hrm_ms2='HRM, multi-scale', hrm_ms_ctl='HRM, multi-scale control',
         trm='TRM', trm_ms2='TRM, multi-scale', trm_ms_ctl='TRM, multi-scale control', prop='Propagation network',
         ff='Feed-forward, 8 blocks', ff_deep='Feed-forward, 48 blocks')
B = ['Beginner 8x8/10', 'Beginner 9x9/10', 'Intermediate 16x16/40', 'Intermediate 15x13/40', 'Expert 30x16/99']
X = ['Dense 16x16/50', 'Expert-lite 30x16/80', 'Large 24x24/90']

def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)

def cell(w, n): return '%.1f (%.1f–%.1f)' % (100 * w / n, *wilson(w, n))
def table(head, rows): return '\n'.join('| ' + ' | '.join(r) + ' |' for r in [head, ['---'] * len(head)] + rows)
def rows(keys):
    out = []
    for n, label in N.items():
        out.append([label] + ([cell(o[n]['final'][k]['wins'], o[n]['final'][k]['games']) for k in keys] if n in o else ['pending'] * len(keys)))
    return out

setup = table(['Model', 'Parameters', 'Updates in 6 h', 'Learning rate'],
              [[l] + ([f"{o[n]['meta']['params'] / 1e6:.1f}M", f"{o[n]['meta']['updates'] / 1e3:.0f}k", f"{o[n]['meta']['lr'] * 1e4:.0f}e-4"]
                      if n in o else ['5.8M', 'pending', 'pending']) for n, l in N.items()])
main = table(['Model', '8×8, 10 mines', '9×9, 10', '16×16, 40', '15×13, 40', '30×16, 99 (expert)'], rows(B)
             + [['*CSP solver (reference)*'] + [cell(w, 2000) for w in (1625, 1830, 1527, 903, 688)]])
new = table(['Model', '16×16, 50 mines', '30×16, 80', '24×24, 90'], rows(X))
r = []
for n, l in N.items():
    if n not in o: r.append([l] + ['pending'] * 3); continue
    f = o[n]['final'][B[4]]; g, w, d = f['games'], f['wins'], f['guess_deaths']
    r.append([l, f'{100 * w / g:.1f}', f'{100 * d / g:.1f}', f'{100 * (g - w - d) / g:.1f}'])
loss = table(['Model', 'Won', 'Lost on a forced guess', 'Lost on a move judged safe'], r)

def pool(k, S, thr):
    R = [a for n, a in o.items() if not n.startswith('ff')]   # feed-forward networks have no recurrent passes
    rs = [t for a in R for t in a['ttc'] if t['board'] == k and t['segments'] == S and abs(t['thr'] - thr) < 1e-9]
    if S == 2 and thr == .002: rs = [a['final'][k] for a in R]
    return f"{100 * sum(t['wins'] for t in rs) / sum(t['games'] for t in rs):.1f}"
think = table(['Safety threshold', 'Passes per move', '16×16, 40', '15×13, 40', '30×16, 99 (expert)'],
              [[f'{100 * t:g}%', str(S)] + [pool(k, S, t) for k in B[2:]] for t in (.002, .0005) for S in (2, 4)])
s = open(os.path.join(here, 'results_template.md')).read()
for k, v in dict(SETUP=setup, MAIN=main, NEW=new, LOSS=loss, THINK=think).items(): s = s.replace('{{' + k + '}}', v)
open(os.path.join(here, 'results_section.md'), 'w').write(s)
