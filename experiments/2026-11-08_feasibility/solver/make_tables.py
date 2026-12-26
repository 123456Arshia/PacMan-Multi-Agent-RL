# Build markdown tables from solver outputs in final/.  Usage: python3 -I make_tables.py > tables.md
import glob, os, re
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'final')
MAPS = ['arena_pillars', 'vendored', 'branch_a', 'loops_a', 'loops_b', 'choke_rooms']
FAM = {'arena_pillars': 'F-debug/debug', 'vendored': 'F-vendored/train', 'branch_a': 'F-branch/train',
       'loops_a': 'F-loops/train', 'loops_b': 'F-loops/validation', 'choke_rooms': 'F-chokepoints/test-heldout'}

def parse(tag):
    rows = []
    for f in sorted(glob.glob(os.path.join(D, '*.out'))):
        for line in open(f):
            if line.startswith(tag + ' '):
                kv = dict(x.split('=', 1) for x in line.split()[1:] if '=' in x)
                rows.append(kv)
    return rows

maps = {r['name']: r for r in parse('MAP')}
games = parse('GAME'); cdfs = parse('GAMECDF'); mdps = parse('MDP'); curves = parse('CURVE')
def g(lst, **kw):
    return [r for r in lst if all(r.get(k) == str(v) for k, v in kw.items())]

print('### Maps\n')
print('| map | family/split | cells n | Pac-Man start | default ghosts (first 2 used for k=2) |')
print('|---|---|---|---|---|')
for m in MAPS:
    r = maps[m]
    print(f"| {m} | {FAM[m]} | {r['n']} | {r['pstart']} | {r['ghosts']} |")

print('\n### R-game: forced capture (worst case vs adversarial Pac-Man), no horizon cap\n')
print('All non-captured ordered states (Pac-Man not on a ghost cell; ghosts may share a cell). '
      '"prot" = protocol-R-valid states (every ghost at BFS distance >= 8). T = forced capture time in joint steps (min over ghost strategies, max over Pac-Man strategies).\n')
print('| map | k | order | states | forced | frac forced | max T | mean T (forced) | prot frac forced | prot max T | prot mean T | default-start T | 500 sampled starts: forced / mean T / max T | cap H=500 differs? |')
print('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
for m in MAPS:
    for k in ('1', '2'):
        for o in 'ab':
            rr = g(games, map=m, k=k, order=o)
            if not rr: print(f'| {m} | {k} | {o} | not computed |'); continue
            r = rr[0]
            dflt = r['default_T'] if r['default_T'] != '0' else 'not forced'
            differs = 'no' if r['forced_le500'] == r['forced'] else 'YES'
            sm = f"{r['samp500_forced']}/500 / {float(r['samp500_meanT']):.2f} / {r['samp500_maxT']}" if r['samp500_forced'] != '0' else '0/500 / - / -'
            mt = f"{float(r['meanT']):.2f}" if r['forced'] != '0' else '-'
            pmt = f"{float(r['prot_meanT']):.2f}" if r['prot_forced'] != '0' else '-'
            print(f"| {m} | {k} | {'(a) ghosts first' if o=='a' else '(b) Pac-Man first'} | {r['states']} | {r['forced']} | {float(r['frac']):.6f} | {r['maxT'] if r['forced']!='0' else '-'} | {mt} | {float(r['prot_frac']):.6f} | {r['prot_maxT'] if r['prot_forced']!='0' else '-'} | {pmt} | {dflt} | {sm} | {differs} |")

print('\n### R-game: CDF of forced capture time over protocol-valid starts, k=2 (fraction with T <= h; unforced counted as never)\n')
hs = [20, 30, 40, 50, 60, 70, 80, 100]
print('| map | order | ' + ' | '.join(f'T<={h}' for h in hs) + ' |')
print('|---|---|' + '---|' * len(hs))
for m in MAPS:
    for o in 'ab':
        rr = g(cdfs, map=m, k='2', order=o)
        if not rr: continue
        r = rr[0]
        print(f"| {m} | {o} | " + ' | '.join(f"{float(r['le%d' % h]):.4f}" for h in hs) + ' |')

def fmtV(v, s):
    v = float(v); s = float(s)
    if s == 0: return '1 (exact)'
    if s == 1: return '0 (exact)'
    if s < 1e-6: return f'1 - {s:.2e}'
    return f'{v:.6f}'

print('\n### R-opt(P): optimal ghost team vs KNOWN Pac-Man policy, P(capture within H)\n')
print('"1 - x" = value is 1 minus survival probability x (survival computed directly in double precision). '
      '"exact" = survival probability is exactly 0 or 1 (no rounding). samp500 = mean over the 500 protocol-R starts (seeds 0..499); '
      'exact-R = expectation over the protocol-R start distribution (uniform over all valid tuples); sure = fraction of protocol-valid starts with capture probability exactly 1.\n')
print('| map | k | P | H | default start | samp500 mean | exact-R mean | min over valid starts | sure-capture frac |')
print('|---|---|---|---|---|---|---|---|---|')
for m in MAPS:
    for k in ('1', '2'):
        for pol in ('1', '3', '4'):
            for H in ('200', '500'):
                rr = g(mdps, map=m, k=k, pol='P' + pol, H=H)
                if not rr: print(f'| {m} | {k} | P{pol} | {H} | not computed | | | | |'); continue
                r = rr[0]
                print(f"| {m} | {k} | P{pol} | {H} | {fmtV(r['V_default'], r['surv_default'])} | {fmtV(r['V_samp500_mean'], r['surv_samp500_mean'])} | "
                      f"{fmtV(r['V_protocol_exact_mean'], r['surv_protocol_mean'])} | {float(r['V_protocol_min']):.6f} | {float(r['protocol_frac_sure_capture']):.6f} |")

print('\n### R-opt(P), k=2: capture-within-H curve (exact-R mean over protocol starts; default start in brackets)\n')
hs = [10, 20, 30, 40, 50, 60, 80, 100]
for pol in ('1', '3', '4'):
    print(f'\n**P{pol}**\n')
    print('| map | ' + ' | '.join(f'H={h}' for h in hs) + ' | fixpoint (all values exact) at t |')
    print('|---|' + '---|' * len(hs) + '---|')
    for m in MAPS:
        cells = []
        fx = None
        for h in hs:
            rr = g(curves, map=m, k='2', pol='P' + pol, H=h) + g(mdps, map=m, k='2', pol='P' + pol, H=h)
            if not rr: cells.append('-'); continue
            r = rr[0]; fx = r['fixpoint_at']
            cells.append(f"{float(r['V_protocol_exact_mean']):.4f} ({float(r['V_default']):.3f})")
        print(f'| {m} | ' + ' | '.join(cells) + f" | {fx if fx and fx != '-1' else 'none'} |")

print('\n### R-opt(P), k=1: capture-within-H curve for P1 (exact-R mean; default in brackets)\n')
hs = [10, 20, 30, 50, 100]
print('| map | ' + ' | '.join(f'H={h}' for h in hs) + ' |')
print('|---|' + '---|' * len(hs))
for m in MAPS:
    cells = []
    for h in hs:
        rr = g(curves, map=m, k='1', pol='P1', H=h)
        if not rr: cells.append('-'); continue
        r = rr[0]
        cells.append(f"{float(r['V_protocol_exact_mean']):.4f} ({float(r['V_default']):.3f})")
    print(f'| {m} | ' + ' | '.join(cells) + ' |')

gd = parse('GAMED')
print('\n### R-game k=2 restricted to all-distinct cells (Pac-Man, ghost 1, ghost 2 pairwise distinct)\n')
print('| map | order | distinct states | forced | frac | max T | mean T | prot states | prot frac |')
print('|---|---|---|---|---|---|---|---|---|')
for m in MAPS:
    for o in 'ab':
        rr = g(gd, map=m, order=o)
        if not rr: continue
        r = rr[0]
        print(f"| {m} | {o} | {r['distinct_states']} | {r['forced']} | {float(r['frac']):.6f} | {r['maxT']} | {float(r['meanT']):.2f} | {r['prot_states']} | {float(r['prot_frac']):.6f} |")
