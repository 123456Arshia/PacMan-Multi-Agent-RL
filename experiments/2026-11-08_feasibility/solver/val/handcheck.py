# Closed-form checks on tiny maps (reads C++ dumps in val/dump).
# (1) vs stationary Pac-Man (P0), the optimal ghost team captures within H iff min_i BFS(g_i,p) <= H.
# (2) corridor (7 cells, ids 0..6 left->right), 1 ghost: forced capture time T(pac=y, ghost=x) = 6-x if y>x else x.
# (3) ring (8-cycle) and other bipartite min-degree-2 maps: 1 ghost never forces capture; P3 never caught by 1 ghost.
import sys
from collections import deque
sys.path.insert(0, '')
def load(path):
    rows=[l.rstrip('\n') for l in open(path)]
    cells=sorted((r,c) for r in range(len(rows)) for c in range(len(rows[r])) if rows[r][c]!='1')
    cid={x:i for i,x in enumerate(cells)}
    NB=[[cid[(r+dr,c+dc)] for dr,dc in((-1,0),(1,0),(0,-1),(0,1)) if (r+dr,c+dc) in cid] for r,c in cells]
    n=len(cells); D=[]
    for s in range(n):
        d=[None]*n; d[s]=0; q=deque([s])
        while q:
            x=q.popleft()
            for y in NB[x]:
                if d[y] is None: d[y]=d[x]+1; q.append(y)
        D.append(d)
    return D
for m in ('corridor','ring','mixed','twoloop'):
    D=load(f'val/{m}.txt')
    for k in (1,2):
        bad=tot=0
        for H in (1,2,3,5,8):
            for line in open(f'val/dump/{m}_mdp{k}_P0_H{H}.txt'):
                x=line.split(); p=int(x[0]); g=[int(v) for v in x[1:1+k]]; v=float(x[1+k])
                tot+=1; bad+= (abs(v-(1.0 if min(D[gi][p] for gi in g)<=H else 0.0))>1e-12)
        print(f"HANDCHECK {m} k={k} P0: V_H == [min_i dist <= H] for H in 1,2,3,5,8: {tot-bad}/{tot} agree")
for o in 'ab':
    bad=tot=0
    for line in open(f'val/dump/corridor_game1{o}.txt'):
        y,x,t=map(int,line.split()); tot+=1; bad += (t!=(6-x if y>x else x))
    print(f"HANDCHECK corridor 1-ghost order {o}: T == (6-x if y>x else x): {tot-bad}/{tot} agree")
for m in ('ring','mixed','twoloop'):
    for o in 'ab':
        T=[int(l.split()[2]) for l in open(f'val/dump/{m}_game1{o}.txt')]
        print(f"HANDCHECK {m} (bipartite, min degree 2) 1-ghost order {o}: forced states = {sum(t>0 for t in T)} (expected 0)")
    v=[float(l.split()[2]) for l in open(f'val/dump/{m}_mdp1_P3_H20.txt')]
    print(f"HANDCHECK {m} 1-ghost vs P3, H=20: max capture prob = {max(v)} (expected 0)")
