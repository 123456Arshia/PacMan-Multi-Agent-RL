import pandas as pd, numpy as np, math, os
D='/tmp/claude-0/-home-user-Dqn/dd0e8b6f-c812-5319-8593-aca13ddb7306/scratchpad/wf3_stage0/'
ep=pd.read_csv(D+'episodes.csv')
MAPS=['vendored','loops_a','arena_pillars','choke_rooms','branch_a']
def wilson(x,n,z=1.959963984540054):
    if n==0: return (0,0)
    ph=x/n; den=1+z*z/n; c=(ph+z*z/(2*n))/den; hw=z*math.sqrt(ph*(1-ph)/n+z*z/(4*n*n))/den
    return max(0,c-hw), min(1,c+hw)
def fmt(x,n):
    lo,hi=wilson(x,n); return f"{x/n:.3f} [{lo:.3f},{hi:.3f}]"
rows=[]
for (m,k,P,G),d in ep.groupby(['map','k','P','G']):
    T=d['T'].values; n=len(T); r=dict(map=m,k=k,P=P,G=G,n=n)
    for H in (50,100,150,500):
        x=int(((T>0)&(T<=H)).sum()); lo,hi=wilson(x,n); r[f'cap{H}']=x; r[f'rate{H}']=x/n; r[f'lo{H}']=lo; r[f'hi{H}']=hi
    for c in (100,150): r[f'rmst{c}']=np.where((T>0)&(T<=c),T,c).mean()
    caps=T[T>0]; r['median_T_cap500']=float(np.median(caps)) if len(caps) else float('nan')
    c100=T[(T>0)&(T<=100)]; r['median_T_cap100']=float(np.median(c100)) if len(c100) else float('nan')
    r['steps']=int(d.steps.sum()); r['g5_fallback_frac']=d.g5_fallback_steps.sum()/d.steps.sum() if G=='G5' else float('nan')
    rows.append(r)
S=pd.DataFrame(rows); S.to_csv(D+'summary_sim.csv',index=False)
out=[]
out.append('## Table A. k=2 simulation, protocol R, 500 episodes (seeds 0..499), one H=500 run per cell; rates at H=50/100/150/500 from the same runs (Wilson 95%)\n')
out.append('rmstC = mean of min(T,C) with uncaptured-by-C counted as C. median_T = median capture time among episodes captured within 500 (med100: among captured within 100). g5fb = fraction of G5 steps that used the fallback branch.\n')
out.append('| map | G | P | cap@50 | cap@100 | cap@150 | cap@500 | rmst100 | rmst150 | median_T | med100 | g5fb |')
out.append('|---|---|---|---|---|---|---|---|---|---|---|---|')
for m in MAPS:
    for G in ['G0','G1','G2','G3','G4','G5']:
        for P in ['P1','P2','P3','P5']:
            r=S[(S['map']==m)&(S.k==2)&(S.G==G)&(S.P==P)].iloc[0]
            out.append(f"| {m} | {G} | {P} | "+' | '.join(fmt(r[f'cap{H}'],r.n) for H in (50,100,150,500))+f" | {r.rmst100:.2f} | {r.rmst150:.2f} | {r.median_T_cap500:.1f} | {r.median_T_cap100:.1f} | "+(f"{r.g5_fallback_frac:.3f}" if G=='G5' else '-')+' |')
out.append('\n## Table B. Do P3 and P5 trajectories differ? (k=2, same seed, same ghost policy)\n')
out.append('traj_diff = fraction of the 500 seeds whose full state sequence (start..end) differs between the P3 run and the P5 run (shared RNG stream: a different tie-set size also shifts later random draws). mask_neq = fraction of visited steps where the P3 arg-max set differs from the P5 arg-max set; mask_disj = fraction where they are disjoint (P5 never picks a P3 move); measured along P3\'s own and along P5\'s own trajectories.\n')
out.append('| map | G | traj_diff | same T (frac seeds where P3 and P5 runs end with the same capture time, both-uncaptured counts as same) | mask_neq on P3 traj | mask_disj on P3 traj | mask_neq on P5 traj | mask_disj on P5 traj |')
out.append('|---|---|---|---|---|---|---|---|')
brow=[]
for m in MAPS:
    for G in ['G0','G1','G2','G3','G4','G5']:
        a=ep[(ep['map']==m)&(ep.k==2)&(ep.G==G)&(ep.P=='P3')].set_index('seed').sort_index()
        b=ep[(ep['map']==m)&(ep.k==2)&(ep.G==G)&(ep.P=='P5')].set_index('seed').sort_index()
        td=(a.traj_hash!=b.traj_hash).mean(); te=(a['T']==b['T']).mean()
        v=[a.p3p5_mask_neq_steps.sum()/a.steps.sum(), a.p3p5_mask_disjoint_steps.sum()/a.steps.sum(), b.p3p5_mask_neq_steps.sum()/b.steps.sum(), b.p3p5_mask_disjoint_steps.sum()/b.steps.sum()]
        brow.append(dict(map=m,G=G,traj_diff=td,sameT=te,neq_p3=v[0],disj_p3=v[1],neq_p5=v[2],disj_p5=v[3]))
        out.append(f"| {m} | {G} | {td:.3f} | {te:.3f} | "+' | '.join(f'{x:.3f}' for x in v)+' |')
pd.DataFrame(brow).to_csv(D+'p3_vs_p5.csv',index=False)
out.append('\n## Table C. k=3 and k=4, H=100 (from H=500 runs), protocol R, 500 episodes\n')
out.append('| map | k | G | P2 cap@100 | P3 cap@100 | P2 rmst100 | P3 rmst100 |')
out.append('|---|---|---|---|---|---|---|')
for m in MAPS:
    for k in (3,4):
        for G in ['G2','G3','G4','G5']:
            r2=S[(S['map']==m)&(S.k==k)&(S.G==G)&(S.P=='P2')].iloc[0]; r3=S[(S['map']==m)&(S.k==k)&(S.G==G)&(S.P=='P3')].iloc[0]
            out.append(f"| {m} | {k} | {G} | {fmt(r2.cap100,500)} | {fmt(r3.cap100,500)} | {r2.rmst100:.2f} | {r3.rmst100:.2f} |")
# R-game
rg=pd.read_csv(D+'rgame_b_k2.csv')
out.append('\n## Table D. R-game order (b) (Pac-Man commits first, ghosts best-respond), k=2: forced capture time T over protocol-R starts\n')
out.append('"prot" = exact distribution over all ordered valid tuples (p,g1,g2) with both BFS distances >= 8 (= protocol-R start law); "samp500" = the 500 sim.cpp starts (seeds 0..499). Table = full n^3 uint16 array (only canonical g1<=g2 entries used) = the P5 lookup table.\n')
out.append('| map | n | table entries | table MB | sweeps | build s | prot valid starts | prot frac forced | prot mean T | prot median | prot p90 | prot max | samp500 mean | samp500 median | samp500 p90 | samp500 max | default-start T |')
out.append('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
for _,r in rg.iterrows():
    out.append(f"| {r['map']} | {r.n} | {r.table_entries} | {r.table_bytes/1e6:.1f} | {r.sweeps} | {r.seconds} | {r.prot_valid_ordered} | {r.prot_frac_forced:.6f} | {r.prot_mean_T:.3f} | {r.prot_median_T} | {r.prot_p90_T} | {r.prot_max_T} | {r.samp500_mean_T:.3f} | {r.samp500_median_T} | {r.samp500_p90_T} | {r.samp500_max_T} | {r.default_T} |")
ro=pd.read_csv(D+'ropt_k2.csv')
out.append('\n## Table E. R-opt(P), k=2: exact optimal ghosts that know Pac-Man\'s policy P (observe state, not the realised move); V = P(capture within H)\n')
out.append('| map | P | H | V prot-R exact mean | V mean over 500 sampled starts | min V over prot starts | max survival (1-V) over prot starts | V default start |')
out.append('|---|---|---|---|---|---|---|---|')
for _,r in ro.iterrows():
    out.append(f"| {r['map']} | {r.P} | {r.H} | {r.V_prot_exact_mean:.9f} | {r.V_samp500_mean:.9f} | {r.V_prot_min:.9f} | {r.surv_prot_max:.3e} | {r.V_default:.9f} |")
if os.path.exists(D+'eval_k2.csv'):
    ev=pd.read_csv(D+'eval_k2.csv')
    out.append('\n## Table F. Exact policy evaluation (both policies memoryless & stochastic only through uniform tie-breaking; Pac-Man and ghost draws independent), k=2\n')
    out.append('V = P(capture within H), computed by backward induction over all ordered states (p,g1,g2) with the exact per-state action distributions (P: uniform over its arg-max set; G2: independent uniform over each ghost BFS arg-min set; G5: distribution derived in g5_dist_fast, verified against an independent scalar derivation and against the sampler). "prot" = exact expectation over the protocol-R start law (uniform over ordered valid tuples, RNG-independent); "500 starts" = the sim.cpp starts for seeds 0..499. sim = Table A rate on the same 500 starts. approx s.e. = sqrt(v(1-v)/500) with v = exact 500-start mean (an upper bound on the s.e. of the sim rate given the starts). rmst100 exact = sum_{t=0}^{99} (1 - mean V_t).\n')
    out.append('| map | P | G | H | V exact prot-R mean | V exact mean over 500 starts | sim rate (500 eps) | sim-exact | approx s.e. | rmst100 exact prot | rmst100 exact samp500 | rmst100 sim |')
    out.append('|---|---|---|---|---|---|---|---|---|---|---|---|')
    for _,r in ev.iterrows():
        s=S[(S['map']==r['map'])&(S.k==2)&(S.P==r.P)&(S.G==r.G)].iloc[0]
        sim=s[f'rate{r.H}'] if r.H in (50,100,150) else float('nan'); se=math.sqrt(max(r.V_samp500_mean*(1-r.V_samp500_mean),1e-12)/500)
        rm = f"{r.rmst100_prot_exact:.3f} | {r.rmst100_samp500:.3f} | {s.rmst100:.3f}" if r.H>=100 else '- | - | -'
        out.append(f"| {r['map']} | {r.P} | {r.G} | {r.H} | {r.V_prot_exact_mean:.6f} | {r.V_samp500_mean:.6f} | {sim:.3f} | {sim-r.V_samp500_mean:+.4f} | {se:.4f} | {rm} |")
# headroom
out.append('\n## Table G. Headroom at H=100, k=2: best single heuristic ghost (G0..G5, sim rate on the 500 starts) vs R-opt(P) (exact, mean over the same 500 starts; prot-R exact mean in brackets). gap = R-opt(samp500) - best. "saturated" if gap < 0.05.\n')
out.append('| map | P | best heuristic | best rate [Wilson] | runner-up | R-opt samp500 [prot exact] | gap | saturated? |')
out.append('|---|---|---|---|---|---|---|---|')
hrows=[]
for m in MAPS:
    for P in ['P1','P2','P3','P5']:
        d=S[(S['map']==m)&(S.k==2)&(S.P==P)].sort_values('rate100',ascending=False)
        b=d.iloc[0]; ties=d[d.rate100==b.rate100].G.tolist(); ru=d[d.rate100<b.rate100].iloc[0] if (d.rate100<b.rate100).any() else None
        q=ro[(ro['map']==m)&(ro.P==P)&(ro.H==100)]
        if len(q): q=q.iloc[0]; gap=q.V_samp500_mean-b.rate100; rs=f"{q.V_samp500_mean:.6f} [{q.V_prot_exact_mean:.6f}]"; sat='yes' if gap<0.05 else 'no'
        else: gap=float('nan'); rs='n/a'; sat='n/a'
        hrows.append(dict(map=m,P=P,best='/'.join(ties),best_rate=b.rate100,ropt_samp500=(q.V_samp500_mean if len(ro[(ro['map']==m)&(ro.P==P)&(ro.H==100)]) else float('nan')),gap=gap,saturated=sat))
        out.append(f"| {m} | {P} | {'/'.join(ties)} | {fmt(b.cap100,500)} | {ru.G+' '+format(ru.rate100,'.3f') if ru is not None else '-'} | {rs} | {gap:.3f} | {sat} |")
pd.DataFrame(hrows).to_csv(D+'headroom.csv',index=False)
open(D+'tables.md','w').write('\n'.join(out)+'\n')
print('\n'.join(out[-30:]))
