import pandas as pd, numpy as np
ep = pd.read_csv('episodes.csv')
old = pd.read_csv('../wf2_heur/results.csv'); old = old[old.start=='random']
rows=[]; mism=0; n=0
for (m,k,P,G),d in ep.groupby(['map','k','P','G']):
    o = old[(old['map']==m)&(old.k==k)&(old.P==P)&(old.G==G)]
    if len(o)==0: continue
    o=o.iloc[0]; T=d['T'].values; caps=(T>0).sum(); cap200=((T>0)&(T<=200)).sum()
    med = np.median(T[T>0]) if caps else -1
    rm = np.where(T>0,T,500).mean()
    ok = caps==o.captures and cap200==o.cap200 and abs(med-o.median_T)<1e-9 and abs(rm-o.rmst500)<0.006
    n+=1; mism+= (not ok)
    if not ok: print('MISMATCH',m,k,P,G,caps,o.captures,med,o.median_T,rm,o.rmst500)
print('configs compared',n,'mismatches',mism)
