import csv,json
from pathlib import Path

def load(name, keys):
    with open(name+'.csv') as f:return {tuple(int(r[k]) for k in keys):r for r in csv.DictReader(f)}
D=[load(f,('bits','k','width')) for f in ('strong_train','strong_holdout','strong_holdout2')]
P=sorted(set(k[:2] for k in D[0])); rows=[]
for p in P:
    ks=[k for k in D[0] if k[:2]==p]
    k,m=min(((k,m) for k in ks for m in ('scalar_ns','avx_ns')),key=lambda km:float(D[0][km[0]][km[1]]))
    rs=[float(d[k]['native_ns'])/float(d[k][m]) for d in D]
    mem=float(D[0][k]['bytes'])/float(D[0][k]['native_bytes'])
    cold=[float(d[k]['raw64_ns'])/float(d[k]['full_ns']) for d in D]
    # separate no-extra-payload policy: train only, then check fixed choice
    km,mm=min(((j,z) for j in ks if int(D[0][j]['bytes'])<=int(D[0][j]['native_bytes']) for z in ('scalar_ns','avx_ns')),key=lambda jm:float(D[0][jm[0]][jm[1]]),default=(None,None))
    budget=None if km is None else {'width':km[2],'kernel':mm,'ratios':[float(d[km]['native_ns'])/float(d[km][mm]) for d in D]}
    rows.append({'bits':p[0],'k':p[1],'width':k[2],'kernel':m,'ratios':rs,'payload_ratio':mem,'cold_ratios':cold,'accept':min(rs)>=1.05,'budget':budget,'budget_accept':budget is not None and min(budget['ratios'])>=1.05})
G=[load(f,('profile','shape','edits','block','quantum','threads','mode')) for f in ('train','holdout','holdout2')]
ns=lambda d,k:float(d[k]['ns'])
g=[]
for p in sorted(set(k[:3] for k in G[0])):
    a=[k for k in G[0] if k[:3]==p and k[-1]==1]; b=[k for k in G[0] if k[:3]==p and k[-1]==0 and k[3]]; base=[k for k in G[0] if k[:3]==p and k[3]==0]; k=min(a,key=lambda k:ns(G[0],k)); old=min(b,key=lambda k:ns(G[0],k)); ratios=[ns(d,old)/ns(d,k) for d in G]; strong=[min(ns(d,x) for x in b)/ns(d,k) for d in G]; v35=[min(ns(d,x) for x in base)/ns(d,k) for d in G];g.append(dict(profile=p,mode=k[3:],fixed_ratios=ratios,strong_ratios=strong,v35_ratios=v35,accept=min(strong)>=1.05))
json.dump({'lanes':rows,'dag':g},open('policy37.json','w'),indent=2)
print('lanes profiles',len(rows),'accepted',sum(r['accept'] for r in rows),'budget accepted',sum(r['budget_accept'] for r in rows),'cold accepted',sum(min(r['cold_ratios'])>=1.05 for r in rows))
print('best',sorted(rows,key=lambda r:min(r['ratios']),reverse=True)[:8]); print('max cold',max(min(r['cold_ratios']) for r in rows));print('lane checks',sum(int(r['checks']) for d in D for r in d.values())); print('dag checks',sum(int(r['checks']) for d in G for r in d.values()));print('dag accepted',sum(r['accept'] for r in g));print('same config',sum(min(ns(d,k[:-1]+(0,))/ns(d,k) for d in G)>=1.05 for k in G[0] if k[-1]==1))
