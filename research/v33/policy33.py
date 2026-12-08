import csv,json,subprocess,collections

def load(p):
 d=collections.defaultdict(dict)
 for r in csv.DictReader(open(p)):
  d[int(r['profile']),int(r['k'])][int(r['mode'])]=float(r['ns'])
 return d
train=load('train.csv');keys=sorted(train)
win={k:min(train[k],key=train[k].get) for k in keys}
base={k:min((-2,-1),key=train[k].get) for k in keys}
def run(seed,choices):
 name=f'holdout_{seed}.csv'
 with open(name,'w') as out:subprocess.run(['./bench',str(seed),'holdout'],input='\n'.join(str(choices[k]) for k in keys)+'\n',text=True,stdout=out,check=True)
 return load(name)
a=run(331,win);b=run(332,win)
rows=[];accepted={}
for k in keys:
 m=win[k]; speeds=[min(x[k][-2],x[k][-1])/x[k][m] for x in (a,b)]
 ok=m>=0 and min(speeds)>=1.05
 accepted[k]=m if ok else base[k]
 rows.append(dict(profile=k[0],changes=k[1],candidate=m,selected=accepted[k],accepted=ok,speed=speeds,baseline_ns=[min(x[k][-2],x[k][-1]) for x in (a,b)],candidate_ns=[x[k][m] for x in (a,b)]))
c=run(333,accepted)
for r,k in zip(rows,keys):r['final_speed']=min(c[k][-2],c[k][-1])/c[k][accepted[k]];r['final_ns']=c[k][accepted[k]];r['final_baseline_ns']=min(c[k][-2],c[k][-1]);r['final_accepted']=r['accepted'] and r['final_speed']>=1.05
# Reject candidate that failed final check; fall back on calibrated full mode.
for r,k in zip(rows,keys):
 if r['accepted'] and not r['final_accepted']:r['selected']=base[k]
json.dump(rows,open('policy.json','w'),indent=2)
print('accepted two/final',sum(r['accepted'] for r in rows),sum(r['final_accepted'] for r in rows),'max conservative nonzero',max((min(*r['speed'],r['final_speed']) for r in rows if r['changes'] and r['final_accepted']),default=0),'max all',max((min(*r['speed'],r['final_speed']) for r in rows if r['final_accepted']),default=0))
for r in rows:
 print(r['profile'],r['changes'],r['selected'],*[round(v,3) for v in r['speed']],round(r['final_speed'],3),r['final_accepted'])
