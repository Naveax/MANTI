import random, subprocess, json, pathlib, statistics, time
P=pathlib.Path(__file__).parent
TH=list(range(129))+[-1]
def evaluate(nodes,inputs):
 v=[];it=iter(inputs)
 for op,a,b in nodes:
  if op=='I':v.append(next(it));continue
  x=v[a];y=0 if op=='S' else v[b]
  v.append({'+':lambda:x+y,'*':lambda:x*y,'^':lambda:x^y,'&':lambda:x&y,'D':lambda:abs(x-y),'S':lambda:x>>b}[op]())
 return v
def run(nodes,inputs,thresholds,reps):
 text=f'{len(nodes)} {len(inputs)} {reps}\n'+''.join(f'{o} {a} {b}\n' for o,a,b in nodes)+' '.join(format(v,'x') for v in inputs)+'\n'+str(len(thresholds))+' '+' '.join(map(str,thresholds))+'\n'
 p=subprocess.run([str(P/'runner')],input=text,text=True,capture_output=True,check=True)
 lines=p.stdout.splitlines();v=[int(x,16) for x in lines[0].split()[1:]];assert v==evaluate(nodes,inputs)
 d={}
 for line in lines[1:]:
  t,med,payload,*samples=line.split();d[int(t)]={'ns':float(med),'payload':int(payload),'samples':[float(x) for x in samples]}
 return d,len(v)*(len(d)+1)
def small(seed=32):
 rng=random.Random(seed);checks=0;cases=0
 for b in list(range(129))+[129,191,255,256,257,511,1024,4096,16384,65536,262144,1048576]:
  nodes=[('I',b,0),('I',b,0),('+',0,1),('*',0,1),('^',2,3),('&',3,0),('S',3,b),('D',4,2),('S',7,b*2+5),('*',8,3)]
  for pattern in range(3):
   a=(1<<b)-1 if pattern==0 else rng.getrandbits(b) if pattern==1 else 0
   c=(1<<b)-1 if pattern==0 else rng.getrandbits(b)
   t=TH if b<=128 else [-1,0,32,64,65,127,128]
   _,n=run(nodes,[a,c],t,1);checks+=n;cases+=1
 print('width tests',cases,checks,flush=True);return {'cases':cases,'comparisons':checks,'widths':141}
def graph(profile,seed,n=4099):
 # topology fixed per profile, values independent by seed; explicitly include nonlinear multiplication and shrink steps
 r=random.Random(100+profile);v=random.Random(seed);nodes=[];inputs=[];bounds=[]
 widths=[[0,1,3,7,11,17,25],[1,9,17,31,49,63],[0,9,31,64,65,95,127,128,129,191,256],[64,65,127,128,129,256,511,1024],[0,0,0,1,4,8],[0,16,32,64,96,128,192,512]][profile]
 cap=[56,128,384,2048,30,512][profile]
 for i in range(128):
  b=r.choice(widths);nodes.append(('I',b,0));bounds.append(b);inputs.append(v.getrandbits(b))
 for i in range(128,n):
  a=r.randrange(i);b=r.randrange(i);x,y=bounds[a],bounds[b];op=r.choice(['+','*','^','&','D','S']);
  if op=='+':z=max(x,y)+(1 if x and y else 0)
  elif op=='*':z=x+y if x and y else 0
  elif op in ('^','D'):z=max(x,y)
  elif op=='&':z=min(x,y)
  else:b=r.randrange(x+1) if x else 0;z=max(0,x-b)
  if z>cap:op='S';b=max(0,x-r.randrange(cap+1));z=x-b
  nodes.append((op,a,b));bounds.append(z)
 return nodes,inputs,bounds
if __name__=='__main__':
 a=small();(P/'test_results.json').write_text(json.dumps(a));out=[];total=0
 for p in range(6):
  nodes,ins,b=graph(p,320);d,n=run(nodes,ins,TH,7);total+=n
  # choose from calibration only, plus smallest representative of near-tied candidates (same slot assignments)
  cand=min((k for k in d if k not in (-2,-3,-4)),key=lambda t:d[t]['ns']); base=min([k for k in d if k in (-2,-3,-4)],key=lambda k:d[k]['ns']);
  hold=[]
  for seed in (321,322):
   nodes,ins,b=graph(p,seed);h,n=run(nodes,ins,sorted(set([-1,0,64,128]+([cand] if cand>=-1 else []))),21);total+=n;bestref=min((k for k in h if k in (-2,-3,-4)),key=lambda k:h[k]['ns']);hold.append({'seed':seed,'data':h,'ref':bestref,'speedup':h[bestref]['ns']/h[cand]['ns'],'gmp_speedup':h[-2]['ns']/h[cand]['ns']})
  accepted=min(h['speedup'] for h in hold)>=1.05
  row={'profile':p,'max_bound':max(b),'distinct_bounds':len(set(b)),'candidate':cand,'train_ref':base,'train':d,'holdout':hold,'accepted':accepted,'counts':{str(t):sum(x<=t for x in b) for t in (0,64,128)}};out.append(row)
  print(p,cand,base,'max',max(b),'speedups',[round(h['speedup'],3) for h in hold],'gmp',[round(h['gmp_speedup'],3) for h in hold],accepted,flush=True)
  (P/'bench_results.json').write_text(json.dumps({'comparisons':total,'profiles':out},indent=2))
