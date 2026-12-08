from bench import *
def main():
 profile=json.loads((P/'profile.json').read_text());rows=json.loads((P/'matrix.json').read_text())['rows'];checks=0;verified=[];retained=0
 for row in rows:
  bits,m,n,k=(row[x] for x in ('bits','m','n','k'));base=row['base'];chosen=row['selected'];times=[]
  for seed in (2007,9021):
   a,b=data(bits,m,n,k,seed);expected=ref(a,b);p=Plan(a,b,profile=profile);assert p.mode==chosen and eq(p.compute(),expected);checks+=m*n
   if chosen!=base:
    f=median({name:lambda name=name:Plan(a,b,name).compute() for name in (base,chosen)},11);times.append(f[base]/f[chosen])
  key=f'{m}:{n}:{k}:{bits}:{bits}:{info(a,b)[-1]}'
  if chosen!=base and all(t>=1/.95 for t in times):retained+=1
  elif chosen!=base:profile['choices'][key]=base
  p=Plan(a,b,profile=profile);assert eq(p.compute(),expected);checks+=m*n
  if times:verified.append({'bits':bits,'m':m,'n':n,'k':k,'candidate':chosen,'ratios':times,'final':p.mode});print(bits,m,k,chosen,times,p.mode,flush=True)
 a,b=data(5,64,64,257,883);bad={'hardware':{},'choices':profile['choices']};assert Plan(a,b,profile=bad).mode==candidates(a,b)[0]
 # Test exact accumulator extremes, asymmetric wide operands, and input immutability from caller edits.
 rng=random.Random(83);extra=0
 for ba,bb in [(1,7),(8,7),(7,8),(16,3),(32,32),(65,1),(1,65),(129,97),(2048,3)]:
  for k in (1,17,65):
   a=np.array([[rng.getrandbits(ba) for _ in range(k)] for _ in range(3)],dtype=object);b=np.array([[rng.getrandbits(bb) for _ in range(2)] for _ in range(k)],dtype=object);expected=ref(a,b)
   for mode in candidates(a,b):
    p=Plan(a,b,mode);assert eq(p.compute(),expected);extra+=6
   p=Plan(a,b);a[:]=0;b[:]=0;assert eq(p.compute(),expected);extra+=6
 (P/'profile.json').write_text(json.dumps(profile,indent=2));(P/'verification.json').write_text(json.dumps({'checks':checks,'additional_checks':extra,'retained':retained,'tested_choices':len(verified),'rows':verified},indent=2));print('VERIFY',checks,extra,retained,len(verified),flush=True)
if __name__=='__main__':main()
