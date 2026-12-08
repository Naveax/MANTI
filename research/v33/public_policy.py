import subprocess,json,csv,collections
p=json.load(open('policy.json')); inp='\n'.join(str(r['selected']) for r in p)+'\n'; outs=[]
for seed in (334,335):
 f=f'public_{seed}.csv'
 with open(f,'w') as o:subprocess.run(['./publicbench',str(seed),'holdout'],input=inp,text=True,stdout=o,check=True)
 d=collections.defaultdict(dict)
 for r in csv.DictReader(open(f)):d[int(r['profile']),int(r['k'])][int(r['mode'])]=float(r['ns'])
 outs.append(d)
for r in p:
 k=r['profile'],r['changes']; m=r['selected']; r['public_speed']=[min(d[k][-2],d[k][-1])/d[k][m] for d in outs]; r['public_accepted']=r['final_accepted'] and k[1]>0 and min(r['public_speed'])>=1.05
json.dump(p,open('public_policy_results.json','w'),indent=2)
