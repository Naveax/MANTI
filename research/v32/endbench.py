from testbench import graph,P
import json,subprocess,statistics,sys
seed=int(sys.argv[1]) if len(sys.argv)>1 else 400
j=json.loads((P/'bench_results.json').read_text());results=[]
for r in j['profiles']:
 p=r['profile'];nodes,_,_=graph(p,320);ins=[graph(p,s)[1] for s in range(seed,seed+31)];mode=r['candidate'] if r['accepted'] else r['train_ref'];base=r['train_ref'];text=f'{len(nodes)} {len(ins[0])} {len(ins)} {base} {mode}\n'+''.join(f'{o} {a} {b}\n' for o,a,b in nodes)+''.join(' '.join(format(x,'x') for x in v)+'\n' for v in ins)
 lines=subprocess.run([str(P/'endbench')],input=text,text=True,capture_output=True,check=True).stdout.splitlines();setup=list(map(float,lines[0].split()[1:]));rows=[list(map(float,l.split())) for l in lines[1:]];med=[statistics.median(v) for v in zip(*rows)];results.append({'profile':p,'base':base,'chosen':mode,'setup_ns':setup,'samples_ns':rows,'median_ns':med,'update_speedup':med[0]/med[1],'full_speedup':med[2]/med[3]});print(p,round(med[0]/med[1],3),round(med[2]/med[3],3),med)
(P/f'end_results_{seed}.json').write_text(json.dumps({'comparisons':6*31*4099,'profiles':results},indent=2))
