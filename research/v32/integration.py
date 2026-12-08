from testbench import graph,evaluate,P,run
from policy32 import key,select,select_public
import subprocess,json,random
j=json.loads((P/'bench_results.json').read_text());profiles={};checks=invalid=rounds=0
for r in j['profiles']:
 p=r['profile'];nodes,_,_=graph(p,320);profiles[key(nodes)]=r['candidate'] if r['accepted'] else r['train_ref']
(P/'policy.json').write_text(json.dumps(profiles,indent=2))
public=json.loads((P/'public_policy.json').read_text())
for q in range(12):
 p=q%6;nodes,_,_=graph(p,320);mode=select_public(nodes,public,materialize=q>=6);ins=[graph(p,s)[1] for s in range(330,342)];text=f'{len(nodes)} {len(ins[0])} {len(ins)} {mode}\n'+''.join(f'{o} {a} {b}\n' for o,a,b in nodes)+''.join(' '.join(format(x,'x') for x in v)+'\n' for v in ins)
 out=subprocess.run([str(P/'integration')],input=text,text=True,capture_output=True,check=True).stdout.splitlines();assert len(out)==len(ins)+1
 for line,v in zip(out,ins):assert [int(x,16) for x in line.split()[1:]]==evaluate(nodes,v);checks+=len(nodes);rounds+=1
 invalid+=int(out[-1].split()[1]);assert select(nodes+[('I',3,0)],profiles)==-8
# fresh topology uses safe fixed-width/GMP fallback
for b in (0,64,128,129,1048576):
 nodes=[('I',b,0),('I',b,0),('*',0,1),('S',2,b),('D',0,3)];v=[(1<<b)-1,(1<<b)-1];mode=select(nodes,profiles);assert mode==-8
 text=f'5 2 1 {mode}\n'+''.join(f'{o} {a} {c}\n' for o,a,c in nodes)+' '.join(format(x,'x') for x in v)+'\n';out=subprocess.run([str(P/'integration')],input=text,text=True,capture_output=True,check=True).stdout.splitlines();assert [int(x,16) for x in out[0].split()[1:]]==evaluate(nodes,v);checks+=5;rounds+=1;invalid+=int(out[-1].split()[1])
print(checks,rounds,invalid);(P/'integration_results.json').write_text(json.dumps({'comparisons':checks,'updates':rounds,'invalid':invalid}))
