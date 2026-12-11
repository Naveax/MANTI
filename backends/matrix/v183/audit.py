import csv,sys,statistics,math,json
from collections import defaultdict
from itertools import product
def audit(lines):
    it=csv.reader(lines)
    if next(it,None)!=["n","profile","route","rep","ns","rows","cols","products","isa","mode","checks","probes","exhausted","active","support_mode","support_reads","refinements","full_axes","hash_reads","group_mode","sample_duplicates","groups","active_groups","group_checks","group_probes","group_hash_reads","aggregate_max","proportional_mode","screen_duplicates","primitive_groups","primitive_active","normalized","wide","primitive_checks","primitive_probes","primitive_hash_reads","primitive_max","rank_mode","rank","verified","fractional_rows","basis_products","reconstruct_products","determinant","early_reject","minor_tests","fast_rows","wide_rows","integer_rows","normalized_basis","compact_mode","compact_rows","compact_cols","compact_products","compact_checks","compact_probes","compact_exhausted","compact_refinements","compact_full","compact_hash"]:raise ValueError("header")
    raw=defaultdict(dict);meta={};marker=False
    profiles=set(product((16,64,128,256),range(68)))
    for row in it:
        if marker:raise ValueError("after marker")
        if row==["ALL_PARITY_PASS"]:marker=True;continue
        if len(row)!=60:raise ValueError("width")
        n,p,r,i=map(int,row[:4]);v=float(row[4]);a,b,c,isa,mode,checks,probes,ex,active,sm,reads,ref,full,hash_reads,gm,sd,g,ag,gc,gp,gh,am,pm,sd2,g2,ag2,norm,wide,pc,pp,ph,ma,rm,rk,vr,fr,bp,rp,det,er,mt,fast,wide_rows,integer,norm_basis,cm,cr,cc,cp,cch,cpr,ce,cre,cf,ch=map(int,row[5:])
        if (n,p) not in profiles or not 0<=r<40 or not 0<=i<9 or not math.isfinite(v) or v<=0 or i in raw[n,p,r]:raise ValueError("sample")
        val=(a,b,c,isa,mode,checks,probes,ex,active,sm,reads,ref,full,hash_reads)
        extra=(gm,sd,g,ag,gc,gp,gh,am)
        primitive=(pm,sd2,g2,ag2,norm,wide,pc,pp,ph,ma)
        rankmeta=(rm,rk,vr,fr,bp,rp,det)
        recon=(er,mt,fast,wide_rows,integer,norm_basis)
        compact=(cm,cr,cc,cp,cch,cpr,ce,cre,cf,ch)
        if r<38 and any(compact):raise ValueError("legacy compact")
        if r>=38:
            if cm not in (0,1,2,3):raise ValueError("compact mode")
            if cm==0 and any(compact):raise ValueError("compact bypass")
            if (cm!=0)!=(sm==4):raise ValueError("compact admission")
            if cm:
                if not (1<=cr<=n and 1<=cc<=n and cp==cr*active*cc and c==n*active*n and cp<=c and 0<=cch<=16*n*active and 0<=cpr<=16*n+2048 and 0<=ce<=2 and 0<=cre<=8 and 0<=cf<=2 and cf<=cre and 0<=ch<=2*n*(active+22)):raise ValueError("compact accounting")
                if cm<=2 and (cr,cc)!=(n,n):raise ValueError("compact identity")
                if cm==1 and (r!=39 or c>32768 or any((cch,cpr,ce,cre,cf,ch))):raise ValueError("compact small")
                if cm==3 and (cp>=c or (r==39 and cp*8>c*7)):raise ValueError("compact reduction")
            if p>=60 and r==38 and ((p-60)%4!=3) and (cm!=3 or active!=n//2):raise ValueError("compact fixture")
        if r<36 and any(recon):raise ValueError("legacy reconstruction")
        if r>=36:
            if not (er in (0,1) and 0<=mt<=4 and 0<=fast<=n and 0<=wide_rows<=n and 0<=integer<=n and 0<=norm_basis<=rk):raise ValueError("reconstruction bounds")
            if er and (rm!=1 or not mt or vr):raise ValueError("early reject")
            if rm==0 and any(recon):raise ValueError("bypass reconstruction")
            if rm<=2 and any((fast,wide_rows,integer,norm_basis)):raise ValueError("no reconstruction")
            if rm>=3 and (fast+wide_rows!=n or integer+fr!=n):raise ValueError("row coverage")
        if r<34 and any(rankmeta):raise ValueError("legacy rank")
        if r>=34:
            if not (0<=rm<=4 and 0<=rk<=2 and 0<=vr<=2*n*n and 0<=fr<=n and 0<=det<=2**41):raise ValueError("rank bounds")
            if rm==0 and any(rankmeta):raise ValueError("rank bypass")
            if rm==1 and (rk or fr or bp or rp or det):raise ValueError("rank reject")
            if r in (35,37) and n**3<=32768 and rm:raise ValueError("rank small")
            if rm>=2:
                if not (rk==rm-2 and (a,b)==(n,n) and active==rk and bp==rk*n*n and rp==rk*n*n and c==bp+rp and (det!=0)==bool(rk) and (isa!=0)==bool(rk) and not any(extra) and not any(primitive) and not any((mode,checks,probes,ex,sm,reads,ref,full,hash_reads))):raise ValueError("rank output")
                if not rk and (vr or fr):raise ValueError("zero rank")
            if 52<=p<60 and r in (34,36):
                exact=(3,4,1,2)[(p-52)%4]
                if rm!=exact:raise ValueError("rank fixture")
        if r>=34 and rm>=2:
            if meta.setdefault((n,p,r),val+extra+primitive+rankmeta+recon+compact)!=val+extra+primitive+rankmeta+recon+compact:raise ValueError("unstable rank")
            raw[n,p,r][i]=v;continue
        if r<32 and any(primitive):raise ValueError("legacy primitive")
        if r>=32:
            if not (0<=pm<=2 and 0<=sd2<min(32,n) and 0<=g2<=n and 0<=ag2<=g2 and 0<=norm<=n and wide in (0,1) and 0<=pc<=8*n*n and 0<=pp<=8*n+1024 and 0<=ph<=n*(n+22) and 0<=ma<=n*2**40):raise ValueError("primitive bounds")
            if pm==0 and any((g2,ag2,norm,wide,pc,pp,ph,ma)):raise ValueError("primitive bypass")
            if pm==1 and (not g2 or ag2 or wide or ma):raise ValueError("primitive rejected")
            if r==33 and n**3<=32768 and (pm or sd2):raise ValueError("primitive small")
            if pm==2:
                if not (0<g2<n and (r!=33 or g2*2<=n) and (a,b)==(n,n) and active==ag2 and c==n*ag2*n and isa in (0,1,3,11,12) and (isa==0)==(not ag2 or bool(wide)) and bool(wide)==(ma>2147483647) and not any(extra) and not any((mode,checks,probes,ex,sm,reads,ref,full,hash_reads))):raise ValueError("primitive output")
                if (ma==0)!=(ag2==0):raise ValueError("primitive zero")
            if 44<=p<52 and r==32 and (p-44)%4<=1 and (pm!=2 or g2!=1):raise ValueError("primitive fixture")
        if r>=32 and pm==2:
            if meta.setdefault((n,p,r),val+extra+primitive+rankmeta+recon+compact)!=val+extra+primitive+rankmeta+recon+compact:raise ValueError("unstable primitive")
            raw[n,p,r][i]=v;continue
        if r<30 and any(extra):raise ValueError("legacy group")
        if r>=30:
            if not (0<=gm<=2 and 0<=sd<min(32,n) and 0<=g<=n and 0<=ag<=g and 0<=gc<=8*n*n and 0<=gp<=8*n+1024 and 0<=gh<=n*(n+22) and 0<=am<=n*2**20):raise ValueError("group budget")
            if gm==0 and any((g,ag,gc,gp,gh,am)):raise ValueError("group bypass")
            if gm==1 and (not g or ag or am):raise ValueError("group rejected")
            if r>=31 and n**3<=32768 and (gm or sd):raise ValueError("small group bypass")
            if gm==2:
                if not (0<g<n and (r==30 or g*2<=n) and (a,b)==(n,n) and active==ag and c==n*ag*n and isa in (0,1,3,11,12) and (isa==0)==(ag==0) and not any((mode,checks,probes,ex,sm,reads,ref,full,hash_reads))):raise ValueError("group output")
                if (am==0)!=(ag==0):raise ValueError("aggregate zero")
            if 36<=p<44 and r==30 and (p-36)%4<=1:
                if gm!=2 or g!=1 or ag!=(1 if (p-36)%4==0 else 0):raise ValueError("group fixture")
        if r>=30 and gm==2:
            if meta.setdefault((n,p,r),val+extra+primitive+rankmeta+recon+compact)!=val+extra+primitive+rankmeta+recon+compact:raise ValueError("unstable group")
            raw[n,p,r][i]=v;continue
        if r<29 and (ref or full or hash_reads):raise ValueError("legacy refinement")
        if r>=29 and not (0<=ref<=8 and 0<=full<=2 and full<=ref and 0<=hash_reads<=2*n*(n+22)):raise ValueError("refinement budget")
        if r>=29 and sm!=1 and (ref or full or hash_reads):raise ValueError("unexpected refinement")
        if r<24:
            if val!=(0,)*14:raise ValueError("control accounting")
        else:
            if not (1<=a<=n and 1<=b<=n and 0<=isa<=12 and 0<=mode<=2 and 0<=checks<=16*n*n and 0<=probes<=16*n+2048 and 0<=ex<=2):raise ValueError("axis")
            if r<27:
                if active or sm or reads or c!=a*n*b or isa==0:raise ValueError("legacy")
                if r==24 and (mode or checks or probes or ex or isa==12):raise ValueError("v174")
                if r>=25 and mode in (0,1) and (a,b)!=(n,n):raise ValueError("identity")
            else:
                if not (0<=active<=n and 0<=sm<=4 and 0<=reads<=2*n*n and c==a*active*b):raise ValueError("support")
                if sm==0 and (r not in (28,29,30,31,32,33,34,35,36,37,38,39) or n**3>32768 or active!=n or reads or (a,b)!=(n,n)):raise ValueError("small")
                if sm==1 and (active!=n or not reads):raise ValueError("full support")
                if sm>=2 and ((a,b)!=(n,n) or mode or checks or probes or ex or not reads):raise ValueError("reduced axis")
                if sm==2 and (active or c or isa):raise ValueError("zero")
                if sm==3 and (active!=1 or isa):raise ValueError("singleton")
                if sm==4 and not 1<active<n:raise ValueError("partial")
                if sm>=2 and r in (28,29,30,31,32,33,34,35,36,37,39) and active*8>n*7:raise ValueError("admission")
                if r in (28,29,30,31,32,33,34,35,36,37,39) and n**3<=32768 and sm!=0:raise ValueError("small admission")
                if 20<=p<28 and r==27:
                    exact=(0,1,sum(k%4!=0 and k%3!=0 for k in range(n)),n-1)[(p-20)%4]
                    if active!=exact:raise ValueError("fixture support")
            if meta.setdefault((n,p,r),val+extra+primitive+rankmeta+recon+compact)!=val+extra+primitive+rankmeta+recon+compact:raise ValueError("unstable accounting")
        raw[n,p,r][i]=v
    if not marker or set(raw)!={(n,p,r) for n,p in profiles for r in range(40)} or any(len(v)!=9 for v in raw.values()):raise ValueError("coverage")
    out=[]
    for n,p in sorted(profiles):
        v=[statistics.median(raw[n,p,r].values()) for r in range(40)]
        out.append(dict(n=n,profile=p,median_ns=v,accounting=meta[n,p,39],v182=v[37]/v[39],v178=v[29]/v[39],matched=v[38]/v[39],external=min(v[21:24])/v[39],strongest=min(v[:39])/v[39],winner=min(range(39),key=v.__getitem__)))
    return dict(samples=sum(map(len,raw.values())),profiles=out)
if __name__=="__main__":
    with open(sys.argv[1],newline="") as f:print(json.dumps(audit(f),allow_nan=False))
