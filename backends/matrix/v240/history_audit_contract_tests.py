import csv,io,itertools,unittest
from history_structured_audit import audit,domain,CALLS,repeats
class Schema(unittest.TestCase):
    def sample(self,kind,versions):
        names,fixtures,marker=domain(kind)
        rows=[[*names,"route","calls","rep","ns","prep_ns","isa","bytes_right","bytes_workspace"]]
        for fix in sorted(fixtures):
            for r,c in itertools.product(range(len(versions)),CALLS):
                for k in repeats(c):rows.append([*fix,r,c,k,100*(r+1),0,85,8,16])
        return rows+[[marker]]
    def runaudit(self,rows,kind,versions):
        f=io.StringIO();csv.writer(f).writerows(rows);f.seek(0)
        return audit(f,kind,versions)
    def test_complete(self):
        for kind in ("sparse","group","signed"):
            v=(240,237,236,235,238,239);rows=self.sample(kind,v);a=self.runaudit(rows,kind,v)
            self.assertEqual(a["route_versions"],list(v))
            self.assertEqual(a["samples"],len(rows)-2)
            for p in a["profiles"]:
                self.assertEqual(p["median_ns"],{"240":100,"237":200,"236":300,"235":400,"238":500,"239":600})
                self.assertEqual(p["speedup_vs"],{"237":2,"236":3,"235":4,"238":5,"239":6})
                self.assertEqual(p["strongest_control_version"],237)
                self.assertEqual(p["speedup_vs_strongest"],2)
                self.assertEqual(set(p["prep_ns"]),{"240","237","236","235","238","239"})
    def test_denials(self):
        v=(240,237,236,235,238,239);r=self.sample("sparse",v)
        for rows in (r[:2]+r[3:],r[:2]+[r[1]]+r[2:],r[:-1],r+[r[1]],r[:1]+[[*r[1][:-5],-1,*r[1][-4:]]]+r[2:]):
            with self.assertRaises(ValueError):self.runaudit(rows,"sparse",v)
        for versions in ((237,237),(237,),("237",236)):
            with self.assertRaises(ValueError):self.runaudit(r,"sparse",versions)
if __name__=="__main__":unittest.main()
