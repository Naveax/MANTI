import csv,io,unittest
from extended_wrapper_audit import audit,HEADER,FIXTURES,CALLS,reps
class Contract(unittest.TestCase):
    def rows(self,kind):
        result=[HEADER.copy()]
        for f in sorted(FIXTURES):
            for route in range(3):
                selected=int(f[3]>=8 and route!=1)
                isa=(119 if kind=="fast" and route==2 else 113) if selected else 67
                for c in CALLS:
                    for i in reps(c):
                        result.append([*f,route,c,i,100+100*route,0,isa,64,128,selected,123])
        return result+[["ALL_WRAPPER_PARITY_PASS"]]
    def check(self,rows,kind):
        f=io.StringIO();csv.writer(f).writerows(rows);f.seek(0);return audit(f,kind)
    def test_complete(self):
        for kind in ("full","fast"):
            a=self.check(self.rows(kind),kind)
            self.assertEqual(a["samples"],3528)
            self.assertEqual(a["preflight_expected"],10752)
            self.assertEqual(a["summary"]["0_selected_v239"]["profiles"],8)
            self.assertEqual(a["summary"]["0_fallback_v239"]["profiles"],48)
    def test_denials(self):
        for kind in ("full","fast"):
            r=self.rows(kind)
            for rows in (r[:2]+r[3:],r[:2]+[r[1]]+r[2:],r[:-1],r+[r[1]]):
                with self.assertRaises(ValueError):self.check(rows,kind)
            for col,val in ((8,-1),(9,999),(10,119),(13,1),(14,456)):
                broken=[x.copy() for x in r];broken[1][col]=val
                with self.assertRaises(ValueError):self.check(broken,kind)
if __name__=="__main__":unittest.main()
