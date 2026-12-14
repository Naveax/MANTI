import csv,io,unittest
from history_tiny_audit import audit,FIXTURES,CALLS,repeats,HEADER
class Contract(unittest.TestCase):
    def rows(self):
        return [HEADER]+[[*f,r,c,i,100+100*r,0,97 if r!=1 and f[1]==8 and f[2] else 66 if f[1]==4 else 67,64,128,123,1,1] for f in FIXTURES for r in (0,1,2) for c in CALLS for i in repeats(c)]+[["ALL_TINY_PARITY_PASS"]]
    def runaudit(self,rows):
        f=io.StringIO();csv.writer(f).writerows(rows);f.seek(0);return audit(f)
    def test_complete(self):
        a=self.runaudit(self.rows());self.assertEqual(a["samples"],6048);self.assertEqual(a["preflight_expected"],18432);self.assertEqual(a["summary"]["0_target"]["median"],2)
    def test_denials(self):
        r=self.rows()
        for rows in (r[:2]+r[3:],r[:2]+[r[1]]+r[2:],r[:-1],r+[r[1]]):
            with self.assertRaises(ValueError):self.runaudit(rows)
        for col,value in ((7,-1),(8,101),(9,97),(12,456),(13,0),(14,0)):
            broken=[x.copy() for x in r];broken[1][col]=value
            with self.assertRaises(ValueError):self.runaudit(broken)
if __name__=="__main__":unittest.main()
