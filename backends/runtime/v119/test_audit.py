import unittest
from audit import audit, ROUTES, PROFILES, PHASES, BASE
def fixture():
    rows=[]
    for n,s,d in PROFILES:
        p=f"{n},{s},{d}"
        for phase in PHASES:
            if phase=="blind":rows.append(f"DECISION,{p},{BASE},{BASE},{BASE},0,0,1000")
            for r in ROUTES:
                for i in range(PHASES[phase]):rows.append(f"RAW,{p},{phase},{r},{i},10,20,30")
    return rows+["ALL_PARITY_PASS"]
class AuditTest(unittest.TestCase):
    def test_complete(self):
        a=audit(fixture());self.assertEqual(a["samples"],1980);self.assertEqual(a["profiles"],18)
    def test_invalid(self):
        f=fixture()
        wrong=f.copy();i=next(i for i,x in enumerate(wrong) if x.startswith("DECISION,"));wrong[i]=wrong[i].replace(",0,0,1000",",1,0,1000")
        for rows in (f[:-1],f[1:],f[:1]+f,wrong):
            with self.assertRaises(ValueError):audit(rows)
if __name__=="__main__":unittest.main()
