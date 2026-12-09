import unittest
from audit import audit,ROUTES,BASE,PROFILES,admitted
def fixture():
    lines=[]
    for p in PROFILES:
        prefix=",".join(map(str,p))
        for f in ("staged","gated"):
            if f=="gated" and not admitted(p):
                lines.append(f"DECISION,{prefix},{f},{BASE},{BASE},0,100,0")
                continue
            for phase in ("train","validation"):
                for r in ROUTES if phase=="train" else ():
                    for i in range(3):lines.append(f"RAW,{prefix},{f},{phase},{r},{i},10,20,30")
            lines.append(f"DECISION,{prefix},{f},{BASE},{BASE},0,100,30")
        for r in ROUTES:
            for i in range(5):lines.append(f"RAW,{prefix},blind,blind,{r},{i},10,20,30")
    return lines+["ALL_PARITY_PASS"]
class Test(unittest.TestCase):
    def test_complete(self):
        a=audit(fixture());self.assertEqual(a["profiles"],24);self.assertEqual(a["samples"],2280)
    def test_reject(self):
        f=fixture()
        for x in (f[:-1],f[1:],f[:1]+f):
            with self.assertRaises(ValueError):audit(x)
        bad=f.copy();i=next(i for i,x in enumerate(bad) if x.startswith("DECISION,"));bad[i]=bad[i][:-2]+"59"
        with self.assertRaises(ValueError):audit(bad)
if __name__=="__main__":unittest.main()
