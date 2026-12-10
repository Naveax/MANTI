import unittest
from audit import audit,PROFILES,ROUTES
def fixture():
    lines=["n,kind,profile,route,rep,us,native,gmp,reduced,wide_reduced,gmp_word_reduced\n"]
    for kind in range(3):lines.append("OPS,"+str(kind)+",1,1,1,1,1,1,0,0,1,1,1,1\n")
    for n,k,p in sorted(PROFILES):
        for r in sorted(ROUTES):
            for i in range(9):
                native=n if r in (10,11,12) else 0
                reduced=n if r==11 else 0
                wide=n if r==12 else 0
                lines.append(f"{n},{k},{p},{r},{i},100,{native},0,{reduced},{wide},0\n")
    return lines+["ALL_PARITY_PASS\n"]
class AuditTests(unittest.TestCase):
    def test_complete(self):
        x=audit(fixture());self.assertEqual(x["samples"],4536);self.assertEqual(len(x["results"]),36)
    def test_bad(self):
        original=fixture()
        for change in ("missing","duplicate","zero","nan","account","after"):
            a=original.copy()
            if change=="missing":del a[4]
            elif change=="duplicate":a.insert(5,a[4])
            elif change=="zero":a[4]=a[4].replace(",100,",",0,")
            elif change=="nan":a[4]=a[4].replace(",100,",",nan,")
            elif change=="account":a[4]=a[4].rstrip().rsplit(",",1)[0]+",1\n"
            elif change=="after":a.append(a[4])
            with self.subTest(change=change),self.assertRaises(ValueError):audit(a)
if __name__=="__main__":unittest.main()
