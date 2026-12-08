from fractions import Fraction as F
lines=open('test46.log').read().splitlines()[1:]
checks=0
for line in lines:
    v=list(map(F,line.split()));p=v[:21];want=v[21:];z=[F(0)]*21
    for i in range(7):
        for j in range(i+1,7):
            d=[p[3*i+k]-p[3*j+k] for k in range(3)];s=sum(t*t for t in d)
            if s<F(49,9):
                for k in range(3):
                    f=F(3,5)*(F(49,9)-s)*d[k];z[3*i+k]+=f;z[3*j+k]-=f
    assert z==want;checks+=len(z)
print(f'Python Fraction: {len(lines)} scenes, {checks} coordinates PASS')
