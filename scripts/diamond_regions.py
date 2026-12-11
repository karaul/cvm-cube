"""Moebius (counting) numbers of the adamantane-cage CVM on the diamond lattice,
from the closure of cage intersections on a periodic box."""
import numpy as np, itertools
from collections import defaultdict
L=3
A=[(0,0,0),(2,2,0),(2,0,2),(0,2,2)]  # units of a/4
B=[(1,1,1),(3,3,1),(3,1,3),(1,3,3)]
sites=[]
for i,j,k in itertools.product(range(L),repeat=3):
    for b in A+B: sites.append(((b[0]+4*i)%(4*L),(b[1]+4*j)%(4*L),(b[2]+4*k)%(4*L)))
idx={s:n for n,s in enumerate(sites)}
N=len(sites); M=4*L
def d2(p,q):
    d=[min((p[t]-q[t])%M,(q[t]-p[t])%M) for t in range(3)]
    return sum(x*x for x in d)
centers=[]
for i,j,k in itertools.product(range(L),repeat=3):
    for c in [(2,2,2),(0,0,2),(0,2,0),(2,0,0)]:  # (1/2,1/2,1/2)+fcc
        centers.append(((c[0]+4*i)%M,(c[1]+4*j)%M,(c[2]+4*k)%M))
    for c in [(3,3,3),(1,1,3),(1,3,1),(3,1,1)]:
        centers.append(((c[0]+4*i)%M,(c[1]+4*j)%M,(c[2]+4*k)%M))
cages=[]
for c in centers:
    cg=frozenset(idx[s] for s in sites if d2(s,c)<=4)
    cages.append(cg)
print('sites',N,'cages',len(cages),'sizes',set(len(c) for c in cages))
# closure
regions=set(cages)
frontier=set(cages)
while True:
    new=set()
    R=list(regions)
    for a,b in itertools.combinations(R,2):
        x=a&b
        if x and x not in regions: new.add(x)
    if not new: break
    regions|=new
print('regions',len(regions))
# counting numbers
R=sorted(regions,key=len,reverse=True)
c={}
for r in R:
    c[r]=1-sum(c[s] for s in R if len(s)>len(r) and r<s)
def key(r):
    pts=[sites[i] for i in r]
    ds=sorted(d2(p,q) for p,q in itertools.combinations(pts,2))
    nb=sum(1 for v in ds if v==3)
    return (len(r),nb,tuple(ds))
tot=defaultdict(lambda:[0,0])
for r in R:
    k=key(r); tot[k][0]+=1; tot[k][1]+=c[r]
for k,(n,cs) in sorted(tot.items(),reverse=True):
    print('size',k[0],'bonds',k[1],'count/site',n/N,'c per region',cs/n if n else 0,'sum c/site',cs/N, k[2][:8])
