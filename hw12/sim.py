from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import gzip
import numpy as np
from numba import njit

@njit(nogil=True,cache=True)
def run(L,T,H,seed,steps=12000):
    np.random.seed(seed)
    n=L*L
    s=np.ones(n,np.int32)
    nb=np.empty((n,4),np.int32)
    for i in range(n):
        nb[i,0]=(i+L)%n
        nb[i,1]=(i-L)%n
        nb[i,2]=i-i%L+(i+1)%L
        nb[i,3]=i-i%L+(i-1)%L
    p=np.empty((2,9))
    for a in (-1,1):
        for b in range(-4,5): p[(a+1)//2,b+4]=np.exp(-2*a*(b+H)/T)
    q=1-np.exp(-2/T)
    stack=np.empty(n,np.int32)
    m,e=n,-2*n
    out=np.empty((steps,2))
    for k in range(-3000,steps):
        for i in range(n):
            a=s[i]
            b=s[nb[i,0]]+s[nb[i,1]]+s[nb[i,2]]+s[nb[i,3]]
            if np.random.random()<p[(a+1)//2,b+4]:
                m-=2*a
                e+=2*a*b
                s[i]=-a
        # Auxiliary Wolff update preserves the same zero-field Gibbs measure.
        if H==0 and k%5==0:
            i=np.random.randint(n)
            a=s[i]
            stack[0]=i
            top=1
            s[i]=-a
            while top:
                top-=1
                i=stack[top]
                m-=2*a
                for d in range(4):
                    j=nb[i,d]
                    if s[j]==a and np.random.random()<q:
                        s[j]=-a
                        stack[top]=j
                        top+=1
                # energy recomputed after cluster below
            e=0
            for i in range(n): e-=s[i]*(s[nb[i,0]]+s[nb[i,2]])
        if k>=0:
            out[k,0]=m
            out[k,1]=e-H*m
    return out

root=Path(__file__).resolve().parent/'raw'
def job(args):
    L,t,h,r=args
    seed=10000000*r+100000*L+10*t+h
    path=root/f'{L}_{t}_{h}_{seed}.csv.gz'
    if path.exists(): return
    m,e=run(L,t/100,h/100,seed).T
    with gzip.open(path.with_suffix('.tmp'),'wt',compresslevel=1) as f:
        np.savetxt(f,np.column_stack([m,abs(m),m*m,m**4,e,e*e]),fmt='%d,%d,%d,%d,%.2f,%.4f',header='M,absM,M2,M4,E,E2',comments='')
    path.with_suffix('.tmp').replace(path)

if __name__=='__main__':
    root.mkdir(exist_ok=True)
    grid=sorted(set(range(190,271,5))|set(range(220,236)))
    jobs=[(L,t,0,r) for L in (80,40,20,10) for t in grid for r in range(1,4)]
    jobs += [(20,t,h,r) for t in range(210,246,2) for h in range(1,6) for r in range(1,4)]
    with ThreadPoolExecutor(10) as pool: list(pool.map(job,jobs))
