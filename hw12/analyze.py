from pathlib import Path
from itertools import combinations
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from scipy.optimize import curve_fit

os.chdir(Path(__file__).resolve().parent)
L=np.array([10,20,40,80])
pairs=list(combinations(range(4),2))
x=1/L[[i for i,j in pairs]]**2
files=sorted(Path('raw').glob('*.csv.gz'))
assert len(files)==618
keys=[]; blocks=[]
for f in files:
    l,t,h,s=map(int,f.name.split('.')[0].split('_'))
    keys.append((h/100,l,t/100,s//10000000))
    a=np.loadtxt(f,delimiter=',',skiprows=1)
    assert a.shape==(12000,6) and np.allclose(a[:,3],a[:,0]**4) and np.allclose(a[:,5],a[:,4]**2)
    blocks.append(a.reshape(12,1000,6).mean(1))
idx=sorted(range(len(keys)),key=keys.__getitem__)
b=np.array(blocks)[idx].reshape(-1,3,12,6)
h,l,t,r=np.array(keys)[idx][::3].T
T=np.unique(t[h==0]); F=np.unique(t[h>0]); H=np.unique(h[h>0]); n=l*l
mask=h==0

def obs(a):
    M,A,B,D,E,G=a.T
    return np.array([M/n,A/n,1-D/(3*B**2),(B-A*A)/(n*t),(G-E*E)/(n*t*t)])
mean=obs(b.mean((1,2)))
se=np.std([obs(z.mean(1)) for z in b.transpose(1,0,2,3)],0,ddof=1)/np.sqrt(3)
diff=np.diff(b[:,:,:,1].reshape(len(l),3,2,6).mean(3),axis=2).squeeze()/n[:,None]
table=dict(L=l,T=t,H=h,half_diff=diff.mean(1),half_se=diff.std(1,ddof=1)/np.sqrt(3))
for name,v,w in zip(['signed','m','U','chi','C'],mean,se): table[name]=v; table[name+'_se']=w
pd.DataFrame(table).to_csv('summary.csv',index=False)
for sel in [mask,~mask]: print('half median,max,mean',np.median(abs(diff[sel].mean(1))),max(abs(diff[sel].mean(1))),diff[sel].mean())

def peak(y,width):
    k=y.argmax(); ok=abs(T-T[k])<=width+1e-6
    if ok.sum()<3: ok=np.abs(np.arange(len(T))-k)<=1
    a,c,d=np.polyfit(T[ok]-T[k],y[ok],2)
    z=-c/(2*a)
    if a>=0 or abs(z)>width: return T[k],y[k]
    return T[k]+z,d+c*z+a*z*z

def fit(m,chi,tc,lo=.02,hi=.10):
    u=(T-tc)/tc
    def slope(y,v):
        ok=(lo<=v)&(v<=hi)
        return np.polyfit(np.log(v[ok]),np.log(y[ok]),1)
    return slope(m,-u),slope(chi,u)

def scatter(field,tc,beta,delta):
    u=(F-tc)/tc
    X=np.log(H[:,None]/abs(u)**(beta*delta)); Y=field/abs(u)**beta
    errors=[]
    for side in [u<0,u>0]:
        xx=X[:,side]; yy=Y[:,side]
        grid=np.linspace(xx.min(1).max(),xx.max(1).min(),50)
        vals=np.array([np.interp(grid,np.sort(a),v[a.argsort()]) for a,v in zip(xx,yy)])
        errors.extend(vals.std(0)/vals.mean(0))
    return np.mean(errors)

def calculate(data,scale=1):
    _,m,U,chi,C=data[:,mask].reshape(5,4,-1)
    crosses=[]; levels=[]
    for i,j in pairs:
        d=U[i]-U[j]
        cand=np.where((d[:-1]<=0)&(d[1:]>0)&(T[:-1]>=2.2)&(T[:-1]<2.35))[0]
        k=min(cand,key=lambda k:abs(U[i,k]-.611))
        z=T[k]-.01*d[k]/(d[k+1]-d[k]); crosses.append(z); levels.append(np.interp(z,T,U[i]))
    tc=np.polyfit(x,crosses,1)[1]
    cp,cm=np.array([peak(y,w*scale) for y,w in zip(C,[.10,.05,.03,.02])]).T
    xm=np.array([peak(y,w*scale)[1] for y,w in zip(chi,[.10,.05,.03,.02])])
    mc=np.array([np.interp(tc,T,y) for y in m])
    (beta,_),(g,_)=fit(m[-1],chi[-1],tc)
    def shift(size,a,p): return a*size**(-p)
    inv=curve_fit(shift,L,cp-tc,p0=(.8,1),bounds=([0,.1],[100,3]))[0][1]
    gr=np.polyfit(np.log(L),np.log(xm),1)[0]; br=-np.polyfit(np.log(L),np.log(mc),1)[0]
    field=data[0,~mask].reshape(5,-1)
    return dict(cross=crosses,U=levels,Tc=tc,Ctemp=cp,Cmax=cm,Xmax=xm,mc=mc,beta=beta,gamma=-g,Clog=np.polyfit(np.log(L),cm,1)[0],gr=gr,br=br,inv=inv,nu=[-g/gr,beta/br,1/inv],collapse=[scatter(field,tc,*p) for p in [(.125,15),(.5,3)]])

v=calculate(mean)
rng=np.random.default_rng(1208)
boot=[]
for i in range(400):
    weights=rng.multinomial(36,np.ones(36)/36,len(l))
    boot.append(calculate(obs(np.einsum('ij,ijk->ik',weights,b.reshape(len(l),36,6))/36)))
err={k:np.std([a[k] for a in boot],axis=0,ddof=1) for k in v}
np.set_printoptions(precision=6)
for k in v: print(k,v[k],'+-',err[k])
tc=v['Tc']; _,m,U,chi,C=mean[:,mask].reshape(5,4,-1)
for dt,lo,hi in [(0,.02,.1),(-.002,.02,.1),(.002,.02,.1),(0,.03,.12)]: print('window',dt,lo,hi,fit(m[-1],chi[-1],tc+dt,lo,hi))
for z in [0,1]: print('half',calculate(obs(b[:,:,6*z:6*z+6].mean((1,2))))['Tc'])
print('peak sensitivity',calculate(mean,1.5)['nu'])
print('omit L10',np.polyfit(x[3:],v['cross'][3:],1)[1])

def save(name):
    plt.tight_layout(); plt.savefig(name+'.png',dpi=170); plt.close()
fig,axes=plt.subplots(2,2,figsize=(10,7))
for ax,y,e,label in zip(axes.flat,[m,U,chi,C],se[1:,mask].reshape(4,4,-1),['<|m|>','Binder U','susceptibility','C/N']):
    for size,row,s in zip(L,y,e): ax.errorbar(T,row,s,fmt='.-',lw=1,label=str(size))
    ax.axvline(tc,color='gray',ls=':'); ax.set(xlabel='T',ylabel=label)
axes[0,0].legend(title='L'); axes[0,1].set(xlim=(2.21,2.33),ylim=(.35,.69))
save('scan')
fig,axes=plt.subplots(2,2,figsize=(10,7))
for ax,key,label in zip(axes.flat,['cross','Cmax','Xmax','mc'],['Binder crossing','peak C/N','ln peak susceptibility','ln m(Tc)']):
    y=np.array(v[key]); e=err[key]; xx=x if key=='cross' else np.log(L)
    if key in ['Xmax','mc']: e=e/y; y=np.log(y)
    if key=='cross':
        for k,(i,j) in enumerate(pairs): ax.errorbar(xx[k],y[k],e[k],fmt='o',label=f'{L[i]}:{L[j]}')
        ax.legend(fontsize=7,ncol=2)
    else: ax.errorbar(xx,y,e,fmt='o')
    grid=np.linspace(0 if key=='cross' else min(xx),max(xx)); ax.plot(grid,np.polyval(np.polyfit(xx,y,1),grid),'k--'); ax.set(xlabel='1/Lmin²' if key=='cross' else 'ln L',ylabel=label)
save('scaling')
fig,axes=plt.subplots(1,3,figsize=(12,4))
for ax,u,y,e,p,label in zip(axes,[(tc-T)/tc,(T-tc)/tc],[m[-1],chi[-1]],se[[1,3]][:,mask].reshape(2,4,-1)[:,-1],fit(m[-1],chi[-1],tc),['ln m','ln susceptibility']):
    ok=u>0; ax.errorbar(np.log(u[ok]),np.log(y[ok]),e[ok]/y[ok],fmt='.')
    grid=np.log([.02,.10]); ax.plot(grid,np.polyval(p,grid),'r-'); ax.set(xlabel='ln |t|',ylabel=label)
ax=axes[2]; ax.errorbar(L,v['Ctemp'],err['Ctemp'],fmt='o'); grid=np.arange(10,81); w=L.astype(float)**(-v['inv']); ax.plot(grid,tc+grid**(-v['inv'])*np.dot(w,v['Ctemp']-tc)/np.dot(w,w)); ax.axhline(tc,ls=':'); ax.set(xlabel='L',ylabel='T(C peak)')
save('powers')
fig,axes=plt.subplots(1,2,figsize=(10,4))
for ax,(beta,delta),title in zip(axes,[(.125,15),(.5,3)],['Ising','Mean field']):
    u=(F-tc)/tc
    for j,a in enumerate(H):
        for side,marker in [(u<0,'o'),(u>0,'^')]:
            w=abs(u[side]); ax.errorbar(a/w**(beta*delta),mean[0,~mask].reshape(5,-1)[j,side]/w**beta,se[0,~mask].reshape(5,-1)[j,side]/w**beta,fmt=marker,ms=4,color=f'C{j}',label=str(a) if marker=='o' else None)
    ax.set(xscale='log',yscale='log',title=title,xlabel=r'$h/|t|^{\beta\delta}$',ylabel=r'$m/|t|^\beta$'); ax.legend(title='H',fontsize=7)
save('collapse')
