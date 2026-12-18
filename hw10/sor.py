"""Run with python sor.py (numpy, numba, matplotlib)."""
import csv
from pathlib import Path
import numpy as np
from numba import njit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
TOL, LIMIT = 1e-6, 10000


@njit
def solve(n, m, w, tol=TOL, limit=LIMIT):
    u = np.zeros((n+2, n+2))
    s = np.zeros_like(u)
    s[(n+1)//2, (n+1)//2] = 1
    a = 4 + m*m
    history = np.empty(limit)
    for k in range(limit):
        for i in range(1, n+1):
            for j in range(1, n+1):
                gs = (s[i,j]+u[i-1,j]+u[i+1,j]+u[i,j-1]+u[i,j+1])/a
                u[i,j] += w*(gs-u[i,j])
        # Residual must use the completed sweep, not local update differences.
        peak = 0.0
        for i in range(1, n+1):
            for j in range(1, n+1):
                r = s[i,j]-a*u[i,j]+u[i-1,j]+u[i+1,j]+u[i,j-1]+u[i,j+1]
                peak = max(peak, abs(r))
        history[k] = peak
        if peak < tol:
            return u, history[:k+1].copy()
    raise RuntimeError('在最大迭代次数内未收敛')


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / (name+'.png'), dpi=180)
    plt.close(fig)


def check():
    for n in (7, 31):
        u, h = solve(n, 0.5, 1.5)
        sym = max(np.max(abs(u-v)) for v in (u.T, u[::-1], u[:,::-1]))
        print(n, len(h), h[-1], sym, u.max(), np.unravel_index(u.argmax(), u.shape))
        if n == 7:
            eye = np.eye(n)
            t = 2*eye-np.eye(n,k=1)-np.eye(n,k=-1)
            a = np.kron(t,eye)+np.kron(eye,t)+0.25*np.eye(n*n)
            b = np.zeros(n*n)
            b[n*n//2] = 1
            ref = np.linalg.solve(a,b)
            x = u[1:-1,1:-1].ravel()
            print('error', max(abs(x-ref)))
            assert np.isclose(max(abs(b-a@x)), h[-1], atol=1e-14)
            assert max(abs(x-ref)) <= h[-1]/0.25
    fig, (ax, bx) = plt.subplots(1,2,figsize=(9,3.7))
    im = ax.imshow(u.T, origin='lower', cmap='inferno')
    fig.colorbar(im, ax=ax, label='u')
    ax.set(xlabel='i', ylabel='j', title='Point source (N=31, m=0.5)')
    bx.plot(u[:,16], '.-')
    bx.set(xlabel='i', ylabel='u(i, 16)', title='Horizontal profile')
    save(fig,'field')


def main():
    check()
    profile, ax = plt.subplots(figsize=(7,3.5))
    scan, axes = plt.subplots(2,3,figsize=(10,5.3))
    residual, rx = plt.subplots(figsize=(7,3.6))
    rows = []
    for col, m in enumerate((0.2, 0.5, 1.0)):
        u, _ = solve(63,m,1.5)
        p = u[:,32]/u[32,32]
        ax.plot(np.arange(-32,33), p, '.-', label=f'm={m}')
        print(m, 'range', np.flatnonzero(p[32:] < np.exp(-1))[0], p[32:36])
        rho = 4*np.cos(np.pi/64)/(4+m*m)
        theory = 2/(1+np.sqrt(1-rho*rho))
        print('theory', theory)
        grid = list(range(100,191,10))+[195]
        for stage, panel in zip(('coarse','fine'), axes[:,col]):
            counts = []
            for w in grid:
                _, h = solve(63,m,w/100)
                counts.append(len(h))
                rows.append((m,stage,w/100,len(h),h[-1]))
                if m == 0.5 and stage == 'coarse' and w in (100,150,180,195):
                    rx.plot(np.arange(1,len(h)+1),np.log10(h),label=fr'$\omega={w/100:g}$')
            best = grid[np.argmin(counts)]
            print(stage,grid[0],counts,'best',[w for w,k in zip(grid,counts) if k==min(counts)])
            panel.plot(np.array(grid)/100,counts,'.-')
            panel.axvline(theory, color='tomato', ls='--')
            panel.set_title(f'm={m} ({stage})')
            panel.set(xlabel=r'$\omega$',ylabel='Sweeps')
            grid = list(range(max(100,best-10),min(195,best+10)+1))
    with (OUT/'scan.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['m','stage','omega','sweeps','residual'])
        writer.writerows(rows)
    ax.axhline(np.exp(-1),ls=':',color='gray',label=r'$e^{-1}$')
    ax.set(xlabel='i - 32',ylabel='u(i, 32) / u(32, 32)')
    ax.legend()
    rx.axhline(-6,ls=':',color='gray')
    rx.set(xlabel='Sweeps',ylabel=r'$\log_{10}\|r\|_\infty$',title='N=63, m=0.5')
    rx.legend()
    for fig,name in ((profile,'profiles'),(scan,'scan'),(residual,'residual')):
        save(fig,name)


if __name__ == '__main__':
    main()
