"""Equal-mass Newtonian triples. Run with python three_body.py."""
from pathlib import Path
import csv
import numpy as np
from numba import njit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / 'results'
PAIRS = [(0, 1), (0, 2), (1, 2)]


def initial_states():
    a = 1 / np.sqrt(3)
    r = np.array([[a, 0], [-a/2, .5], [-a/2, -.5]])
    yield 'A', np.column_stack((r, np.sqrt(3)*r[:, ::-1]*[-1, 1]))
    yield 'B', np.array([[.97000436, -.24308753, .46620369, .43236573],
                         [-.97000436, .24308753, .46620369, .43236573],
                         [0, 0, -.93240738, -.86473146]])
    # Inner separation 1; outer separation 5 from binary centre.
    w = np.sqrt(3/5) / 3
    for name, sign in [('C', 1), ('D', -1)]:
        u = sign / np.sqrt(2)
        yield name, np.array([[-5/3-.5, 0, 0, -w-u], [-5/3+.5, 0, 0, -w+u],
                              [10/3, 0, 0, 2*w]])


@njit
def rhs(y):
    f = np.zeros_like(y)
    f[:, :2] = y[:, 2:]
    for i in range(3):
        for j in range(i+1, 3):
            x, z = y[j, 0]-y[i, 0], y[j, 1]-y[i, 1]
            g = (x*x+z*z)**(-1.5)
            f[i, 2] += x*g
            f[j, 2] -= x*g
            f[i, 3] += z*g
            f[j, 3] -= z*g
    return f


@njit
def solve(y, h, steps):
    history = np.empty((steps+1, 3, 4))
    for n in range(steps+1):
        history[n] = y
        for i in range(3):
            for j in range(i+1, 3):
                if np.sum((y[i, :2]-y[j, :2])**2) < .05**2:
                    return history[:n+1], True
        if n == steps:
            break
        k1 = rhs(y)
        k2 = rhs(y+h*k1/2)
        k3 = rhs(y+h*k2/2)
        k4 = rhs(y+h*k3)
        y = y+h*(k1+2*k2+2*k3+k4)/6
    return history, False


def simulate(y, h):
    hist, stop = solve(y, h, round(50/h))
    t = np.arange(len(hist))*h
    r = hist[:, :, :2]
    d = np.column_stack([np.linalg.norm(r[:, i]-r[:, j], axis=1) for i, j in PAIRS])
    energy = .5*np.sum(hist[:, :, 2:]**2, axis=(1, 2)) - (1/d).sum(axis=1)
    err = abs((energy-energy[0])/energy[0])
    return t, r, d, energy, err, stop


def difference(a, b):
    n = min(len(a), len(b))
    return abs(a[:n]-b[:n]).max()


def main():
    OUT.mkdir(exist_ok=True)
    rows = []
    for name, y in initial_states():
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained', width_ratios=[1, 2])
        for p in (0, 1):
            z = y.copy()
            if p:
                z[0, 2] += 1e-4
                z[:, 2:] -= z[:, 2:].mean(axis=0)
            t, r, d, e, err, stop = simulate(z, .001)
            if not p:
                base = d
            tag = name + ('_pert' if p else '')
            rows.append([tag, t[-1], stop, d.min(), d.max(), err.max(), difference(base, d)])
            np.savetxt(OUT/f'{tag}.csv.gz', np.column_stack((t, r.reshape(len(t), 6), d, e)),
                       delimiter=',', header='t,x1,y1,x2,y2,x3,y3,d12,d13,d23,E', comments='', fmt='%.15g')
            ax, dist = axes[p]
            for i, pair in enumerate(['12', '13', '23']):
                ax.plot(*r[:, i].T, lw=1, ls=['-', '--', ':'][i], label=str(i+1))
                ax.scatter(*r[0, i], color=f'C{i}', s=18)
                dist.plot(t, d[:, i], lw=1, label='d'+pair)
            ax.set_aspect('equal', adjustable='datalim')
            ax.set(title=tag, xlabel='x', ylabel='y')
            dist.set(xlabel='t', ylabel='distance', xlim=(0, 50), title=f'{tag}: end t={t[-1]:.3f}')
            dist.axhline(.05, color='gray', ls=':')
            for panel in (ax, dist):
                panel.legend(ncol=3, fontsize=8, loc='upper right')
        fig.savefig(OUT/f'{name}.png', dpi=160)
        plt.close(fig)
        if name == 'B':
            for h in (.002, .001, .0005):
                _, _, ds, _, errors, stopped = simulate(y, h)
                assert not stopped
                print(h, ds.min(), ds.max(), errors.max(), difference(base, ds[::2]) if h < .001 else difference(base[::round(h/.001)], ds))
    with (OUT/'summary.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['case', 'end', 'stop', 'min_d', 'max_d', 'max_relative_energy_error', 'max_distance_change'])
        writer.writerows(rows)


if __name__ == '__main__':
    main()
