import numpy as np
from numba import njit

W = 48
sizes = (1000, 3000, 10000)
conditions = [(p, d) for p in (1., .1) for d in (0., .3)]
steps = np.array([(1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,-1), (0,0,1)])


@njit
def grow(n, seed, plane, p, delta):
    np.random.seed(seed)
    width = W if plane else 321
    origin = 0 if plane else width // 2
    # 0: free, 1: free with occupied neighbour, 2: occupied
    grid = np.zeros((width, width, 321), np.uint8)
    points = np.zeros((n, 3), np.int32)
    if plane:
        grid[:, :, 0] = 2
        grid[:, :, 1] = 1
    extent = 0.
    counts = np.zeros(6, np.int64)
    for i in range(n):
        x = y = z = origin
        stuck = not plane and i == 0
        while not stuck:
            if plane:
                x, y, z = np.random.randint(W), np.random.randint(W), int(extent)+5
                assert z+20 < 321
            else:
                radius = extent + 5
                assert 2*radius+2 < origin
                a = np.random.random()*2*np.pi
                u = 2*np.random.random()-1
                b = radius*np.sqrt(1-u*u)
                x = origin+round(b*np.cos(a))
                y = origin+round(b*np.sin(a))
                z = origin+round(radius*u)
            while True:
                t = np.random.random()*6
                k = int(t) if t < 4 else (4 if t < 5+delta else 5)
                counts[k] += 1
                X, Y, Z = x+steps[k,0], y+steps[k,1], z+steps[k,2]
                if plane:
                    X, Y = X % W, Y % W
                    if Z > extent+25:
                        break
                elif (X-origin)**2+(Y-origin)**2+(Z-origin)**2 > 4*(extent+5)**2:
                    break
                state = grid[X,Y,Z]
                if state == 2:
                    continue
                x, y, z = X, Y, Z
                if state == 1 and (p == 1 or np.random.random() < p):
                    stuck = True
                    break
        grid[x,y,z] = 2
        for k in range(6):
            X, Y, Z = (x+steps[k,0]) % width, (y+steps[k,1]) % width, z+steps[k,2]
            if grid[X,Y,Z] == 0:
                grid[X,Y,Z] = 1
        points[i] = (x-origin, y-origin, z-origin)
        extent = max(extent, float(z) if plane else np.sqrt(np.sum(points[i]**2)))
    return points, counts


@njit
def sand(J, dx=.02, L=32.):
    # D = c0 = 1; half cell at x=0 with prescribed outward flux
    dt = .45*dx**2
    c = np.ones(round(L/dx)+1)
    new = c.copy()
    for i in range(int(30/dt)):
        new[0] = c[0]+.9*(c[1]-c[0]-J*dx)
        if new[0] <= 0:
            return dt*(i+c[0]/(c[0]-new[0]))
        for j in range(1, len(c)-1):
            new[j] = c[j]+.45*(c[j-1]-2*c[j]+c[j+1])
        c, new = new, c
    raise ValueError('No depletion before t=30')


if __name__ == '__main__':
    data = {}
    for i, n in enumerate(sizes):
        data[f'N{n}'] = np.stack([grow(n, 100*i+s, False, 1., 0.)[0] for s in range(1, 4)])
        print(n, flush=True)
    for i, (p, d) in enumerate(conditions):
        runs = [grow(15000, 300+100*i+s, True, p, d) for s in range(1, 4)]
        data[f'P{i}'], data[f'C{i}'] = map(np.stack, zip(*runs))
        print(p, d, flush=True)
    data['sand'] = np.array([[J, sand(J), sand(J,.04), np.pi/(4*J**2)] for J in (.2,.4,.8,1.6)])
    np.savez_compressed('runs.npz', **data)
