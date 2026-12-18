import numpy as np
import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.backends.backend_pdf import PdfPages
from sim import sizes, conditions, W

mpl.rcParams.update({'font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','SimHei','DejaVu Sans'],
                     'axes.unicode_minus':False, 'font.size':10, 'pdf.fonttype':42})
a = np.load('runs.npz')
blue, red = '#145778', '#c34b24'
pdf = PdfPages('报告.pdf')


def page(i, title):
    f = Figure(figsize=(8.27,11.69))
    f.text(.09,.94,'计算物理   /   HW11     三维锂沉积的扩散限制生长',color=blue)
    f.text(.85,.94,f'0{i} / 04',color=blue)
    f.text(.09,.88,title,fontsize=19,weight='bold')
    return f


def text(y, s):
    s = s.replace('c₀', r'$c_0$').replace('≫', r'$\gg$')
    f.text(.09,y,s,va='top',linespacing=1.75,fontsize=10.5)


def table(y, headers, rows):
    ax = f.add_axes([.08,y,.84,.033*(len(rows)+1)])
    ax.axis('off')
    tab = ax.table(cellText=rows,colLabels=headers,cellLoc='center',bbox=[0,0,1,1])
    tab.auto_set_font_size(False)
    tab.set_fontsize(9)
    for (i,j),cell in tab.get_celld().items():
        cell.set_edgecolor('white')
        cell.set_facecolor(blue if not i else ('#e4eff4' if i%2 else '#f3f6f7'))
        if not i:
            cell.get_text().set_color('white')


def stat(x):
    return f'{np.mean(x):.3f} ± {np.std(x,ddof=1)/np.sqrt(len(x)):.3f}'


f = page(1,'点种子生长：质量随半径的标度')
text(.84,'''在原点放置种子（计入 N），取 p = 1。每次在半径为当前最大半径加 5 的球面上均匀
抽取方向，坐标取整。粒子等概率走向六近邻，超出释放半径的两倍则重新释放。所有
模拟都拒绝进入占据点；成功移至邻接空位后才尝试粘附，失败则从该空位继续走。''')
rows = []
for i,n in enumerate(sizes):
    ax = f.add_axes([.115+.29*i,.50,.215,.205])
    ds = []
    for j,x in enumerate(a[f'N{n}']):
        r = np.sort(np.linalg.norm(x,axis=1))
        t = np.arange(3,int(r[-1]/2)+1)
        m = r.searchsorted(t,'right')
        d,b = np.polyfit(np.log(t),np.log(m),1)
        ds.append(d)
        color = [blue,red,'#259477'][j]
        ax.loglog(t,m,'.',color=color,ms=4)
        ax.loglog(t,np.exp(b)*t**d,color=color,lw=1)
    ax.set(title=f'N = {n}',xlabel='r',ylabel='m(r)' if i==0 else '')
    ticks = [v for v in (3,5,10,15,25) if v <= t[-1]]
    ax.set_xticks(ticks, labels=list(map(str,ticks)))
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.grid(alpha=.2,which='both')
    rows.append([n,*[f'{d:.3f}' for d in ds],stat(ds)])
table(.285,['N','第 1 次','第 2 次','第 3 次','平均值 ± 标准误'],rows)
text(.25,'''图中每种颜色代表一次独立生长，点是以原点为球心的累计粒子数，线为双对数拟合。
各簇单独选取 3 ≤ r ≤ r_max / 2 的整数半径。下限减弱格点离散性，上限排除外层稀疏
枝尖和总质量饱和的影响。表中给出斜率，标准误为三次斜率的样本标准差除以 √3。

平均维数先升后降，约为 2.3，没有表现出随 N 单调变化的证据。最大簇的三次斜率较
接近，但这只反映种子间的波动；同一簇不同半径的累计质量相互关联。''')
pdf.savefig(f)

H = [np.maximum.accumulate(a[f'P{i}'][:,:,2],axis=1) for i in range(4)]

def curves(ax, indices, labels):
    for i,label,color in zip(indices,labels,[blue,red]):
        h = H[i]
        x = np.arange(1,h.shape[1]+1)
        y,e = h.mean(0), h.std(0,ddof=1)/np.sqrt(3)
        ax.fill_between(x,y-e,y+e,color=color,alpha=.18)
        ax.plot(x,y,label=label,color=color)
    ax.set(xlabel='沉积数 N',ylabel='最大高度',xlim=(0,15000),ylim=(0,None))
    ax.legend(frameon=False)
    ax.grid(alpha=.2)


def view(ax,i):
    x,y,z = a[f'P{i}'][0].T
    img = np.zeros((270,W))
    np.add.at(img,(z-1,x),1)
    ax.imshow(img,origin='lower',aspect='auto',cmap='Blues',vmin=0,vmax=15,interpolation='nearest',extent=(-.5,47.5,.5,270.5))
    p,d = conditions[i]
    ax.set(title=f'p={p:g}, δ={d:g}',xlabel='x',ylabel='z',ylim=(0,270 if i in (0,2) and part==2 else 75))


part = 2
f = page(2,'平面电极：粘附概率与孔隙')
text(.84,'''电极占满 z = 0，横向 48 × 48 格点周期连接。横向均匀随机释放，释放高度为最大高度
加 5，超过最大高度加 25 则丢弃重放。每组独立沉积三次，每次 15000 粒，不计电极。
本页无偏置。曲线为均值，阴影为一个标准误；右图为各组第一次模拟的最终侧投影。''')
curves(f.add_axes([.105,.465,.38,.245]),[0,2],['p = 1','p = 0.1'])
for j,i in enumerate([0,2]):
    view(f.add_axes([.565+.205*j,.465,.135,.245]),i)
rows = []
for i,(p,d) in enumerate(conditions):
    h = H[i][:,-1]
    base = (a[f'P{i}'][:,:,2]<=10).sum(1)/(10*W**2)
    rows.append([f'{p:g} / {d:g}',', '.join(map(str,h)),stat(h),stat(base*100)])
table(.29,['p / δ','末高度（三次）','末高度 ± 标准误','底层占据率 (%)'],[rows[0],rows[2]])
text(.25,'''侧投影沿 y 累加，白色为空，蓝色越深表示粒子越多（15 个及以上同色）。投影会隐藏
孔隙，因此另统计 z = 1 至 10 的实际占据格点比例。降低 p 后，平均末高度由约 248 降至
79，底层占据率从约 7% 提高到 20%。这表明高度降低确实伴随底部增密。

p = 1 时，突出枝尖容易先截获粒子，使其后方凹陷处获得的粒子更少。p = 0.1 时，首次
接触后仍能继续扩散的概率为 90%，粒子有更多机会绕过枝尖并进入枝间空隙。''')
pdf.savefig(f)

part = 3
f = page(3,'电迁移偏置：向下漂移抑制尖端生长')
text(.84,'''固定粘附概率，比较 δ = 0 与 0.3；无偏置组沿用上一页数据。左列 p = 1，右列 p = 0.1。
下排为有偏置组的侧投影，颜色标度同上页，纵轴放大到 75 格以辨认底层结构。''')
for j in range(2):
    curves(f.add_axes([.11+.445*j,.59,.34,.155]),[2*j,2*j+1],['δ = 0','δ = 0.3'])
    view(f.add_axes([.11+.445*j,.335,.34,.155]),2*j+1)
table(.18,['p / δ','末高度（三次）','末高度 ± 标准误','底层占据率 (%)'],[rows[1],rows[3]])
counts = a['C1'].sum(0)+a['C3'].sum(0)
down,up = counts[-2:]/counts.sum()
text(.155,f'''检查拒绝前的提议步：向下、向上频率为 {down:.5f}、{up:.5f}，符合 1.3/6 和 0.7/6；每步
理论平均位移为 −0.1 格。两种 p 下末高度均降低约 72%，底层占据率均上升。向下漂移
使粒子更快穿过枝尖所在高度，减少横向扩散到高枝的机会，低处也得到补给。此处固定
的是粒子数而非充电时间，漂移更快不意味着同样质量的沉积层更高。''')
pdf.savefig(f)

f = page(4,'一维扩散：Sand 时间的通量标度')
J,t,coarse,exact = a['sand'].T
s,b = np.polyfit(np.log(J),np.log(t),1)
text(.84,'''取 D = c₀ = 1，L = 32，初始浓度全为 1，右端固定为 1。内部采用前向时间、中心空间
差分，Δx = 0.02，λ = DΔt / Δx² = 0.45 < 1/2，满足显式格式稳定条件。左端半格控制体
按扩散流入减去消耗通量 J 更新，首次跨过零时在两时间层间线性插值。''')
f.text(.16,.728,r'$c_0^{n+1}=c_0^n+2\lambda(c_1^n-c_0^n-J\Delta x/D)$',fontsize=14)
ax = f.add_axes([.17,.45,.68,.235])
ax.loglog(J,np.exp(b)*J**s,color=blue,label=f'拟合斜率 {s:.6f}')
ax.loglog(J,t,'o',color=red,label='有限差分')
ax.set(xlabel='J',ylabel=r'$\tau_S$')
ax.legend(frameon=False)
ax.grid(which='both',alpha=.25)
table(.225,['J','Δx = 0.04','Δx = 0.02','半无限解析值','细网格相对误差'],[[j,f'{u:.7f}',f'{v:.7f}',f'{w:.7f}',f'{v/w-1:.2e}'] for j,u,v,w in zip(J,coarse,t,exact)])
text(.202,f'''自然对数拟合截距为 {b:.6f}，斜率接近 −2。与 πDc₀²/(4J²) 相比，网格减半后绝对误差
约降为四分之一。远端须满足 L ≫ √(Dτ)，最小 J 对应最大扩散长度约 4.43，L 约为其
7.2 倍。若 L 过短，右端补给将推迟耗尽；当 JL ≤ Dc₀ 时，稳态表面浓度非负。

最不确定的是分形维数的尺寸趋势。小簇只有 8 至 9 个拟合半径，且每组仅三个种子，
很难区分有限尺寸效应与随机波动。可增加独立簇数，并在允许区间内改变下限检验。''')
pdf.savefig(f)
pdf.close()
