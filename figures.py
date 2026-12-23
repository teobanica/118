"""Generate the standalone TikZ blocks included in the paper. Python 3."""
import math
import numpy as np

def panel(xmin,xmax,ymin,ymax,xticks,yticks,title,curves,xlabel,points=(),guides=()):
    width,height=5.64,3.38
    def X(x): return width*(x-xmin)/(xmax-xmin)
    def Y(y): return height*(y-ymin)/(ymax-ymin)
    def xy(x,y): return f'({X(x):.4f},{Y(y):.4f})'
    out=[r'\begin{tikzpicture}[font=\footnotesize,line cap=round,line join=round]',
         rf'\node at ({width/2},{height+.34}) {{{title}}};']
    for y in yticks:
        out.append(rf'\draw[black!14] {xy(xmin,y)} -- {xy(xmax,y)};')
        out.append(rf'\node[left] at {xy(xmin,y)} {{$ {y:g} $}};')
    for x in xticks:
        out.append(rf'\draw[black!60] {xy(x,ymin)} -- ++(0,-.08) node[below,black] {{$ {x:g} $}};')
    out.append(rf'\draw[black!60] (0,{height}) -- (0,0) -- ({width},0);')
    out.append(rf'\node[below] at ({width/2},-.44) {{{xlabel}}};')
    for x,y in guides:
        out.append(rf'\draw[black!40,dashed] {xy(x,ymin)} -- {xy(x,y)};')
    for xs,ys,color in curves:
        coords=[xy(x,y) for x,y in zip(xs,ys)]
        out.append(r'\draw[line width=1.05pt,'+color+'] plot coordinates {')
        out.extend(''.join(coords[j:j+5]) for j in range(0,len(xs),5))
        out.append('};')
    for x,y,color in points:
        out.append(rf'\fill[{color}] {xy(x,y)} circle (1.7pt);')
    out.append(r'\end{tikzpicture}')
    return '\n'.join(out)

def pair(panels,caption):
    return '\n'.join([r'\begin{center}\begin{minipage}{0.96\linewidth}',r'\centering',
                     (r'\hfill'+'\n').join(panels),r'\par\smallskip',r'\small '+caption,
                     r'\end{minipage}\end{center}'])

teal="blue!80!black"
violet="magenta!85!black"
orange="brown!90!black"

def linear():
    pp=[]
    for i,(a,b,c,alpha,tau) in enumerate([(1.445,.805,1.445,.1,1),(1,4/3,73/9,80/9,math.sqrt(7/15))]):
        def response(w):
            s=w*w
            P=(a-s)*(c-s)-b*b
            Q=P-alpha*s*(a-s)
            return alpha*tau*b*b*w**3/(Q**2+tau**2*s*P**2)
        r=np.sqrt([.620696529883,2.21275444510] if not i else [.550063103188,1.])
        xs=np.unique(np.r_[np.linspace(.4,1.8,120),*(np.linspace(x-.047,x+.047,55) for x in r)])
        pp.append(panel(.4,1.8,0,4.8 if i else 34,[.4,.7,1,1.3,1.6],[0,1,2,3,4] if i else [0,10,20,30],
                         'A stationary inflection' if i else 'Two simple maxima',
                         [(xs,response(xs),violet if i else teal)],r'$\omega$',
                         [(x,response(x),orange) for x in r],[(x,response(x)) for x in r]))
    return pair(pp,r'Linear absorption $\mathcal A_0$ for the 2 examples of Section 9. The dots mark the maxima and, on the right at $\omega=1$, the stationary inflection.')

def fold():
    x=np.linspace(-2,2,65)
    left=panel(-2,2,-3.3,1.4,[-2,-1,0,1,2],[-3,-2,-1,0,1],
               'Slope near threshold',[(x,1-x*x,teal)],r'$v$',
               [(-1,0,orange),(1,0,orange)])
    right=panel(-2,2,-.85,.85,[-2,-1,0,1,2],[-.6,0,.6],
                'Change in absorption',[(x,x-x**3/3,violet)],r'$v$',
                [(-1,-2/3,orange),(1,2/3,orange)],[(-1,-2/3),(1,2/3)])
    return pair([left,right],r'The leading profiles $1-v^2$ and $v-v^3/3$ after centering and rescaling. The 2 dots on the right differ in height by $4/3$.')

def sweep():
    """Displacements of the two maxima relative to their zero-force values."""
    from pathlib import Path
    F, low, high=np.loadtxt(Path(__file__).with_name('drive.csv'), delimiter=',',
                           skiprows=1, unpack=True)
    assert np.allclose(F,np.linspace(0,.01,21))
    assert np.all(np.diff(low)<0) and np.all(np.diff(high)>0)
    x=1.e3*F
    def branch(w,lo,hi,ticks,title,color):
        shifts=1.e6*(w-w[0])
        assert min(shifts)>=lo and max(shifts)<=hi
        pts=[(x[i],shifts[i],orange) for i in [0,2,4,10,20]]
        return panel(0,10,lo,hi,[0,2,4,6,8,10],ticks,title,
                     [(x,shifts,color)],r'$10^3 F$',pts)
    left=branch(low,-72,0,[-70,-50,-30,-10,0],'Lower peak',teal)
    right=branch(high,0,16,[0,4,8,12,16],'Upper peak',violet)
    return pair([left,right],
        r'Peak shifts $10^6[\omega_{\rm pk}(F^2)-\omega_{\rm pk}(0)]$ against the drive. '
        r'Each curve joins 21 computed maxima. The dots mark the tabulated values.')

if __name__=="__main__":
    print(linear())
    print(fold())
    print(sweep())
