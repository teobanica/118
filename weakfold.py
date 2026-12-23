"""Check the small-coupling fold in Section 7, including both peak directions."""
import sympy as sp

x, e, L = sp.symbols("x e L", real=True)
s = 1+e*x
p = x**2-70*x-75
q = x**2-2*x-75+68*e*x**2
d = q**2+L*s*p**2
h = 3*e*d-2*s*d.diff(x)
z = s*(p*q).diff(x)-2*e*p*q

# Compare with the exact polynomials in squared frequency.
u = sp.Symbol("u")
P = (1-u)*(1+70*e-u)-75*e**2
Q = P-68*e*u*(1-u)
D = Q**2+L*u*P**2
H = 3*D-2*u*D.diff(u)
Z = u*(P*Q).diff(u)-2*P*Q
for original, scaled in ((P,e**2*p),(Q,e**2*q),(D,e**4*d),
                          (H,e**3*h),(Z,e**3*z)):
    assert sp.expand(original.subs(u,s)-scaled)==0

base = {e:0,L:sp.Rational(1,50)}
def at(f, xx=5):
    return sp.factor(f.subs(base).subs(x,xx))

assert sp.expand(h.subs(base)+sp.Rational(204,25)*(x-5)**2*(x+5))==0
assert at(z)==400 and at(z,-5)==-400
assert at(h.diff(x,2))==-sp.Rational(816,5)
assert at(h.diff(x),-5)==-816
assert at(h.diff(L))==-96000 and at(h.diff(e))==113200
L1 = -at(h.diff(e))/at(h.diff(L))
J1 = at(225*s*z/d)
slope = -at(h.diff(L))/J1
assert L1==sp.Rational(283,240)
assert J1==sp.Rational(225,17)
assert slope==sp.Rational(21760,3)
print("h(x,1/50,0) =",sp.factor(h.subs(base)))
print("z(-5), z(5) =",at(z,-5),at(z))
print("h_xx, h_L, h_e at 5 =",at(h.diff(x,2)),at(h.diff(L)),at(h.diff(e)))
print("L0'(0), leading J_mu/e and threshold slope/e^2 =",L1,J1,slope)
