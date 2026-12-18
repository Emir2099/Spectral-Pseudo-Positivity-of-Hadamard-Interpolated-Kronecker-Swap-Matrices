"""04_verify_boundary_cases.py
Numerical checks (150-digit floating point) of the boundary cases of Theorem 1.7 at t = 1/3:
  (a) the tie G0 + S = 1, where the limit of (lambda_2 + lambda_9)/eps^4 is C4(eta_-) and not C4(eta_+),
  (b) the three examples of Remark 6.1 on the resonance boundary |E0| = P^3,
  (c) the two 3x3 families behind Theorem 1.3 at t = 1/3 (phi = 1/2 and phi = 2), see the Introduction.
Run:  python3 04_verify_boundary_cases.py      (needs mpmath)
"""
import mpmath as mp
mp.mp.dps = 150
third = mp.mpf(1)/3

def Mmat(A, t):
    M = mp.zeros(9, 9)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for l in range(3):
                    M[3*i+j, 3*k+l] = (A[i][j]*A[k][l])**t * (A[i][l]*A[k][j])**(1-t)
    return M

def eigs(M):
    E = mp.eigsy(M, eigvals_only=True)
    return sorted([E[i] for i in range(E.rows)], reverse=True)

def A3(eps, phi, beta, gam, delta):
    h = mp.mpf(3)/2
    return [[1, eps, beta*eps**2], [eps, gam*eps**2, delta*eps**h], [beta*eps**2, delta*eps**h, phi*eps]]

def C4(E0, P, Q0, G0, R):
    S = P*Q0
    return 2*E0**2 + 2*E0*R*(P**2*Q0 + R)**2/((E0+S)*(E0+P**3)*(2*E0+S+G0-1))

def roots(P, Q0, G0, R):
    S = P*Q0; b = S+G0-1; c = S*(G0-1)-Q0*R
    d = mp.sqrt(b*b-4*c)
    return (-b-d)/2, (-b+d)/2

def run(name, P, Q0, G0, R, exs=(7, 10)):
    P, Q0, G0, R = map(mp.mpf, (P, Q0, G0, R))
    em, ep = roots(P, Q0, G0, R)
    print(f"{name}\n  P={mp.nstr(P,6)} Q0={mp.nstr(Q0,6)} G0={mp.nstr(G0,6)} R={mp.nstr(R,8)}"
          f"  G0+S={mp.nstr(G0+P*Q0,6)}  P^3={mp.nstr(P**3,6)}  eta+={mp.nstr(ep,8)}  eta-={mp.nstr(em,8)}")
    if abs(em+P**3) > mp.mpf(10)**-30:       # C4 formula undefined when E0 + P^3 = 0
        print(f"  C4(eta+) = {mp.nstr(C4(ep,P,Q0,G0,R),8)}   C4(eta-) = {mp.nstr(C4(em,P,Q0,G0,R),8)}")
    phi, beta, gam, delta = [mp.mpf(x)**e for x, e in ((P, 1.5), (Q0, 1.5), (G0, 1.5), (R, 0.75))]
    for ex in exs:
        eps = mp.mpf(10)**(-ex)
        ev = eigs(Mmat(A3(eps, phi, beta, gam, delta), third))
        s = ev[1] + ev[-1]
        print(f"  eps=1e-{ex}: (l2+l9)/eps^3 = {mp.nstr(s/eps**3,8)}   (l2+l9)/eps^4 = {mp.nstr(s/eps**4,8)}")

print("=== (a) Tie G0 + S = 1 (gamma = 0, phi = 1/8, beta = 8, delta = 1)")
run("tie", mp.mpf(1)/4, 4, 0, 1)
print("\n=== (b) Remark 6.1, boundary |E0| = P^3")
run("E0 = eta+ = P^3, no lift to eps^3", mp.mpf(1)/2, mp.mpf(1)/50, mp.mpf(9)/10, mp.mpf(27)/160)
run("E0 = eta+ = P^3, lift to eps^3", 1, mp.mpf(1)/10, mp.mpf(1)/2, mp.mpf(11)/2)
run("E0 = eta- = -P^3", mp.mpf(1)/2, mp.mpf(1)/10, 1, mp.mpf(3)/32)

print("\n=== (c) Families behind Theorem 1.3 at t = 1/3 (exact exponents, A11 = eps^10 resp. eps^12)")
def Aplus(eps):
    return [[1, eps, eps**2], [eps, eps**10, eps**(mp.mpf(3)/2)], [eps**2, eps**(mp.mpf(3)/2), eps/2]]
def Aminus(eps):
    return [[1, eps, eps**2], [eps, eps**12, eps**(mp.mpf(3)/2)], [eps**2, eps**(mp.mpf(3)/2), 2*eps]]
for name, F in (("phi = 1/2", Aplus), ("phi = 2  ", Aminus)):
    for ex in (3, 6, 9):
        eps = mp.mpf(10)**(-ex)
        ev = eigs(Mmat(F(eps), third))
        s = ev[1] + ev[-1]
        print(f"  {name} eps=1e-{ex}: l2+l9 = {mp.nstr(s,6)}   /eps^2 = {mp.nstr(s/eps**2,6)}   /eps^4 = {mp.nstr(s/eps**4,6)}")
