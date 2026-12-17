"""Symbolic and numerical verification of Theorems 1.1, 1.2, and 1.7.

Checks:
  - Theorem 1.1 (Eq. 8): exact n=2 determinant factorization.
  - Theorem 1.2 (Eqs. 4, 10): exact arbitrary-dimension rank-2 identity
    det(B_+ + lambda_- I_3) == 2 lambda_-^3, sum-of-squares factorization
    of det(H) proving strictness in Eq. (4), and 100 random rank-2 tests (n=3..7).
  - Theorem 1.7 (Eqs. 7, 20): truncated mod-u^5 determinant expansion at t=1/3,
    vanishing of odd powers of u, zero-remainder O(eps^3) identity (Eq. 20),
    and exact general-gamma closed form C_4 (Eq. 7).
"""
import numpy as np
import sympy as sp


def verify_theorem_1_2():
    a, u, t = sp.symbols("a u t", positive=True)
    c = a**2 * u
    s2 = sp.sqrt(2)
    Mp = sp.Matrix([
        [1, s2 * a, a**(2 - 2*t) * c**t],
        [s2 * a, a**2 + a**(2*t) * c**(1 - t), s2 * a * c],
        [a**(2 - 2*t) * c**t, s2 * a * c, c**2],
    ])
    lm = a**2 * (1 - u**(1 - t))
    lhs = sp.expand((Mp + lm * sp.eye(3)).det())
    rhs = sp.expand(-2 * a**6 * u**(-2*t) * (u - u**t)**2 * (u**(2*t) - 1))
    assert sp.simplify(lhs - rhs) == 0
    print("[PASS] Theorem 1.1 (Eq. 8): n=2 exact determinant factorization")


def verify_theorem_1_3():
    a, b, c, d, s = sp.symbols("a b c d s", real=True)
    s2 = sp.sqrt(2)
    H = sp.Matrix([
        [a**2 + s*b**2, b**2 + s*c**2, s2*(a*b + s*b*c)],
        [b**2 + s*c**2, c**2 + s*d**2, s2*(b*c + s*c*d)],
        [s2*(a*b + s*b*c), s2*(b*c + s*c*d), a*c + b**2 + s*(b*d + c**2)],
    ])
    lm = -s * ((a*c - b**2) + s*(b*d - c**2))
    Bp = sp.diag(1, 1, s) * H
    for sv in (+1, -1):
        diff = sp.simplify((Bp + lm * sp.eye(3)).subs(s, sv).det() - 2 * lm.subs(s, sv)**3)
        assert diff == 0
    print("[PASS] Theorem 1.2 (Eq. 10): det(B_+ + lambda_- I_3) == 2 lambda_-^3 (s = +1, -1)")

    w4_sq = a*c - b**2 + b*d - c**2
    det_H_psd = sp.expand(H.subs(s, 1).det())
    det_H_sos = sp.expand(w4_sq * ((a*c - b**2 + c**2 - b*d)**2 + (a*d - b*c)**2))
    assert sp.simplify(det_H_psd - det_H_sos) == 0
    print("[PASS] Theorem 1.2 (Eq. 4 strictness): det(H) == ||w_4||^2 * [(ac-b^2+c^2-bd)^2 + (ad-bc)^2]")

    rng = np.random.default_rng(123)
    for sv in (+1, -1):
        for _ in range(50):
            n = int(rng.integers(3, 8))
            u_v = rng.uniform(1.0, 2.0, n)
            v_v = rng.uniform(0.1, 2.0, n) if sv == +1 else rng.uniform(-0.7, 0.7, n)
            G = np.outer(u_v, u_v) + sv * np.outer(v_v, v_v)
            assert G.min() > 0
            sqG = np.sqrt(G)
            Gt = np.einsum("ij,kl,il,kj->ijkl", sqG, sqG, G, G).reshape(n*n, n*n)
            e_full = np.sort(np.linalg.eigvalsh(0.5 * (Gt + Gt.T)))[::-1]
            e_nz = e_full[np.abs(e_full) > 1e-10]
            av, bv, cv, dv = np.sum(u_v**3), np.sum(u_v**2 * v_v), np.sum(u_v * v_v**2), np.sum(v_v**3)
            H_num = np.array(H.subs({a: av, b: bv, c: cv, d: dv, s: sv}).tolist(), dtype=float)
            Bp_num = np.diag([1.0, 1.0, float(sv)]) @ H_num
            lm_num = float(lm.subs({a: av, b: bv, c: cv, d: dv, s: sv}))
            e_red = np.sort(np.append(np.linalg.eigvals(Bp_num).real, lm_num))[::-1]
            assert np.max(np.abs(e_nz - e_red)) < 1e-10
            if sv == +1:
                assert e_nz[1] + e_nz[-1] > 2 * e_nz[-1]**2 / (e_nz[0] - abs(e_nz[-1]))
    print("[PASS] Theorem 1.2: 100 random rank-2 matrices (n=3..7, s=+1/-1) verified")


def verify_theorem_1_8():
    u, E = sp.symbols("u E", real=True)
    p, q, r, g, z = sp.symbols("p q r g z", positive=True)
    G = sp.Matrix([
        [1, z**4, q**2 * z**8],
        [z**4, g**2 * z**8, r**2 * z**6],
        [q**2 * z**8, r**2 * z**6, p**2 * z**4],
    ])
    H = sp.Matrix([
        [1, z**2, q * z**4],
        [z**2, g * z**4, r * z**3],
        [q * z**4, r * z**3, p * z**2],
    ])
    s2 = sp.sqrt(2)
    bp = [
        [(0, 0, 1)], [(1, 1, 1)], [(2, 2, 1)],
        [(0, 1, 1/s2), (1, 0, 1/s2)],
        [(0, 2, 1/s2), (2, 0, 1/s2)],
        [(1, 2, 1/s2), (2, 1, 1/s2)],
    ]
    bm = [
        [(0, 1, 1/s2), (1, 0, -1/s2)],
        [(0, 2, 1/s2), (2, 0, -1/s2)],
        [(1, 2, 1/s2), (2, 1, -1/s2)],
    ]

    def inner_u(b1, b2):
        val = sum(c1 * c2 * H[i, j] * H[k, l] * G[i, l] * G[k, j]
                  for (i, j, c1) in b1 for (k, l, c2) in b2)
        return sp.powsimp(sp.expand(val.subs(z, u**sp.Rational(1, 3))), force=True)

    Mp_u = sp.Matrix(6, 6, lambda i, j: inner_u(bp[i], bp[j]))
    Mm_u = sp.Matrix(3, 3, lambda i, j: inner_u(bm[i], bm[j]))
    v = Mp_u[1:, 0]

    def to_tup(expr, deg=4):
        poly = sp.Poly(sp.expand(expr), u)
        return tuple(poly.nth(k) for k in range(deg + 1))

    def tup_mul(a_t, b_t, deg=4):
        res = [sp.Integer(0)] * (deg + 1)
        for i in range(deg + 1):
            if a_t[i] == 0:
                continue
            for j in range(deg + 1 - i):
                if b_t[j] != 0:
                    res[i + j] += a_t[i] * b_t[j]
        return tuple(sp.expand(x) for x in res)

    def tup_add(a_t, b_t, sign=1):
        return tuple(sp.expand(a_t[i] + sign * b_t[i]) for i in range(len(a_t)))

    def det_trunc(mat_tup, deg=4):
        n = len(mat_tup)
        memo = {}
        def rec(row, mask):
            if row == n:
                return (sp.Integer(1),) + (sp.Integer(0),) * deg
            key = (row, mask)
            if key in memo:
                return memo[key]
            acc = (sp.Integer(0),) * (deg + 1)
            sgn = 1
            for col in range(n):
                if not (mask & (1 << col)):
                    entry = mat_tup[row][col]
                    if any(x != 0 for x in entry):
                        acc = tup_add(acc, tup_mul(entry, rec(row + 1, mask | (1 << col)), deg), sgn)
                    sgn = -sgn
            memo[key] = acc
            return acc
        return rec(0, 0)

    A5 = [[to_tup((Mp_u[i + 1, j + 1] - v[i]*v[j]) / u**4 + (E if i == j else 0) + E * v[i]*v[j], 4)
           for j in range(5)] for i in range(5)]
    Pp = tup_mul((sp.Integer(1), 0, 0, 0, E), det_trunc(A5, 4), 4)
    Mm3 = [[to_tup(Mm_u[i, j] / u**4 - (E if i == j else 0), 4) for j in range(3)] for i in range(3)]
    Pm = det_trunc(Mm3, 4)

    assert Pm[1] == 0 and Pm[3] == 0 and Pp[1] == 0 and Pp[3] == 0
    P_m0, P_m1, P_m2 = Pm[0], Pm[2], Pm[4]
    P_p0, P_p1, P_p2 = Pp[0], Pp[2], Pp[4]

    Q_g = sp.expand((E - (1 - g**2)) * (E + p**2 * q**2) - q**2 * r**4)
    assert sp.simplify(P_m0 + E * Q_g) == 0
    assert sp.simplify(P_p0 - E**2 * (E + p**6) * Q_g) == 0

    R1_q, R1_rem = sp.div(sp.expand(P_p1 + E * (E + p**6) * P_m1), Q_g, E)
    assert R1_rem == 0 and sp.simplify(R1_q - 2 * E**2 * r**6) == 0

    P, Q0, G0, R = sp.symbols("P Q0 G0 R", positive=True)
    S = P * Q0
    N_raw = sp.expand(2 * E * r**6 * P_m1 + P_p2 + E * (E + p**6) * P_m2)
    N_PQ = sp.expand(N_raw.subs({p: sp.sqrt(P), q: sp.sqrt(Q0), g: sp.sqrt(G0), r: R**sp.Rational(1, 4)}))
    R_sub = (E - 1 + G0) * (E + S) / Q0
    Qp = 2 * E + S + G0 - 1
    C4_exact = sp.together(N_PQ.subs(R, R_sub) / (E**2 * (E + P**3) * Qp))
    C4_target = 2 * E**2 + 2 * E * R_sub * (P**2 * Q0 + R_sub)**2 / ((E + S) * (E + P**3) * Qp)
    assert sp.simplify(C4_exact - C4_target) == 0
    print("[PASS] Theorem 1.7 (Eqs. 7, 20): odd u vanish, O(eps^3) remainder == 0, general-gamma C_4 exact")


if __name__ == "__main__":
    verify_theorem_1_2()
    verify_theorem_1_3()
    verify_theorem_1_8()
