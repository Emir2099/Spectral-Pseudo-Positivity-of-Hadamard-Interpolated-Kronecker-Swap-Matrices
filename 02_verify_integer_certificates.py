"""Zero-floating-point exact integer certificates for Theorems 1.5 and 1.6,
plus high-precision (60- to 120-digit) checks of Remark 5.1.
"""
import itertools
import mpmath as mp
import sympy as sp


def verify_theorem_1_6_exact():
    B = sp.Matrix([[8, 3, 1], [3, 1, 1], [1, 1, 2]])
    M = sp.zeros(9, 9)
    for i, j, k, l in itertools.product(range(3), repeat=4):
        M[3*i + j, 3*k + l] = (B[i, j] * B[k, l])**3 * B[i, l] * B[k, j]

    def e(i, j):
        v = sp.zeros(9, 1)
        v[3*i + j] = 1
        return v

    Up = sp.Matrix.hstack(
        e(0, 0), e(1, 1), e(2, 2),
        e(0, 1) + e(1, 0), e(0, 2) + e(2, 0), e(1, 2) + e(2, 1),
    )
    Um = sp.Matrix.hstack(e(0, 1) - e(1, 0), e(0, 2) - e(2, 0), e(1, 2) - e(2, 1))
    Gp, Dp = Up.T * M * Up, Up.T * Up
    Mm = (Um.T * M * Um) / 2

    assert Mm == sp.Matrix([[729, -135, -54], [-135, -15, -5], [-54, -5, -1]])
    assert [(770 * sp.eye(3) - Mm)[:k, :k].det() for k in range(1, 4)] == [41, 13960, 8545975]
    assert [(770 * Dp - Gp)[:k, :k].det() for k in range(1, 7)] == [
        -16776446, -12922320638, -6654202784380,
        -19013045786564680, -28133197522975190400, -42985466403137206412000,
    ]
    w = sp.Matrix([-2, 1, -13, 50, -8, -3])
    num, den = (w.T * Gp * w)[0, 0], (w.T * Dp * w)[0, 0]
    rq = sp.Rational(num, den)
    assert num == -4173365 and den == 5320 and rq == sp.Rational(-119239, 152) < -770
    assert 770 + rq == sp.Rational(-2199, 152) < -14
    print(f"[PASS] Theorem 1.5 (t=3/4, n=3, exact integer): l2 < 770 < {-rq} <= -l9")


def verify_theorem_1_7_exact():
    B5 = sp.Matrix([
        [11, 15, 65, 83, 113],
        [15, 1, 67, 59, 107],
        [65, 67, 108, 1, 1],
        [83, 59, 1, 1, 1],
        [113, 107, 1, 1, 1000],
    ])

    def g_el(i, j, k, l):
        return B5[i, j] * B5[k, l] * (B5[i, l]**2) * (B5[k, j]**2)

    basis_p = [
        [(4, 4, 1)], [(0, 0, 1)], [(1, 1, 1)], [(2, 2, 1)], [(3, 3, 1)],
    ] + [[(i, j, 1), (j, i, 1)] for i in range(5) for j in range(i + 1, 5)]
    basis_m = [[(i, j, 1), (j, i, -1)] for i in range(5) for j in range(i + 1, 5)]

    def gram(b1, b2):
        return sum(c1 * c2 * g_el(i, j, k, l) for i, j, c1 in b1 for k, l, c2 in b2)

    Gp = sp.Matrix(15, 15, lambda r, c: gram(basis_p[r], basis_p[c]))
    Dp = sp.diag(*([1]*5 + [2]*10))
    Mm = sp.Matrix(10, 10, lambda r, c: gram(basis_m[r], basis_m[c]) // 2)
    for r in range(10):
        for c in range(10):
            assert gram(basis_m[r], basis_m[c]) % 2 == 0

    r_wit = sp.Integer(2116 * 10**9)
    Am = r_wit * sp.eye(10) - Mm
    Ap = r_wit * Dp - Gp
    Alow = Gp + r_wit * Dp

    minors_m = [Am[:k, :k].det(method="bareiss") for k in range(1, 11)]
    minors_p = [Ap[:k, :k].det(method="bareiss") for k in range(1, 16)]
    minors_low = [Alow[:k, :k].det(method="bareiss") for k in range(1, 16)]

    assert minors_m[0] == 2115988636600 and len(str(minors_m[-1])) == 119
    assert minors_p[0] == -999997884000000000 and len(str(abs(minors_p[-1]))) == 191
    assert all(x > 0 for x in minors_m)
    assert all(x < 0 for x in minors_p)
    assert all(x > 0 for x in minors_low[:14]) and minors_low[14] < 0

    w = sp.Matrix([11, 27, -3, -447, 0, -7, 1208, -674, 8905, 1085, -482, -15000, -4, 1378, -636])
    num, den = (w.T * Gp * w)[0, 0], (w.T * Dp * w)[0, 0]
    rq = sp.Rational(num, den)
    assert num == -1312162981105509724508 and den == 620051786
    assert rq == sp.Rational(-656081490552754862254, 310025893) < -r_wit
    assert r_wit + rq == sp.Rational(-66700964754862254, 310025893) < -215000000
    print(f"[PASS] Theorem 1.6 (t=1/3, n=5, exact integer): l2 < {r_wit} < {-rq} <= -l25")


def verify_remark_5_1():
    mp.mp.dps = 120

    def analyze_Mt(A_int, tn, td):
        n, t = len(A_int), mp.mpf(tn) / mp.mpf(td)
        M = mp.matrix(n*n, n*n)
        for i, j, k, l in itertools.product(range(n), repeat=4):
            M[i*n + j, k*n + l] = (
                (mp.mpf(A_int[i][j]) * mp.mpf(A_int[k][l]))**t
                * (mp.mpf(A_int[i][l]) * mp.mpf(A_int[k][j]))**(1 - t)
            )
        ev = sorted([mp.mpf(x) for x in mp.eigsy(M, eigvals_only=True)], reverse=True)
        def fp(p):
            ss = mp.fsum([mp.sign(x) * (abs(x)**p) for x in ev])
            return mp.sign(ss) * (abs(ss)**(mp.mpf(1) / p))
        return ev, fp

    A1 = [[x**4 for x in row] for row in [[8, 3, 1], [3, 1, 1], [1, 1, 2]]]
    ev1, fp1 = analyze_Mt(A1, 3, 4)
    assert fp1(4) > fp1(3)
    print(f"[PASS] Remark 5.1 A1 (t=3/4): (f(3)-l1)/l1={mp.nstr((fp1(3)-ev1[0])/ev1[0], 5)}, (f(4)-l1)/l1={mp.nstr((fp1(4)-ev1[0])/ev1[0], 5)}")

    A2 = [[1000, 50, 1], [50, 1, 2], [1, 2, 5]]
    ev2, fp2 = analyze_Mt(A2, 9, 10)
    assert fp2(3) > fp2(2) and ev2[1] + ev2[-1] < 0
    print(f"[PASS] Remark 5.1 A2 (t=9/10): (l2+l9)/l1={mp.nstr((ev2[1]+ev2[-1])/ev2[0], 5)}, (f(2)-l1)/l1={mp.nstr((fp2(2)-ev2[0])/ev2[0], 5)}, (f(3)-l1)/l1={mp.nstr((fp2(3)-ev2[0])/ev2[0], 5)}")

    A3 = [[1000, 50, 1], [50, 1, 5], [1, 5, 5]]
    ev3, _ = analyze_Mt(A3, 1, 10)
    assert ev3[1] + ev3[-1] < 0
    print(f"[PASS] Remark 5.1 A3 (t=1/10): (l2+l9)/l1={mp.nstr((ev3[1]+ev3[-1])/ev3[0], 5)}")

    A4 = [[x**5 for x in row] for row in [[12, 4, 1], [4, 1, 2], [1, 2, 3]]]
    ev4, _ = analyze_Mt(A4, 1, 5)
    assert ev4[1] + ev4[-1] < 0
    print(f"[PASS] Remark 5.1 A4 (t=1/5): (l2+l9)/|l9|={mp.nstr((ev4[1]+ev4[-1])/(-ev4[-1]), 6)}")

    B5 = [
        [11, 15, 65, 83, 113],
        [15, 1, 67, 59, 107],
        [65, 67, 108, 1, 1],
        [83, 59, 1, 1, 1],
        [113, 107, 1, 1, 1000],
    ]
    A5 = [[x**3 for x in row] for row in B5]
    ev5, _ = analyze_Mt(A5, 1, 3)
    assert ev5[1] + ev5[-1] < 0
    tr5 = mp.fsum([x**5 for x in ev5])
    p_edge = mp.fsum([mp.mpf(x)**2 for row in B5 for x in row]) / 25
    sid_R = (tr5 / (5**10)) / (p_edge**15)
    assert tr5 > ev5[0]**5 and sid_R > 1
    print(
        f"[PASS] Remark 5.1 G5 (t=1/3, 120-digit): (l2+l25)/|l25|={mp.nstr((ev5[1]+ev5[-1])/(-ev5[-1]), 5)}, "
        f"Tr(G~^5)/l1^5-1={mp.nstr(tr5/(ev5[0]**5)-1, 3)}, Sidorenko R={mp.nstr(sid_R, 4)}"
    )


if __name__ == "__main__":
    verify_theorem_1_6_exact()
    verify_theorem_1_7_exact()
    verify_remark_5_1()
