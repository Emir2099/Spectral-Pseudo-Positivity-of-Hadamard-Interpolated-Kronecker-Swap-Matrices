"""High-precision (100- to 250-digit) floating-point checks of:
  - Lemma 4.1 (exact 2x2 Schur-complement tests D_1(r) and D_2(r))
  - Table 1 (all 10 rows of Eqs. 17 and 19)
  - Theorem 1.7 (Eq. 7 numeric cross-check across all three parameter regimes)
"""
import mpmath as mp


def build_M_mp(A, t):
    M = mp.matrix(9, 9)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for l in range(3):
                    M[3*i + j, 3*k + l] = (A[i][j] * A[k][l])**t * (A[i][l] * A[k][j])**(1 - t)
    return M


def split_blocks_mp(M):
    s2 = 1 / mp.sqrt(2)
    def eb(i, j):
        v = mp.zeros(9, 1)
        v[3*i + j] = 1
        return v
    cols_p = [
        eb(0, 0), s2*(eb(0, 1) + eb(1, 0)), s2*(eb(0, 2) + eb(2, 0)),
        eb(1, 1), eb(2, 2), s2*(eb(1, 2) + eb(2, 1)),
    ]
    cols_m = [s2*(eb(0, 1) - eb(1, 0)), s2*(eb(0, 2) - eb(2, 0)), s2*(eb(1, 2) - eb(2, 1))]
    Up = mp.zeros(9, 6)
    for ci, vec in enumerate(cols_p):
        for ri in range(9):
            Up[ri, ci] = vec[ri]
    Um = mp.zeros(9, 3)
    for ci, vec in enumerate(cols_m):
        for ri in range(9):
            Um[ri, ci] = vec[ri]
    return Up.T * M * Up, Um.T * M * Um


def verify_lemma_4_1():
    mp.mp.dps = 150
    print("=== Lemma 4.1 Exact 2x2 Schur-Complement Checks (150-digit) ===")

    for tn, td, ep in [(3, 4, "1e-12"), (2, 5, "1e-20"), (7, 20, "1e-35")]:
        t, e, phi = mp.mpf(tn) / mp.mpf(td), mp.mpf(ep), mp.mpf("0.5")
        A = [
            [mp.mpf(1), e, e**((1 + t) / (2 * t))],
            [e, e**10, e**(mp.mpf(3) / 2)],
            [e**((1 + t) / (2 * t)), e**(mp.mpf(3) / 2), phi * e],
        ]
        Mp, Mm = split_blocks_mp(build_M_mp(A, t))
        em, vm = mp.eigsy(Mm)
        r = em[2]
        v = mp.matrix([Mp[i, 0] for i in range(1, 6)])
        Sp0 = Mp[1:, 1:] - v * v.T
        S_pr = Sp0 - (r / (1 - r)) * (v * v.T)
        S_nr = Sp0 + (r / (1 + r)) * (v * v.T)
        assert min(mp.eigsy(r * mp.eye(5) - S_pr, eigvals_only=True)) > 0
        C_nr = S_nr[2:, 2:]
        assert min(mp.eigsy(C_nr + r * mp.eye(3), eigvals_only=True)) > 0
        D1 = S_nr[:2, :2] + r * mp.eye(2) - S_nr[:2, 2:] * ((C_nr + r * mp.eye(3))**(-1)) * S_nr[:2, 2:].T
        u = mp.matrix([vm[0, 2], vm[1, 2]])
        u = u / mp.sqrt(u[0]**2 + u[1]**2)
        val = (u.T * D1 * u)[0, 0]
        assert val < 0
        print(f"  [PASS] Lemma 4.1(a) t={tn}/{td}, eps={ep}: u^T D1(r) u / eps^(1+1/t) = {mp.nstr(val / e**(1+1/t), 8)}")

    for tn, td, ep in [(1, 10, "1e-6"), (1, 4, "1e-12"), (3, 10, "1e-24")]:
        t, e, phi = mp.mpf(tn) / mp.mpf(td), mp.mpf(ep), mp.mpf("2")
        m_exp = int(mp.ceil(4 / t))
        A = [
            [mp.mpf(1), e, e**((3 - t) / (1 + t))],
            [e, e**m_exp, e**(2 / (1 + t))],
            [e**((3 - t) / (1 + t)), e**(2 / (1 + t)), phi * e**(2*(1 - t) / (1 + t))],
        ]
        Mp, Mm = split_blocks_mp(build_M_mp(A, t))
        em, vm = mp.eigsy(Mm)
        r = -em[0]
        v = mp.matrix([Mp[i, 0] for i in range(1, 6)])
        Sp0 = Mp[1:, 1:] - v * v.T
        S_pr = Sp0 - (r / (1 - r)) * (v * v.T)
        C_pr = S_pr[2:, 2:]
        assert min(mp.eigsy(r * mp.eye(3) - C_pr, eigvals_only=True)) > 0
        D2 = r * mp.eye(2) - S_pr[:2, :2] - S_pr[:2, 2:] * ((r * mp.eye(3) - C_pr)**(-1)) * S_pr[:2, 2:].T
        assert min(mp.eigsy(D2, eigvals_only=True)) > 0
        det_D2 = D2[0, 0]*D2[1, 1] - D2[0, 1]*D2[1, 0]
        print(f"  [PASS] Lemma 4.1(b) t={tn}/{td}, eps={ep}: D2(r) > 0, det(D2)/eps^6 = {mp.nstr(det_D2 / e**6, 8)}")


def verify_table_1():
    mp.mp.dps = 250
    print("\n=== Table 1 Reproduction (250-digit; sign + exact 9-digit match) ===")
    low_rows = [
        (1, 10, "1e-6", "-0.392332828"),
        (1, 5, "1e-8", "-0.397226644"),
        (1, 4, "1e-12", "-0.399385562"),
        (3, 10, "1e-24", "-0.400643734"),
        (8, 25, "1e-35", "-0.369744057"),
    ]
    for tn, td, ep, expected in low_rows:
        t, e = mp.mpf(tn) / mp.mpf(td), mp.mpf(ep)
        m_exp = int(mp.ceil(4 / t))
        A = [
            [mp.mpf(1), e, e**((3 - t) / (1 + t))],
            [e, e**m_exp, e**(2 / (1 + t))],
            [e**((3 - t) / (1 + t)), e**(2 / (1 + t)), 2 * e**(2*(1 - t) / (1 + t))],
        ]
        ev = sorted([mp.mpf(x) for x in mp.eigsy(build_M_mp(A, t), eigvals_only=True)], reverse=True)
        act = (ev[1] + ev[-1]) / (e**4)
        H0 = mp.matrix([[mp.mpf(1), mp.mpf(-1)], [mp.mpf(-1), -mp.mpf(2)**(1 - t)]])
        etas, U0 = mp.eigsy(H0)
        pred = -2 * (-etas[0]) * (U0[0, 0]**2)
        assert act < 0 and mp.nstr(act, 9) == expected
        print(f"  [MATCH] Low-t  {tn:2d}/{td:<3d} eps={ep:5s} | exact={mp.nstr(act, 9):>13s} | pred={mp.nstr(pred, 9):>13s} | ratio={mp.nstr(act/pred, 7)}")

    high_rows = [
        (34, 100, "1e-45", "-0.162876159"),
        (7, 20, "1e-35", "-0.276280109"),
        (2, 5, "1e-18", "-0.260612138"),
        (1, 2, "1e-12", "-0.218836442"),
        (9, 10, "1e-45", "-0.105540914"),
    ]
    for tn, td, ep, expected in high_rows:
        t, e, phi = mp.mpf(tn) / mp.mpf(td), mp.mpf(ep), mp.mpf("0.5")
        A = [
            [mp.mpf(1), e, e**((1 + t) / (2 * t))],
            [e, e**10, e**(mp.mpf(3) / 2)],
            [e**((1 + t) / (2 * t)), e**(mp.mpf(3) / 2), phi * e],
        ]
        ev = sorted([mp.mpf(x) for x in mp.eigsy(build_M_mp(A, t), eigvals_only=True)], reverse=True)
        act = (ev[1] + ev[-1]) / (e**(1 + 1/t))
        H0 = mp.matrix([[mp.mpf(1), mp.mpf(-1)], [mp.mpf(-1), -phi**(1 - t)]])
        etas, U0 = mp.eigsy(H0)
        c_e22 = mp.sqrt(2) * ((phi**t)*U0[0, 1] + phi*U0[1, 1])
        pred = -(c_e22**2) / (etas[1] + phi**2)
        assert act < 0 and mp.nstr(act, 9) == expected
        print(f"  [MATCH] High-t {tn:2d}/{td:<3d} eps={ep:5s} | exact={mp.nstr(act, 9):>13s} | pred={mp.nstr(pred, 9):>13s} | ratio={mp.nstr(act/pred, 7)}")


def verify_theorem_1_8_numeric():
    mp.mp.dps = 100
    print("\n=== Theorem 1.7 (Eq. 7) 100-Digit Numeric Cross-Check (eps = 1e-12) ===")
    t = mp.mpf(1) / mp.mpf(3)
    e = mp.mpf("1e-12")
    cases = [
        ("High-t (gamma < 1)", "0.5", "0.4", "0.1", "0.4"),
        ("Low-t  (gamma < 1)", "0.7", "3.0", "0.2", "1.0"),
        ("gamma > 1         ", "0.5", "0.4", "2.5", "0.4"),
    ]
    for label, ph_s, be_s, ga_s, de_s in cases:
        ph, be, ga, de = mp.mpf(ph_s), mp.mpf(be_s), mp.mpf(ga_s), mp.mpf(de_s)
        A = [
            [mp.mpf(1), e, be * e**2],
            [e, ga * e**2, de * e**(mp.mpf(3) / 2)],
            [be * e**2, de * e**(mp.mpf(3) / 2), ph * e],
        ]
        ev = sorted([mp.mpf(x) for x in mp.eigsy(build_M_mp(A, t), eigvals_only=True)], reverse=True)
        C4_num = (ev[1] + ev[-1]) / (e**4)
        P, Q0, G0, R = ph**(mp.mpf(2)/3), be**(mp.mpf(2)/3), ga**(mp.mpf(2)/3), de**(mp.mpf(4)/3)
        S = P * Q0
        bq = S + G0 - 1
        cq = -(1 - G0)*S - Q0*R
        Ep = (-bq + mp.sqrt(bq**2 - 4*cq)) / 2
        Em = (-bq - mp.sqrt(bq**2 - 4*cq)) / 2
        E0 = Ep if Ep > abs(Em) else Em
        C4_formula = 2*E0**2 + 2*E0*R*(P**2*Q0 + R)**2 / ((E0 + S)*(E0 + P**3)*(2*E0 + S + G0 - 1))
        rel_err = abs(C4_num - C4_formula) / abs(C4_formula)
        assert rel_err < mp.mpf("1e-9") and C4_formula > 2*E0**2
        print(f"  [PASS] {label}: C4_mp={mp.nstr(C4_num, 11)}, C4_eq7={mp.nstr(C4_formula, 11)}, rel_err={mp.nstr(rel_err, 3)}")


if __name__ == "__main__":
    verify_lemma_4_1()
    verify_table_1()
    verify_theorem_1_8_numeric()
