Supplementary Material for:
"Spectral Pseudo-Positivity of Hadamard-Interpolated Kronecker-Swap Matrices:
 Rank-Two Proof at t = 1/3 and Complete Disproof on (0,1)"
Author: Emir Husain (ORCID: 0009-0003-2158-6629)

Files
-----
1. 01_verify_symbolic_theorems.py
   Exact SymPy verification of Theorem 1.1 (Eq. 8), Theorem 1.2 (Eq. 10 and
   Eq. 4 strictness via sum-of-squares factorization of det(H), plus 100 random
   rank-2 checks), and Theorem 1.7 (Eqs. 7 and 20).
2. 02_verify_integer_certificates.py
   Zero-floating-point exact integer/rational verification of Theorem 1.5
   (t=3/4, n=3) and Theorem 1.6 (t=1/3, n=5 via Bareiss leading minors and
   explicit integer Rayleigh vectors), plus 120-digit mpmath verification of
   Remark 5.1.
3. 03_verify_schur_and_table1.py
   100- to 250-digit mpmath verification of Lemma 4.1 (exact 2x2 Schur tests),
   Table 1 (all 10 rows), and Theorem 1.7 (Eq. 7 across all three regimes).
4. 04_verify_boundary_cases.py verifies the tie case of Theorem 1.7 and the examples of Remark 6.1, and compares the two 3x3 families at t = 1/3.

Requirements & Reproduction
---------------------------
    pip install sympy numpy mpmath
    python3 01_verify_symbolic_theorems.py
    python3 02_verify_integer_certificates.py
    python3 03_verify_schur_and_table1.py
