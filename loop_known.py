"""Every known general one- and two-loop QCD result on V/B that this project found (loop_r step 30; Joaquin 2026-12-23,
D966: "I asked you to build U out of known general results for 1 loop and 2 loop"), its source, and whether U holds it.
General: a logarithm, or a power such as 1/beta, that the theory fixes for a whole class of processes in a limit. The list
is what the named papers and docs/results.tex give; it is not a proof that no other result exists. All entries are QCD
corrections: the pools' loops are [virt=QCD], so electroweak logs do not occur.

The papers were opened on 2026-12-24 (arXiv sources) and the entry's equation compared with the code for hep-ph/9802439 eq. iee,
hep-ph/0007142 eq. 1loopfin, hep-ph/9903516 eqs. fullgggb, fullgqq, fullqqg, arXiv:1112.4405 eqs. ictl, ic12gen, hep-ph/0109028,
hep-ph/0201240, hep-ph/0601117 eq. inelastic quark, hep-ph/9810215 eqs. sud, alllip, arXiv:1109.3581 sec. multiregge,
hep-ph/0011222 eqs. cVmasslessk, cVmassive, cgammag, hep-ph/0612149 eq. Zfactor-1loop, hep-ph/9803250 eq. IntFunctions,
arXiv:1312.6279, arXiv:2003.03227 eq. ffhe, arXiv:1703.09252 eq. vfinScaleDependence, arXiv:1508.04137, and the soft and splitting
constants of hep-ph/0405236. Opened, not compared equation by equation: hep-ph/9605323, 9903515, 9708239, 0010212, 0201274,
arXiv:1409.5294, 1205.3662, 2110.07541. Abstract only: arXiv:1107.4384. No arXiv copy, not opened: Kirschner-Lipatov 1983, the
Sommerfeld factor's original.

(loops, behaviour, source, state): state = the parts of U that hold it (loop_factor.loop_factor's `parts`, or the function
of twoloop_constants), or "not in: <why>". tests/test_loop_known.py asks each part for a non-zero value on a process
that has the behaviour, and that no part of U is missing from the list."""

KNOWN = [
    (1, "soft and collinear double logs ln^2(s/s_ij) of every pair of coloured massless legs",
     "Catani-Seymour hep-ph/9605323, Catani hep-ph/9802439", "dl"),
    (1, "a soft gluon off any Born: ln^2(s s_ij/(s_iq s_jq)) with the Born's colour", "Catani-Grazzini hep-ph/0007142", "soft"),
    (1, "two collinear partons, outgoing or one incoming: ln s_ij ln z, and the single log of g -> q q~",
     "Bern-Del Duca-Kilgore-Schmidt hep-ph/9903516, Kosower-Uwer hep-ph/9903515, arXiv:1112.4405", "coll"),
    (1, "a quark pair joined to the rest by a photon, Z, W or Higgs only: the quark form factor's 3 C_F ln",
     "the one-loop quark form factor (hep-ph/9605323)", "coll, ff"),
    (1, "2 -> 2 at small angle, a gluon or quark exchanged: C_X ln^2(s/|t|) and its single log",
     "hep-ph/0109028, hep-ph/0201240, hep-ph/0601117; par:loopr_forward_single", "fwd"),
    (1, "2 -> 2 at small angle, a quark pair exchanged: the double and single log set by the colour of the two quarks",
     "the one-loop amplitudes hep-ph/0010212, hep-ph/0201274 (Kirschner-Lipatov's weight C_F - C_R/2, as quoted in arXiv:2610.40823)", "fwd"),
    (1, "the same with massive Z, W in the final state: ln(1 + M^2/|t|)", "Dixon-Kunszt-Signer hep-ph/9803250, "
     "Bern-Dixon-Kosower hep-ph/9708239", "fwd"),
    (1, "2 -> 3 at high energy, one gluon or quark across a gap", "hep-ph/0601117, arXiv:1109.3581", "gap"),
    (1, "2 -> 3 with two gaps: the trajectory of each exchanged gluon or quark at its own t", "hep-ph/0601117, hep-ph/9810215, "
     "arXiv:1109.3581", "gap"),
    (1, "the loop of a heavy quark in an exchanged gluon: (2/3) ln(q^2/m^2) above its mass, 0 below",
     "the one-loop vacuum polarisation; per external gluon hep-ph/0011222", "vp"),
    (1, "a t t~ pair near threshold: pi^2/beta", "Sommerfeld; arXiv:1312.6279", "coul"),
    (1, "each massive quark leg far above its mass, a top in a pair or alone, a b where the model gives it one: "
     "C_F/2 (ln^2(s/m^2) + ln(s/m^2))", "Mitov-Moch hep-ph/0612149", "sud, sud1"),
    (1, "a top with any other coloured leg: the massless logs of 2 p_t.p_j (double logs, small angle, soft gluon)",
     "Catani-Dittmaier-Trocsanyi hep-ph/0011222, Mitov-Moch hep-ph/0612149", "dl, fwd, soft"),
    (1, "constants of these limits (pi^2, Li_2 of the momentum fractions, the form factor's -8 C_F)", "the same papers",
     "not in: they do not grow in the limit; a constant that switches on with a limit makes a step in V/B - U"),
    (1, "2 -> 3 with two gaps: logs of the ratio of the two momentum transfers", "Del Duca-Schmidt hep-ph/9810215",
     "not in: published with a gluon across both gaps only; U holds the logs that grow with the gaps"),
    (1, "a gap that also holds a collinear or soft pair, both strongly ordered", "no paper gives the joint form",
     "not in: U takes the term of the stronger limit; the other's log is left (placed points: up to 0.9 per unit of rapidity)"),
    (1, "2 -> 3 at small angle with a W, or a quark pair, exchanged", "2 -> 2 forms only",
     "not in: no published form with a third final particle"),
    (1, "2 -> 2 and 2 -> 3 at small angle, a top exchanged (b -> W t): C_F ln^2(s/(|t| + m_t^2)) and its single log",
     "Kotsky-Lipatov-Principe-Vyazovsky hep-ph/0207169 eq. 1.3 (the massive quark's trajectory)", "fwd, gap"),
    (1, "a coupling to the top's mass renormalised on shell: -3 C_F ln(Q^2/m_t^2) in V/B per Yukawa coupling of the amplitude (t t~ H; the "
     "longitudinal W pair of a b line that turns into a top)", "arXiv:1103.0621 eq. B.9", "yuk"),
    (1, "a quark collinear to a Z or W far above its mass, outgoing or incoming", "Dixon-Kunszt-Signer hep-ph/9803250 and the splittings above", "coll"),
    (1, "a soft quark beside a gluon, one quark line in all: (C_A - 2 C_F) ln y_qq~ ln y_qg", "the one-loop q q~ g amplitude "
     "(Ellis-Ross-Terrano 1981); arXiv:1910.14038", "softq"),
    (1, "a soft quark with four or more coloured legs", "arXiv:1910.14038, not opened", "not in: the colour of its possible emitters mixes"),
    (1, "a soft gluon off five or more hard coloured legs", "Catani-Grazzini hep-ph/0007142",
     "not in: the pool's colour-correlated Born does not fix the colour of the Born left; no pool has such a process"),
    (1, "a top collinear to a gluon, |2 p_t.p_g| of order m_t^2", "arXiv:2310.06736, not opened", "not in: the massless splitting is used, right for 2 p_t.p_g >> m_t^2"),
    (1, "the Yukawa logs of a Higgs beside a single top, and of a b with its own mass", "arXiv:1103.0621 eq. B.9",
     "not in: the share of the Born that holds the coupling is not in the pools"),
    (1, "a zero of the Born (u d~ -> W+ gamma)", "case by case", "not in: V/B grows like a power there, with a coefficient of the process"),
    (1, "four quarks whose Born mixes gluon and electroweak exchange, at small angle", "pure-QCD forms only",
     "not in: the single log of each coupling order needs that order's own Born, which the pools do not store; the pure-QCD "
     "form is used, and V/B - U still moves by up to 4.8 between 1 and 100 TeV"),
    (1, "a gluon soft against a slow top: the single log set by the top's velocity", "arXiv:1107.4384",
     "not in: U takes the double log, which does not depend on the velocity, and the massless single logs"),
    (1, "power-suppressed logs (m^2/s, |t|/s)", "case by case", "not in: no general closed form"),
    (2, "e+e- -> q q~ g g: the square of the one-loop logs", "Catani hep-ph/9802439", "u2v2_uugg"),
    (2, "a soft gluon and a collinear pair at two loops, all logs and constants",
     "Badger-Glover hep-ph/0405236, scheme of arXiv:2110.07541", "u2v2_uugg"),
    (2, "t t~ near threshold: 1/beta^2, 1/beta, ln beta", "Baernreuther-Czakon-Fiedler arXiv:1312.6279", "u2v2_tt"),
    (2, "t t~ far above threshold: ln^1..4(s/m_t^2) with the small-angle logs and the top's own loop",
     "arXiv:1409.5294, arXiv:1205.3662, arXiv:1508.04137", "u2v2_tt"),
    (2, "g g -> H H: the top-mass log at high energy and the heavy-top constant", "arXiv:2003.03227, arXiv:1703.09252",
     "u2v2_hh"),
    (2, "t t~: the high-energy constants", "arXiv:1312.6279", "not in: this process's own two-loop amplitude, no general result"),
    (2, "e+e- -> q q~ g g: the azimuth of a gluon splitting to gluons", "hep-ph/0405236",
     "not in: needs the spin-correlated Born, which the file does not give"),
    (2, "g g -> H H: the double-triangle term", "arXiv:2003.03227", "not in: this process's own contribution, no general result"),
    (2, "e+e- -> q q~ g g: both gluons soft, or three partons collinear, at once", "none at two loops",
     "not in: no published two-loop form of a double limit; the square of the one-loop logs is in"),
]
