"""Every known general one- and two-loop QCD result on V/B that this project found (loop_r step 30; Joaquin 2026-12-23,
D966: "I asked you to build U out of known general results for 1 loop and 2 loop"), its source, and whether U holds it.
General: a logarithm, or a power such as 1/beta, that the theory fixes for a whole class of processes in a limit. The list
is what the named papers and docs/results.tex give; it is not a proof that no other result exists.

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
     "Fadin-Lipatov; hep-ph/0601117; hep-ph/0109028, hep-ph/0201240; par:loopr_forward_single", "fwd"),
    (1, "2 -> 2 at small angle, a quark pair exchanged: the double and single log set by the colour of the two quarks",
     "Kirschner-Lipatov; arXiv:2610.40823; hep-ph/0010212, hep-ph/0201274", "fwd"),
    (1, "the same with massive Z, W in the final state: ln(1 + M^2/|t|)", "Dixon-Kunszt-Signer hep-ph/9803250, "
     "Bern-Dixon-Kosower hep-ph/9708239", "fwd"),
    (1, "2 -> 3 at high energy, one gluon or quark across a gap", "Fadin-Lipatov; hep-ph/0601117; hep-ph/9810215", "gap"),
    (1, "the loop of a heavy quark in an exchanged gluon: (2/3) ln(q^2/m^2) above its mass, 0 below",
     "the one-loop vacuum polarisation; hep-ph/0612149, arXiv:0704.3582", "vp"),
    (1, "a t t~ pair near threshold: pi^2/beta", "Sommerfeld; arXiv:1312.6279", "coul"),
    (1, "a t t~ pair far above threshold: C_F ln^2(s/m_t^2) and C_F ln(s/m_t^2)", "Mitov-Moch hep-ph/0612149", "sud, sud1"),
    (1, "constants of these limits (pi^2, Li_2 of the momentum fractions, the form factor's -8 C_F)", "the same papers",
     "not in: they do not grow in the limit; a constant that switches on with a limit makes a step in V/B - U"),
    (1, "2 -> 3 with two gaps", "Del Duca-Schmidt hep-ph/9810215",
     "not in: published in closed form only for gluons across both gaps with a gluon between them (one pool here, "
     "b g -> b g g); with a quark across a gap the middle vertex is not. The pools hold no such event"),
    (1, "a gap that also holds a collinear or soft pair, both strongly ordered", "no paper gives the joint form",
     "not in: U takes the term of the stronger limit; the other's log is left"),
    (1, "2 -> 3 at small angle with a W, or a quark pair, exchanged", "2 -> 2 forms only",
     "not in: no published form with a third final particle"),
    (1, "a top quark exchanged at small angle (b b~ -> W+ W-)", "none found",
     "not in: no published closed form; the massless quark's term is kept there"),
    (1, "four quarks whose Born mixes gluon and electroweak exchange, at small angle", "pure-QCD forms only",
     "not in: the single log of each coupling order needs that order's own Born, which the pools do not store; the pure-QCD "
     "form is used, and V/B - U still moves by up to 4.8 between 1 and 100 TeV"),
    (1, "a t t~ pair with further coloured particles", "Catani-Dittmaier-Trocsanyi hep-ph/0011222",
     "not in: needs the massive legs' colour correlations; loop_factor refuses such a process"),
    (1, "power-suppressed logs (m^2/s, soft quarks, |t|/s)", "case by case", "not in: no general closed form"),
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
]
