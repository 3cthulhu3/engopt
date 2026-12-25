# Predictions for Phase 6: advanced topics

Written before any Phase 6 code. Thresholds are not edited afterwards.
Known in advance: the results of Phases 3 to 5, and from the literature the best published catalogue
design of the ten-bar truss, 5490.74 lb (2490.56 kg), reported by several heuristic methods without proof.

## Topic E: truss from catalogue sizes
Question: what does a catalogue cost, and can the best catalogue design be proven?
Baseline: the continuous optimum rounded up.
Ten-bar truss of Phase 3 (100 kip at nodes 2 and 4, 25 ksi, 2 in). Areas from the published list of 42
sizes from 1.62 to 33.5 in2 (table in arXiv 2309.06045). Continuous areas are limited to the same range.
- E1: the continuous optimum rounded up to the next size is feasible and at least 3 % heavier than the
  best catalogue design.
- E2: as a mixed-integer linear program HiGHS finds 2490.56 kg (to 0.01 %) and proves within 30 minutes
  that nothing in the catalogue is lighter.
- E3: an own branch and bound, sharing no solver code with HiGHS' tree search, proves the same optimum.
- E4: the best catalogue design is 3 to 8 % heavier than the best continuous one in the same range.
- E5: local search (steepest descent over changes of one bar or two bars) from 100 random feasible
  designs ends in the proven optimum in fewer than half of the runs.
- E6: for cantilevers of 1, 2 and 3 bays (loads scaled so that the catalogue suffices) the HiGHS solution
  time rises at least fivefold from 1 to 2 and at least tenfold from 2 to 3 bays, or hits one hour.

## Topic F: insulation under uncertainty
Question: what does it cost to keep the foam below its limit when the data are uncertain, and does an
uncertain heat price change the design?
Baseline: the Phase 4 optimum (108 mm wool, 73 mm foam, no margin).
Uncertain and independent, ranges ASSUMED: wool conductivity +-10 %, foam conductivity +-10 %, pipe
250 +-5 C, air 20 +-10 C. Heat price 0.04 to 0.16 EUR/kWh. All prices remain placeholders.
- F1: under uniform random data the Phase 4 design exceeds 120 C in 40 to 60 % of the cases.
- F2: the hottest case is a corner that follows from monotonicity (wool +, foam -, pipe +, air +).
  A numerical search over the whole box finds nothing hotter (0.01 K), for 20 random designs.
- F3: the design that is safe in the whole box costs less than 3 % more than the Phase 4 optimum at
  nominal data, and remains cheaper than wool alone.
- F4: allowing 1 % violations instead of none saves less than 1 % of the cost.
- F5: designs made safe for 100 random cases violate the limit in 0.5 to 1.5 % of new cases on average
  (200 repeats; theory: 1/101), and 30 to 45 % of these designs violate it in more than 1 %.
- F6: minimizing the expected cost over a random heat price gives the design for the mean price
  (0.1 mm). The design with the smallest largest regret has a regret below 2 % of the cost.

## Topic L: differentiating through an optimizer, with a small learning example
Question: is it worth differentiating an optimal solution, compared with solving again?
Baselines: finite differences for sensitivities; no terminal cost, the Riccati terminal cost and a
derivative-free search for learning.
Learning example: two masses joined by a spring, force on the first one, |u| <= 1, MPC with a horizon of
3 steps. The terminal cost (10 numbers) is trained by gradients through the QP on 100 starts and judged
on 1000 others. Reference: the constrained problem solved over a long horizon.
- L1: the implicit derivatives of the insulation design with respect to eight data agree with central
  differences of re-solved problems to 1e-4 relative.
- L2: where the temperature limit stops being active, the derivative of the wool thickness with respect
  to the limit jumps, and the one-sided differences disagree by more than 10 %.
- L3: the trained terminal cost removes at least 80 % of the excess cost of the MPC without one, on the
  held-out starts.
- L4: it is cheaper than the Riccati terminal cost by at least 0.5 % on the held-out starts, because the
  Riccati cost ignores the force limit.
- L5: Nelder-Mead needs at least three times as many simulated closed loops as the gradient method to
  come within 1 % of the same training cost.
- L6: on starts twice as large, never seen in training, the trained controller's excess over the
  reference is at least twice that on the held-out starts.

## Gate for Phase 6
- G1: each topic answers its question against its baseline.
- G2: every reported truss passes the force-method check, every insulation design the finite-volume
  model (0.1 K, 0.1 %), every sensitivity a finite-difference check away from kinks.
- G3: the claim of a proven catalogue optimum rests on two different tree searches with the same result.
- G4: every range, price and catalogue has a named source or is marked as assumed.
- G5: E1 to L6 have been run and reported, whatever the outcome.
