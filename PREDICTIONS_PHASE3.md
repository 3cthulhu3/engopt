# Predictions for Phase 3: structural design

Written before the Phase 3 code was run. Thresholds are not edited afterwards.
Known in advance from the feasibility runs of Phase 0: the beam without self-weight has 31.47 kg;
the ten-bar truss has local optima at 2295.6 and 2302.8 kg and a lower bound of 1782.4 kg.

## Beam (case A1)
Steel cantilever, 1.5 m, 2 kN at the tip, now with its own weight.
- S1: self-weight raises the optimal mass by 2.5 % to 4 %. (Reason: it added 5.8 % deflection to
  the old design, and mass goes with the square root of that.)
- S2: with self-weight the problem is still convex in log b, log h, so 100 of 100 starts of
  SLSQP, IPOPT and own SQP give the same mass to 1e-6 relative.
- S3: the multiplier of the deflection limit, used as a price, predicts the optimal mass for a
  limit changed by +-10 % to within 0.5 % of the mass.
- S4: a finite-element beam model, written separately, confirms the deflection to 1e-6 relative.
- S5: the rule h <= 3 b is a cautious stand-in for lateral-torsional buckling: replacing it by the
  classical buckling formula with a safety factor of 2 gives a beam at least 10 % lighter.

## Ten-bar truss (case A2)
- T1: SLSQP on the nested form and IPOPT on the simultaneous form both reach 2295.6 kg
  (within 0.1 kg) as their best of 100 starts, the published 5060.85 lb.
- T2: in raw SI units (areas in m2, stresses in Pa, displacements in m) SLSQP reaches either
  known optimum from fewer than half of 100 starts; with scaled variables from at least 95.
- T3: gravity acting on the bars raises the optimal mass by 0.5 % to 4 %.
- T4: if the bars are tubes with radius/thickness 10, the classical optimum buckles in at least one
  bar, and respecting Euler buckling raises the optimal mass by more than 1 %.
- T5: the multiplier of each active constraint of the best design matches the re-solved slope of
  the optimal mass to 1e-3 relative.
- T6: branch and bound raises the proven lower bound of the classical problem to at least 90 % of
  2295.6 kg within a budget of 10 minutes on two cores.

## Gate for Phase 3
- G1: S2 and S4 hold: the beam design is globally optimal by convexity and confirmed independently.
- G2: T1 holds: the published truss optimum is reproduced by two solvers in two formulations.
- G3: every reported design is re-analysed by a method that shares no code with the optimizer's
  model (force method for trusses, finite elements for beams): displacements and stresses agree to
  1e-6 relative and no limit is exceeded by more than 1e-6 relative.
- G4: every claimed lower bound is accompanied by a certificate that the verifier confirms.
- G5: S1 to S5 and T1 to T6 have been run and reported, whatever the outcome.
