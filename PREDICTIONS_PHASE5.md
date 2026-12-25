# Predictions for Phase 5: energy-aware drone

Written before any Phase 5 code. Thresholds are not edited afterwards.
Known in advance: the throwaway checks of Phase 0 with a different, simpler 2 kg vehicle.

## Setting
Point mass in the horizontal plane at constant height, generic quadrotor of 2.5 kg, 20 % of the
battery kept in reserve. EVERY vehicle number is an assumption, none was measured: four rotors of
0.19 m radius, induced factor 1.15, profile power 72 W, drag area 0.03 m2, drive efficiency 0.75,
10 W electronics, horizontal thrust up to 4 m/s2, speed up to 20 m/s, battery 400 kJ.
Dynamics: p' = v, v' = u - D(v - wind)/m. Electric power from induced, profile and propulsive power.
Standard leg: 400 m, rest to rest, no-fly circle of 60 m radius centred at (200, 15) m.

## Statements
- D1: least-effort transfer, 100 m in 20 s: the discretized optimum approaches 12 d^2/T^3 = 15 m2/s3
  with order 2 (slope -2 +- 0.1) and is within 0.1 % at 40 steps.
- D2: fastest transfer, 200 m with 12 m/s and 3 m/s2: 20.667 s to 0.1 % with 160 steps.
- D3: linear MPC with the Riccati terminal cost gives the LQR input to 1e-10 at horizons 3 to 20 while
  no limit is active. Without terminal cost, horizon 3, its closed-loop cost is at least 1 % higher.
- D4: straight leg without obstacle, free flight time: the optimizer's energy is within 1 % of a proven
  lower bound and not below it by more than 0.1 %.
- D5: with the flight time fixed at 1.6 times the best one, the energy is at least 20 % higher and the
  path at least 5 % longer than the distance.
- D6: with the no-fly circle, IPOPT ends in two different routes depending on the start, and the proven
  lower bound (shortest path around the circle, speed limited by thrust) reaches 98 % of the best energy.
- D7: on the free-time solution the Hamiltonian built from the solver's multipliers stays within 1 % of
  the hover power around zero, as Pontryagin's principle requires.
- D8: target selection: the MILP equals exhaustive dynamic programming on 100 of 100 random missions.
  Greedy choice is worse than optimal in at least 20 of them and reaches at most 85 % at worst.
- D9: in 40 paired wind trials the energy-aware MPC (8 s horizon) uses less energy than tracking the
  calm-air plan (paired test, p < 0.05), and at most 3 % more than re-planning the whole flight.
- D10: in none of these trials does the MPC enter the no-fly circle by more than 0.5 m.
- D11: without a cost-to-go the same MPC never reaches the target within 120 s (0 of 10 trials).
- D12: in calm air a 2 s horizon costs at least 3 % more energy than an 8 s horizon on the standard leg.
- D13: a whole mission, planned by the MILP with leg energies from a formula and then flown with
  optimized trajectories around the no-fly zone, uses energy within 3 % of the plan.

## Gate for Phase 5
- G1: D1, D2 and both parts of D3 hold: the four checks of the specification.
- G2: a separate simulator, fed only with the planned controls, reproduces the energy of every planned
  trajectory to 0.5 %, its end point to 0.5 m, and finds no no-fly violation above 0.1 m.
- G3: MPC and full trajectory optimization are compared on the same winds in energy, violations and
  solve time per step.
- G4: every vehicle number is marked as an assumption.
- G5: D1 to D13 have been run and reported, whatever the outcome.
