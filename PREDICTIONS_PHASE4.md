# Predictions for Phase 4: two-layer pipe insulation

Written before any Phase 4 code. Thresholds are not edited afterwards.
Known in advance: the Phase 0 check, which used an assumed conductivity law (foam at 144.6 C with the
baseline design). The numbers below refer to new, sourced material data and are not known yet.

## Setting
Pipe 114.3 mm outside diameter at 250 C, still air at 20 C, mineral wool inside, polyurethane foam
outside, one metre of pipe, steady state.
- Wool: ProRox PS 960 data sheet PDS 017 (EN ISO 8497), 0.040 / 0.046 / 0.054 / 0.064 / 0.077 / 0.092 /
  0.112 W/mK at 50 / 100 / 150 / 200 / 250 / 300 / 350 C.
- Foam: Kingspan LOGSTOR brochure 11/2024, 0.022 W/mK at -20 C and 0.027 at 50 C, straight line,
  extrapolated to 120 C. Limit for continuous use: 120 C.
- Placeholder prices, not sourced: wool 250 EUR/m3, foam 400 EUR/m3, jacket 25 EUR/m2,
  heat 0.08 EUR/kWh, 8000 h a year, 10 years at 5 %.
- Models: "baseline" has both conductivities at 50 C and a surface coefficient of 10 W/m2K;
  "surface" adds natural convection (Churchill-Chu) and radiation (emissivity 0.9);
  "full" adds both temperature-dependent conductivities.

## Statements
- B1: the baseline optimum, put into the full model, exceeds 120 C at the foam by 10 to 30 K.
- B2: the detailed surface model moves each optimal thickness by less than 2 mm and the cost by less
  than 0.5 %.
- B3: the optimal cost in the full model is at least 10 % above the baseline's.
- B4: constant conductivities taken at the mean temperature of each layer reproduce the full model:
  thicknesses to 3 mm, and the interface temperature of that design in the full model to 2 K.
- B5: in scaled variables SLSQP and IPOPT reach the same cost (1e-6 relative) from 100 of 100 starts,
  and branch and bound proves at least 99.9 % of it.
- B6: the temperature limit is active, and its multiplier matches the re-solved slope to 1e-3.
- B7: leaving the foam out (wool only, no temperature limit) costs less than 5 % more than the best
  two-layer design, or is even cheaper.
- B8: for a thin tube below the critical radius k/h, a local solver started at zero thickness stays
  there and the point passes the test for a local minimum, although thick insulation is cheaper.
- B9: for a heat price changed by +-10 %, the change of the optimal cost follows from the heat loss of
  the old design alone (envelope theorem) to within 0.5 % of the cost.
- B10: if the real wool conducts 10 % more than the data sheet says, the foam of the full-model
  optimum exceeds its limit by 3 to 7 K.

## Gate for Phase 4
- G1: a grid search with 1 mm spacing finds nothing cheaper than the optimizer's design and comes
  within 0.1 % of its cost.
- G2: a separate finite-volume heat model confirms interface temperature (0.1 K) and heat loss (0.1 %)
  of every reported design, and its energy balance closes to 1e-6.
- G3: every material value has a named source; every price is marked as a placeholder.
- G4: B1 to B10 have been run and reported, whatever the outcome.
