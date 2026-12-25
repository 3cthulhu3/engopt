# Engineering cases

Every case is a model for study. None is a basis for construction, a purchase or a flight. Default values marked *assumed* are placeholders.

## Cantilever beam (`models.beam`)

| | |
| --- | --- |
| Formulation | least mass; variables log b, log h; limits on stress, tip deflection, h/b or lateral buckling |
| Assumptions | Euler–Bernoulli bending, self-weight included, no shear, solid rectangle |
| Class | convex in the logarithms, so a KKT point is the global optimum |
| Algorithms | SLSQP; own SQP agrees |
| Reference | closed form without self-weight |
| Check | finite elements and a separate buckling model, `verify_structures` |
| Sensitivity | +1 % length: +2.57 % mass; +1 % load: +0.49 % |
| Data | *assumed*: load, length, limits |
| Limits | end conditions and load height on the section are idealized |

## Ten-bar truss (`models.truss`, `global_truss`, `catalogue`)

| | |
| --- | --- |
| Formulation | least mass; bar areas, or areas and displacements; limits on stress, displacement, smallest area, optionally gravity and tube buckling |
| Assumptions | pin joints, linear elasticity, one load case for the bound |
| Class | non-convex; with catalogue sizes a mixed-integer linear program |
| Algorithms | SLSQP from several starts, then `truss_lower_bound` or `tree_search` |
| Reference | published optima 5060.85 lb and 5490.74 lb (catalogue) |
| Check | force method, `verify_structures.check_truss`; certificate without solver, `verify_bound` |
| Sensitivity | +1 % load: +0.99 %; +1 % allowed stress: −0.02 % |
| Data | published benchmark; *assumed*: tube ratio |
| Limits | the cost of the bound grows exponentially with the number of redundant bars |

## Pipe insulation (`models.insulation`, `robust`)

| | |
| --- | --- |
| Formulation | least cost over ten years; thickness of wool and foam; the foam must stay below 120 °C |
| Assumptions | steady state, one dimension, dry materials, natural convection and radiation |
| Class | non-convex, two local optima can compete |
| Algorithms | SLSQP or IPOPT, also from thick wool with almost no foam; `cheapest_safe` for uncertain data |
| Reference | grid of 1 mm |
| Check | finite volumes, `verify_heat`; proven bound, `insulation_lower_bound` |
| Sensitivity | +1 % heat price: +0.72 % cost; wool 10 % worse: foam 5.5 K too hot |
| Data | conductivities from two data sheets; *assumed*: all prices, discount rate, emissivity, uncertainty ranges |
| Limits | the foam law above 50 °C is extrapolated; no joints, ageing or moisture |

## Drone (`models.drone`, `routing`, `flight_control`)

| | |
| --- | --- |
| Formulation | least energy of a leg; choice of targets within a battery limit; feedback in wind |
| Assumptions | point mass at constant height, momentum theory for the rotors |
| Class | optimal control turned into a nonlinear program; routing as an integer program |
| Algorithms | CasADi with IPOPT, HiGHS |
| Reference | exact formula for a leg, `Quadrotor.leg`; enumeration for the routing |
| Check | separate simulation, `verify_flight` |
| Sensitivity | +1 % distance: +0.87 % energy; +1 % mass: +0.51 % |
| Data | *assumed*: every vehicle number, the wind, the missions |
| Limits | no attitude, no climbing, no voltage sag, wind measured perfectly |
