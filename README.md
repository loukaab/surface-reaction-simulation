# Langmuir-Hinshelwood Surface Reaction Simulation

Interactive pygame simulation of a heterogeneous catalytic sequence:

```text
A + * <-> A*
A*    -> B*
B*    -> B + *
```

The stochastic model uses Brownian free particles and discrete surface sites on
one or more circular catalyst particles. Live free-A/free-B counts are plotted
with matplotlib and overlaid with a deterministic Langmuir-Hinshelwood RK4
mean-field model.

## Run

```powershell
python surface_reaction_sim.py
```

## Controls

- Space: play/pause
- R: reset using the current reset-only values
- F or F11: fullscreen toggle
- Drag open simulation space: pan camera
- Mouse wheel over simulation space: zoom camera

The left panel contains sliders for simulation steps per second, starting A
particle count, catalyst particle count, and the kinetic parameters `k_ads`,
`k_-ads`, `k_rxn`, and `k_des_B`. Catalyst count changes are applied only after
reset so the active geometry does not change mid-run.

## Smoke Test

```powershell
python surface_reaction_sim.py --headless-smoke
```

This runs the stochastic model without opening a window and checks particle/site
mass balance.
