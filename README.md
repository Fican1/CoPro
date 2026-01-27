# CoPro (Constrained Projection Policy Optimization)

This repository contains reference implementations for **CoPro**, a constrained policy optimization method described in the accompanying paper (see `doc/`).

## Repository layout

- `CoPro_AnalogGym/`: CoPro for AnalogGym-style black-box analog circuit design (SPICE-in-the-loop).
- `CoPro_ToolCalling/`: CoPro-based tool-calling training code (built on `verl`).
- `doc/`: Paper sources (LaTeX).  

## Quick start

### 1) CoPro_AnalogGym

`CoPro_AnalogGym` runs external SPICE simulations (`ngspice`). See `CoPro_AnalogGym/README.md` for setup.

### 2) CoPro_ToolCalling

See `CoPro_ToolCalling/README.md` (entry script: `CoPro_ToolCalling/verl-CoPro/train_copro.sh`).

## License

This repository is licensed under the Apache 2.0 License. See `LICENSE`.

