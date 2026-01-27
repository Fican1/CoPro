# CoPro_AnalogGym

CoPro for AnalogGym-style black-box analog circuit optimization (SPICE-in-the-loop).

## What it runs

- Environment: `AMP_PFC.py` (`AMPPFCEnv`) evaluates a design by running external SPICE simulations.
- Objectives (paper alignment):
  - maximize `FOML`, maximize `FOMS`, minimize `Active Area`
  - internal minimization vector: `[-FOML, -FOMS, Active Area]`
- Hard constraint:
  - phase margin must be within `[45, 90]` degrees (reported as `violation` in the optimizer)

## Setup

1) Install `ngspice` and make sure it is available on `PATH`.
2) Create a Python environment (Python 3.9+ recommended).
3) Install dependencies:
   - `pip install -r CoPro_AnalogGym/requirements.txt`

`torch-geometric` installation depends on your PyTorch/CUDA version; follow the official install instructions.

## Run

From repo root:

- `python CoPro_AnalogGym/main_train.py --steps 200 --group_size 8 --device cpu`

Model checkpoints are saved under `CoPro_AnalogGym/saved_weights/` by default.

