# CoPro Tool Calling (verl)

This folder contains the **CoPro** tool-calling RL training pipeline built on `verl`.
The repository is trimmed to keep only what is needed to run **CoPro**.

## Installation
Install dependencies (adjust CUDA / Torch versions to your environment):

```bash
pip install -r requirements.txt
pip install -e .
```

Notes:
- This code targets `vllm==0.6.3` (see `requirements.txt`).
- `flash-attn` is optional but recommended for speed if your environment supports it.
- If you enable W\&B logging, install `wandb` separately and set `WANDB_API_KEY`.

## Dataset
The example dataset is included under `dataset/rlla_4k` as `train.parquet` / `test.parquet`.

## Training
Run CoPro training:

```bash
bash train_copro.sh
```

Optional environment variables:
- `HF_TOKEN`: if your base model requires authentication.
- `WANDB_API_KEY`: only needed if you enable W\&B logging (the default script logs to console only).

## Implementation notes
CoPro is enabled via `algorithm.adv_estimator=copro` and uses a projection-style actor loss driven by per-sample weights `copro_q` computed in the trainer.
