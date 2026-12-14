# TORF: Two-stage Odd Residual Flows for Mean-Preserving Probabilistic Time Series Forecasting

**Accepted at AAAI-27 (AAAI Conference on Artificial Intelligence, 2027).**

Kiran Madhusudhanan, Christian Klötergens, Lars Schmidt-Thieme, Vijaya Krishna Yalavarthi

Extended version (full appendices): [arXiv:2608.11114](https://arxiv.org/abs/2608.11114)

---

TORF is a two-stage probabilistic forecaster:

- **Stage 1** (frozen): any point forecaster `f_theta1` (e.g. SimpleTM) supplies the conditional mean `Y_hat = f_theta1(X)`.
- **Stage 2**: a conditional normalizing flow models the residual `epsilon = Y - Y_hat`, built from an odd, sign-preserving spline transform (**ROSS**) and a scale-only affine layer (**LSL**). Because every transform in the stack is strictly odd, `E[epsilon|X] = 0` holds by construction, so `Y_hat` is *exactly* the predictive mean — no sampling needed to obtain it.

## Where the model lives

| File | Contents |
|---|---|
| `probts/model/forecaster/prob_forecaster/torf.py` | `TORF` forecaster, `ContextEmbedding` (Eq. 6) |
| `probts/model/nn/prob/spline.py` | `LSL` (Eq. 11–13), `ROSS`/`SplineNet` (Eq. 7–10), `TORFFlow` (Eq. 5, 7–14), `TORFMixtureFlow` (Eq. 26–30) |
| `probts/model/nn/prob/rlspline.py` | rational-quadratic spline kernel |
| `probts/model/nn/prob/RNVPFlow.py` | `RealNVPFlow`, the "w RealNVP" / "w OddRealNVP" ablations |
| `probts/utils/evaluator.py` | CRPS, NMAE (`ND`), Energy Score |
| `hyperparameters.csv` | tuned hyperparameters + data paths for all 44 dataset/horizon settings |

Note: the TORF config files are still named `mixerspline.yaml` for historical
reasons; their `class_path` points at the `TORF` class.

## Setup

```bash
conda create -n torf python=3.10 -y
conda activate torf
pip install -r requirements.txt
```
run every command from the repository root so that `probts/` is importable
(or set `PYTHONPATH=$PWD`).


- The paper's results were produced with **Python 3.10 and PyTorch 2.13**.
  `requirements.txt` keeps a permissive torch range so installs resolve
  broadly; pin `torch==2.13.*` to match the reported setup exactly.
- **numpy must be < 2.0** (already pinned). A numpy 2.x environment fails at
  import with a pandas binary-incompatibility error.
- All configs request a GPU (`accelerator: gpu`, `devices: 1`). To run on CPU,
  append `--trainer.accelerator cpu` to any command below.

## Datasets

All datasets are taken **unchanged from [K²VAE](https://github.com/decisionintelligence/K2VAE)**
(Wu et al., ICML 2025), i.e. the same pre-processed benchmark data, and are
available from there:

- [Google Drive](https://drive.google.com/drive/folders/1l0c4H57xYKKQQ5Tm7kd4C8M2nCepky-y?usp=sharing)
- [Baidu Cloud](https://pan.baidu.com/s/1eyJvwnPx595nlJzYIzLAJA?pwd=0525)

Datasets are **not** shipped with this repository. Download them from one of
the links above and place them under `./datasets`, or use the helper script:

```bash
bash scripts/prepare_datasets.sh ./datasets
```

Expected layout (see the `data_path` column of `hyperparameters.csv`):

| Dataset | Path under `./datasets` |
|---|---|
| ETTh1/ETTh2/ETTm1/ETTm2 | `ETT-small/ETT{h1,h2,m1,m2}.csv` |
| Electricity-L | `electricity/electricity.csv` |
| Traffic-L | `traffic/traffic.csv` |
| Exchange-L | `exchange_rate/exchange_rate.csv` |
| Weather-L | `weather/weather.csv` |
| ILI-L | `illness/national_illness.csv` |
| `*_nips` (short-term) | fetched by GluonTS |

## Stage-1 checkpoints

TORF conditions on a **pretrained, frozen** Stage-1 point forecaster. A
Stage-1 directory must be laid out as:

```
<path>/ckpt/epoch=<n>-val_ND=<score>.ckpt
<path>/logs/<basename of path>/fit/config.yaml
```

The log directory has to be named exactly like the checkpoint directory —
`torf.py` derives it with `first_stage_trained_path.split('/')[-1]`. The
checkpoint with the **lowest** `val_ND` in the filename is selected.

**This repository ships one Stage-1 checkpoint**, for ETTm1 long-term
(context 96, horizon 96). TORF is model agnostic to any first stage model.

```
first_stage_checkpoints/14_otherdatasets_mse_simpletm_best/ettm1_SimpleTM_mse_CTX96_PRED96_seed0_mse
```

Every other dataset/horizon needs a Stage-1 model you train yourself or pre-trained.

### Training your own Stage-1 model

```bash
python run_simple.py --config config/ltsf/<dataset>/simpletm.yaml \
  --data.data_manager.init_args.dataset <dataset> \
  --data.data_manager.init_args.context_length <L> \
  --data.data_manager.init_args.prediction_length <H> \
  --trainer.default_root_dir ./results/stage1_<dataset>
```

The run creates a tag directory inside `default_root_dir`, named
`<dataset>_<Model>_<loss>_CTX<L>_PRED<H>_seed<n>_<loss>` — for example
`ettm1_SimpleTM_mse_CTX96_PRED96_seed0_mse`. Pass **that inner directory**
(not `default_root_dir`) to Stage 2:

```bash
--model.forecaster.init_args.first_stage_trained_path \
    ./results/stage1_ettm1/ettm1_SimpleTM_mse_CTX96_PRED96_seed0_mse
```

It already has the required `ckpt/` and `logs/<same name>/fit/config.yaml`
layout, so no manual rearranging is needed. Passing the wrong level raises an
error naming the config path it expected.


## Quickstart: ETTm1 long-term, H=96

This is the one setting that runs end to end from a fresh clone, because its
Stage-1 checkpoint is included.

### Step 1 — get the data

ETTm1 is the only dataset the quickstart needs:

```bash
bash scripts/prepare_datasets.sh ./datasets
# afterwards ./datasets/ETT-small/ETTm1.csv must exist
```

### Step 2 — two-minute wiring check (CPU, no GPU needed)

Run this first to confirm your environment, the data path and the Stage-1
checkpoint all work, before committing to a full run:

```bash
python run_simple.py --config config/ltsf/ettm1/mixerspline.yaml \
  --data.data_manager.init_args.dataset ettm1 \
  --data.data_manager.init_args.context_length 96 \
  --data.data_manager.init_args.prediction_length 96 \
  --model.forecaster.init_args.first_stage_trained_path \
      first_stage_checkpoints/14_otherdatasets_mse_simpletm_best/ettm1_SimpleTM_mse_CTX96_PRED96_seed0_mse \
  --trainer.accelerator cpu --trainer.devices 1 --trainer.max_epochs 1 \
  --trainer.limit_train_batches 2 --trainer.limit_val_batches 2 \
  --trainer.limit_test_batches 2 \
  --data.batch_size 8 --data.test_batch_size 8 --data.num_workers 0 \
  --model.num_samples 20 \
  --trainer.default_root_dir ./results/smoke
```

### Step 3 — the full run

```bash
python run_simple.py --config config/ltsf/ettm1/mixerspline.yaml \
  --data.data_manager.init_args.dataset ettm1 \
  --data.data_manager.init_args.context_length 96 \
  --data.data_manager.init_args.prediction_length 96 \
  --seed_everything 0 \
  --model.forecaster.init_args.first_stage_trained_path \
      first_stage_checkpoints/14_otherdatasets_mse_simpletm_best/ettm1_SimpleTM_mse_CTX96_PRED96_seed0_mse
```

Or via the convenience script, which wraps the same call:

```bash
bash scripts/ettm1_L/04_torf_pretrained.sh
```

The config already carries this setting's tuned hyperparameters
(`learning_rate: 7.15e-4`, `weight_decay: 7.98e-3`, `flow_hidden_dim: 256`,
`num_flow_layers: 8`, `num_bins: 32`, `kernel_factor: 4`). Note the config sets
`seed_everything: 1`, so pass `--seed_everything` explicitly; the paper averages
seeds `{0,1,2,3,4}`.

### Where results land

Under `<default_root_dir>/<dataset>_TORF_flow_CTX96_PRED96_seed<n>_flow/`:

| Path | Contents |
|---|---|
| `horizons_results.csv` | per-horizon test metrics |
| `summary.json` | full metric dump |
| `ckpt/` | best checkpoint, selected by `val_CRPS` |
| `logs/.../fit/config.yaml` | the resolved config for that run |

To run a different horizon or dataset, see **Reproducing the paper** below —
you will need the matching row from `hyperparameters.csv` and a Stage-1
checkpoint for that setting.

## Reproducing the paper

1. **Hyperparameters.** `hyperparameters.csv` holds the Optuna-selected values
   for all 44 dataset/horizon settings, taken from the appendix tables:
   `learning_rate`, `weight_decay`, `flow_hidden_dim` (`C_hid`),
   `num_flow_layers` (`K`), `num_bins` (`N_b`) and `kernel_factor` (`k_f`).
   The Conv1D kernel size is not tuned directly; it is derived as
   `k = floor(H / k_f) + 1`.

   Each `config/<side>/<dataset>/mixerspline.yaml` is already set to the tuned
   values **for the horizon it declares** (96 for long-term, 36 for ILI, 24 for
   short-term, 30 for Exchange-S). For any other horizon, override the
   hyperparameters from `hyperparameters.csv` on the command line, e.g.:

   ```bash
   python run_simple.py --config config/ltsf/ettm1/mixerspline.yaml \
     --data.data_manager.init_args.prediction_length 336 \
     --model.forecaster.init_args.num_flow_layers 8 \
     --model.forecaster.init_args.num_bins 32 \
     --model.forecaster.init_args.flow_hidden_dim 512 \
     --model.forecaster.init_args.kernel_factor 4 \
     --model.learning_rate 3.09e-05 --model.weight_decay 1.07e-06 \
     --model.forecaster.init_args.first_stage_trained_path <your stage-1 run>
   ```

2. **Seeds.** Every selected configuration was retrained and evaluated with
   five seeds `{0,1,2,3,4}`; the paper reports mean and standard deviation
   across them. Use `--seed_everything <s>`.

3. **Optimizer.** AdamW with the tabulated weight decay.

4. **Epochs.** The configs set `max_epochs: 50` together with
   `limit_train_batches: 100`, so one "epoch" is 100 batches rather than a full
   pass over the data. Note that `scripts/*/04_torf_pretrained.sh` overrides
   this to 30 epochs; the config value is what the shipped configuration
   specifies, and the two have not been reconciled.

5. **K = 0 settings.** Optuna selected `K = 0` for five settings (ETTh1-L
   H=720, Exchange-L H=192, Exchange-S H=30, ILI-L H=24, ILI-L H=48). With
   `K = 0` no ROSS block is applied and TORF provably reduces to a conditional
   Gaussian, i.e. the MVE-2S baseline. This is expected, not a misconfiguration.

## TORF variants

Two `model.forecaster.init_args` flags select the Stage-2 transform family:

| # | Variant | `flow_type` | `odd_symmetric` |
|---|---|---|---|
| 0 | **TORF** (default) | `spline` | `true` |
| 1 | TORF w Spline (non-odd) | `spline` | `false` |
| 2 | TORF w RealNVP (non-odd) | `realNVP` | `false` |
| 3 | TORF w OddRealNVP | `realNVP` | `true` |
| 4 | TORF w Mixture splines | `mix_of_spline` | `true` |

Further ablation switches:

| Ablation | Flag |
|---|---|
| TORF-1S (no two-stage decomposition) | `--model.forecaster.init_args.is_residual_prediction false` |
| w/o CNN-ROSS (MLP instead of Conv1D SplineNet) | `--model.forecaster.init_args.mlp_network true` |
| MVE-2S (equivalently, K=0) | `--model.forecaster.init_args.num_flow_layers 0` |

These flags are read only by the `TORF` class (`mixerspline.yaml`); they are
ignored by `simpletm`/`itransformer`/`k2vae`.

The two `realNVP` variants are noticeably slower per batch than the
spline-based ones, and can report very large NLL values for the first few
steps before the scale parameters settle — normal for an under-trained
affine-coupling flow, not a crash.


## Citation

```bibtex
@inproceedings{madhusudhanan2027torf,
  title     = {Two-stage Odd Residual Flows for Mean-Preserving Probabilistic
               Time Series Forecasting},
  author    = {Madhusudhanan, Kiran and Kl{\"o}tergens, Christian and
               Schmidt-Thieme, Lars and Yalavarthi, Vijaya Krishna},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgments and license

This codebase builds on [ProbTS](https://github.com/microsoft/ProbTS) and
includes SimpleTM, iTransformer and
[K²VAE](https://arxiv.org/pdf/2505.23017) (Wu et al., ICML 2025) as comparison
models and Stage-1 backbones. We thank the respective authors for making their
code available.

Released under the MIT License (`LICENSE`). Third-party components retain their
own licenses.
