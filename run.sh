#!/usr/bin/env bash
# Generic, editable run script. Change the variables below to run any of the
# 4 kept models (simpletm, itransformer, mixerspline [=TORF], k2vae) on any
# dataset -- and, for TORF, any of the 5 variants described in the README's
# "TORF variants" section.

export CUDA_VISIBLE_DEVICES=0

SIDE=ltsf             # ltsf (long-term) or stsf (short-term)
MODEL=mixerspline      # simpletm | itransformer | mixerspline (TORF) | k2vae
DATASET=ettm1
CTX_LEN=96
PRED_LEN=96
EPOCHS=50
SEED=0

DATA_DIR=./datasets
LOG_DIR=./results

# --- TORF variant selection (only used when MODEL=mixerspline) ---
# See README "TORF variants" for the exact combination per variant:
#   0. TORF                     -> FLOW_TYPE=spline        ODD_SYMMETRIC=true
#   1. TORF w Spline (non-odd)  -> FLOW_TYPE=spline        ODD_SYMMETRIC=false
#   2. TORF w RealNVP (non-odd) -> FLOW_TYPE=realNVP       ODD_SYMMETRIC=false
#   3. TORF w OddRealNVP        -> FLOW_TYPE=realNVP       ODD_SYMMETRIC=true
#   4. TORF w Mixture splines   -> FLOW_TYPE=mix_of_spline ODD_SYMMETRIC=true
FLOW_TYPE=spline
ODD_SYMMETRIC=true

# Long-term datasets (context=96, except illness_ltsf which uses 36):
# ['etth1', 'etth2', 'ettm1', 'ettm2', 'electricity_ltsf', 'traffic_ltsf', 'exchange_ltsf', 'illness_ltsf', 'weather_ltsf']
#
# Short-term datasets (context=24, except exchange_rate_nips which uses 30):
# ['etth1', 'etth2', 'ettm1', 'ettm2', 'electricity_nips', 'solar_nips', 'traffic_nips', 'exchange_rate_nips']
#
# NOTE: always explicitly set CTX_LEN/PRED_LEN above to match the dataset.

# TORF (mixerspline) conditions on a pretrained Stage-1 SimpleTM checkpoint.
# This derives the path from the variables above -- override FIRST_STAGE_PATH
# directly below if you trained your own Stage-1 checkpoint elsewhere.
if [ "$SIDE" = "ltsf" ]; then
  CKPT_ROOT=14_otherdatasets_mse_simpletm_best
else
  CKPT_ROOT=19_simpletm_mse_stsf_best
fi
FIRST_STAGE_PATH=first_stage_checkpoints/${CKPT_ROOT}/${DATASET}_SimpleTM_mse_CTX${CTX_LEN}_PRED${PRED_LEN}_seed0_mse

EXTRA_ARGS=()
if [ "$MODEL" = "mixerspline" ]; then
  EXTRA_ARGS=(
    --model.forecaster.init_args.flow_type "${FLOW_TYPE}"
    --model.forecaster.init_args.odd_symmetric "${ODD_SYMMETRIC}"
    --model.forecaster.init_args.first_stage_trained_path "${FIRST_STAGE_PATH}"
  )
fi

# run pipeline with train and test
python run_simple.py --config config/${SIDE}/${DATASET}/${MODEL}.yaml --seed_everything ${SEED} \
    --data.data_manager.init_args.path ${DATA_DIR} \
    --trainer.default_root_dir ${LOG_DIR} \
    --data.data_manager.init_args.dataset ${DATASET} \
    --data.data_manager.init_args.split_val true \
    --trainer.max_epochs ${EPOCHS} \
    --data.data_manager.init_args.context_length ${CTX_LEN} \
    --data.data_manager.init_args.prediction_length ${PRED_LEN} \
    "${EXTRA_ARGS[@]}" \
    "$@"
