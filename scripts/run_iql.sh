#!/bin/bash
source .venv/bin/activate 

export HF_HOME="/infinite/common/openpi_checkpoints"
export HF_LEROBOT_HOME="/infinite/common/openpi0-dataset"

export WANDB_MODE=offline

CONFIG_NAME=iql_r1
METHOD=exponential
NETWORK_TYPE=hierarchical_q

XLA_PYTHON_CLIENT_MEM_FRACTION=0.8 python scripts/train_iql.py \
    ${CONFIG_NAME} \
    --exp_name test1 \
    --model.method ${METHOD} \
    --model.network_type ${NETWORK_TYPE} \
    --overwrite 
