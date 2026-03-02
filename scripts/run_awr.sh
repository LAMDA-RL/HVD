#!/bin/bash
source .venv/bin/activate 

export HF_HOME="/infinite/common/openpi_checkpoints"
export HF_LEROBOT_HOME="/infinite/common/openpi0-dataset"

export WANDB_MODE=offline

CONFIG_NAME=iql_r1
METHOD=exponential
NETWORK_TYPE=hierarchical_q

XLA_PYTHON_CLIENT_MEM_FRACTION=0.8 python scripts/train_awr.py \
    --policy-config \
    pi0_lora_r1_awr \
    --value-config\
    iql_r1 \
    --policy-override \
    exp_name=test_awr \
    --policy-override \
    overwrite=True \
    --value-override \
    pretrained_path=/infinite/common/openpi_checkpoints/iql_r1/test1/0/params 