#!/user/bin/bash 
source .venv/bin/activate

export HF_HOME="/infinite/common/openpi_checkpoints"
export HF_LEROBOT_HOME="/infinite/common/openpi0-dataset"

CONFIG_NAME=iql_r1
NUM_EPISODES=1
REPO_ID=task_all_test

EXP_NAME=task_all_test

python examples/r1/convert_r1_data_to_lerobot_rl.py \
    --raw_dirs \
    "/infinite/common/r1-dataset/rollout_1-1_joylo_no_depth" \
    "/infinite/common/r1-dataset/rollout_1-2_joylo_no_depth" \
    --tasks \
    "pick the pen and put it into the box" \
    "pick the cup and put it into the coaster" \
    --num_episodes ${NUM_EPISODES} \
    --repo_id ${REPO_ID} \
    --no_push_to_hub  \
    --success_only

python scripts/compute_rl_norm_stats.py --config-name ${CONFIG_NAME}
