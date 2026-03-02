source .venv/bin/activate

CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.8 uv run scripts/serve_policy.py \
    --port 8000 \
    policy:checkpoint \
    --policy.config=pi0_aloha_pick_and_place \
    --policy.dir=/infinite/common/openpi_checkpoints/pi0_aloha_pick_and_place/10000

