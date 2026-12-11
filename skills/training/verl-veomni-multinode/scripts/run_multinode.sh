#!/usr/bin/env bash
# VERL 多机 RL 训练脚本模板
#
# 前置条件:
#   1. 已通过 ray_start_multinode.sh 拉起 Ray 集群
#   2. 所有节点模型/数据/checkpoint 路径一致
#   3. 容器启动时已通过 -e 设置 HCCL 端口环境变量
#
# 用法:
#   bash run_multinode.sh
#   bash run_multinode.sh trainer.total_training_steps=1 trainer.val_before_train=False

set +x
set -o pipefail
cd /verl

source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || source /usr/local/Ascend/cann-9.2.1/set_env.sh 2>/dev/null
set -x

# ====== 用户可调参数 ======
NNODES="${NNODES:-2}"
NPUS_PER_NODE="${NPUS_PER_NODE:-8}"

MODEL_TYPE="${MODEL_TYPE:-moe}"

USER_HOME="${USER_HOME:-/home/$USER}"
MODEL_PATH="${MODEL_PATH:-$USER_HOME/Qwen3-30B-A3B}"
TRAIN_FILE="${TRAIN_FILE:-$USER_HOME/gsm8k/train.parquet}"
TEST_FILE="${TEST_FILE:-$USER_HOME/gsm8k/test.parquet}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-$USER_HOME/checkpoint}"
LOG_FILE="${LOG_FILE:-$USER_HOME/multinode_train.log}"

# 并行策略
EP="${EP:-16}"
SP="${SP:-2}"
INFER_TP="${INFER_TP:-4}"
INFER_DP="${INFER_DP:-4}"
INFER_EP="${INFER_EP:-4}"

# 训练参数
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-8}"
ACTOR_LR="${ACTOR_LR:-1e-6}"
ROLLOUT_GPU_MEM_UTIL="${ROLLOUT_GPU_MEM_UTIL:-0.5}"
ROLLOUT_N="${ROLLOUT_N:-4}"

# 序列长度
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-2048}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-4096}"
# ====== 参数结束 ======

mkdir -p "$CHECKPOINT_DIR"

actor_ppo_max_token_len=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))
infer_ppo_max_token_len=$(( (MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH) * 3 ))

export TASK_QUEUE_ENABLE=1
export HCCL_OP_EXPANSION_MODE="AIV"
export VLLM_USE_V1=1
export HCCL_BUFFSIZE=610
export PYTORCH_NPU_ALLOC_CONF=max_split_size_mb:1024
export CUDA_DEVICE_MAX_CONNECTIONS=1

ACTOR_CONFIG=(
    actor_rollout_ref.actor.optim.lr=$ACTOR_LR
    actor_rollout_ref.actor.veomni.param_offload=True
    actor_rollout_ref.actor.veomni.optimizer_offload=True
    actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.use_kl_loss=True
    actor_rollout_ref.actor.kl_loss_coef=0.001
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.use_torch_compile=False
    actor_rollout_ref.actor.veomni.fsdp_size=-1
    actor_rollout_ref.actor.veomni.ulysses_parallel_size=$SP
    actor_rollout_ref.actor.veomni.attn_implementation=eager
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$actor_ppo_max_token_len
)

if [ "$MODEL_TYPE" = "moe" ]; then
    ACTOR_CONFIG+=(
        actor_rollout_ref.actor.veomni.expert_parallel_size=$EP
        actor_rollout_ref.actor.veomni.moe_implementation=fused
    )
fi

python3 -m verl.trainer.main_ppo \
    algorithm.use_kl_in_reward=False \
    algorithm.adv_estimator=grpo \
    data.train_files="$TRAIN_FILE" \
    data.val_files="$TEST_FILE" \
    data.train_batch_size=$TRAIN_BATCH_SIZE \
    data.max_prompt_length=$MAX_PROMPT_LENGTH \
    data.max_response_length=$MAX_RESPONSE_LENGTH \
    data.filter_overlong_prompts=False \
    data.truncation=error \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.use_remove_padding=True \
    "${ACTOR_CONFIG[@]}" \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.data_parallel_size=$INFER_DP \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$INFER_TP \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$infer_ppo_max_token_len \
    actor_rollout_ref.rollout.gpu_memory_utilization=$ROLLOUT_GPU_MEM_UTIL \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.enable_prefix_caching=True \
    actor_rollout_ref.rollout.max_model_len=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH)) \
    actor_rollout_ref.rollout.max_num_batched_tokens=1024 \
    actor_rollout_ref.rollout.max_num_seqs=32 \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.n=$ROLLOUT_N \
    actor_rollout_ref.ref.veomni.param_offload=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$infer_ppo_max_token_len \
    +trainer.use_legacy_worker_impl=disable \
    trainer.critic_warmup=0 \
    trainer.logger=console \
    trainer.project_name=verl_multinode \
    trainer.experiment_name=qwen3_multinode \
    trainer.n_gpus_per_node=$NPUS_PER_NODE \
    trainer.nnodes=$NNODES \
    trainer.save_freq=-1 \
    trainer.default_local_dir="$CHECKPOINT_DIR" \
    trainer.test_freq=-1 \
    trainer.total_training_steps=100 \
    model_engine=veomni \
    trainer.val_before_train=False \
    "$@" \
    2>&1 | tee "$LOG_FILE"

echo "log: $LOG_FILE"
