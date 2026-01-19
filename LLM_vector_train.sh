#!/bin/bash
#!/bin/bash



PATH_PRE="./"

DATA_NAME="Qwen2.5-14B-Instruct_train_fold_72b_choice_extra_q75_from_best_25_same_as_GPT_without_500_mining_res"  # 1
DOC_NAME="doc"
DATA_DIR=${PATH_PRE}/data/
MODEL_USE="Qwen2.5-14B-Instruct_v1"  # 2
ZERO_STAGE=2
OUTPUT=${PATH_PRE}/${MODEL_USE}_qlora_rerun
# CKPT="eedi-ckpt-for-auto/Qwen2.5-14B-Instruct_86_EXTRA_orgMIS_qlora_rerun/epoch_29_model"
       # --resume_from_checkpoint ${CKPT} \
# 812_5_224_128_40

#模型地址
MODEL_PATH=Qwen2.5-14B-Instruct
mkdir -p ${OUTPUT}
echo ${ZERO_STAGE}
echo ${OUTPUT}

MASTER_PORT=$(shuf -n 1 -i 10000-65535)
echo ${MASTER_PORT}
deepspeed  --master_port ${MASTER_PORT}  --include localhost:0,1,2 LLM_vector_train.py \
       --extra_data False \
       --tensorboard_name ${MODEL_USE} \
       --project_name ${name}_${MODEL_USE} \
       --train_data ${DATA_DIR}${DATA_NAME}.jsonl \
       --doc_data ${DATA_DIR}${DOC_NAME}.jsonl \
       --model_name_or_path ${MODEL_PATH} \
       --per_device_train_batch_size 8 \
       --per_device_eval_batch_size 1 \
       --train_group_size 8 \
       --gradient_accumulation_steps 1 \
       --query_max_len 256 \
       --passage_max_len 128 \
       --earystop 0 \
       --save_batch_steps 100000000000 \
       --eary_stop_epoch 5 \
       --save_per_epoch 1 \
       --num_train_epochs 30  \
       --learning_rate 1e-4 \
       --num_warmup_steps 100 \
       --weight_decay 0.01 \
       --lr_scheduler_type cosine \
       --seed 1234 \
       --zero_stage $ZERO_STAGE \
       --deepspeed \
       --output_dir $OUTPUT \
       --gradient_checkpointing