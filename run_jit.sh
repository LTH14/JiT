source ~/.bashrc
source /vast/le/pretrain/.venv/bin/activate

export WANDB_ENTITY="krea-ai-two"
export WANDB_API_KEY="12a42d5ff2f7c501d8d58a79dad8e04de2b0b38d"
# export WANDB_NAME="debug"

OUTPUT_DIR=/vast/le/JiT/results/${WANDB_NAME}
IMAGENET_PATH=/kreka/datasets/old-weka/ILSVRC/Data/CLS-LOC

cd /vast/le/JiT

torchrun --nproc_per_node=8 --nnodes=1 --node_rank=0 \
main_jit.py \
--model JiT-B/16 \
--proj_dropout 0.0 \
--P_mean -0.8 --P_std 0.8 \
--img_size 256 --noise_scale 1.0 \
--batch_size 128 --blr 5e-5 \
--epochs 600 --warmup_epochs 5 \
--gen_bsz 128 --num_images 50000 --cfg 2.9 --interval_min 0.1 --interval_max 1.0 \
--output_dir ${OUTPUT_DIR} --resume ${OUTPUT_DIR} \
--data_path ${IMAGENET_PATH} --online_eval --eval_freq 10 \
--encoder_path /vast/hf-cache/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b/ \
--wandb_project JiT \
--wandb_run_name ${WANDB_NAME} \
--val_data_path /kreka/datasets/ImageNet/val \
--ref_data_path /kreka/datasets/ImageNet/val_256 \
--latents_len 0 \
# --evaluate_gen