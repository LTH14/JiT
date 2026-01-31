source ~/.bashrc
source /vast/le/pretrain/.venv/bin/activate

export WANDB_ENTITY="krea-ai-two"
export WANDB_API_KEY="12a42d5ff2f7c501d8d58a79dad8e04de2b0b38d"
export WANDB_NAME="lpips_0.1"

echo "WANDB_NAME: ${WANDB_NAME}"

OUTPUT_DIR=/vast/le/JiT/results/${WANDB_NAME}
IMAGENET_PATH=/kreka/datasets/old-weka/ILSVRC/Data/CLS-LOC
# ENCODER_PATH=/vast/hf-cache/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b/
ENCODER_PATH=/vast/le/checkpoints/dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth

cd /vast/le/JiT

torchrun --nproc_per_node=8 --nnodes=1 --node_rank=0 \
main_jit.py \
--model JiT-L/16-NF \
--proj_dropout 0.2 \
--P_mean -0.8 --P_std 0.8 \
--img_size 256 --noise_scale 1.0 \
--batch_size 32 --blr 5e-5 \
--epochs 600 --warmup_epochs 5 \
--gen_bsz 256 --num_images 50000 --cfg 1.0 --interval_min 0.0 --interval_max 1.0 --label_drop_prob 0.0 \
--output_dir ${OUTPUT_DIR} --resume ${OUTPUT_DIR} \
--data_path ${IMAGENET_PATH} --online_eval --eval_freq 10 \
--wandb_project JiT \
--wandb_run_name ${WANDB_NAME} \
--val_data_path /kreka/datasets/ImageNet/val \
--ref_data_path /kreka/datasets/ImageNet/val_256 \
--lpips_weight 0.1 \
--use_encoder \
--latents_dim 384 \
--encoder_input_size 256 \
--encoder_path ${ENCODER_PATH} \
--encoder_type dinov3_vits16plus \
--axes_dim 8,28,28 \
--pt_seq_len 2,16,16 \
--freq_weight 0.0 \
# --time_sampler uniform \
# --evaluate_gen