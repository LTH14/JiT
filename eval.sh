
CKPT_DIR=/vast/le/JiT/results/debug
OUTPUT_DIR=/vast/le/JiT/samples/debug_2
IMAGENET_PATH=/weka/datasets/ILSVRC/Data/CLS-LOC

torchrun --nproc_per_node=8 --nnodes=1 --node_rank=0 \
main_jit.py \
--model JiT-B/16 \
--img_size 256 --noise_scale 1.0 \
--gen_bsz 256 --num_images 50000 --cfg 1.0 --interval_min 0.1 --interval_max 1.0 \
--output_dir ${OUTPUT_DIR} --resume ${CKPT_DIR} \
--encoder_path /vast/hf-cache/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b/ \
--data_path ${IMAGENET_PATH} \
--val_data_path /vast/le/RAE_qwen/samples/gt_imagenet_val_raw/RAE-pretrained-bs4-fp32 \
--evaluate_gen