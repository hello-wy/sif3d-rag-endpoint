CUDA_VISIBLE_DEVICES=1 python eval.py --batch_size 1 --sample_points 32768 --batch_size 8 \
    --load_model_dir /data/wuyang/human/Output/GIMO_ckpts/38.pth
    #  --load_model_dir ./sif3d_checkpoint.pth