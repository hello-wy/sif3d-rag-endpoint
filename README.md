

# train script
train trajectory model
``` bash


```
eval trajectory model 
``` bash
bash scripts/eval_traj_robot.sh   # default stage=1  ckpts=best
stage=1 ckpts=80 bash scripts/eval_traj_robot.sh
```

bash scripts/train_traj_robot.sh 1 --motion_n_heads 4 --motion_hidden_dim 128 --motion_n_layers 1 --motion_latent_dim 128 --scene_feats_dim 128 --gaze_hidden_dim 128 --gaze_n_layers 1


bash scripts/train.sh 2 --traj_ckpts /data/wuyang/output/traj_ckpts/best_128.pth --motion_n_heads 4 --motion_hidden_dim 128 --motion_n_layers 1 --motion_latent_dim 128 --scene_feats_dim 128 --gaze_hidden_dim 128 --gaze_n_layers 1

python train_traj_robot.py --batch_size 8 --sample_points 4096 --modelName TrajPredictor --dropout 0.4 --epoch 100 --save_path /data/wuyang/output/traj_ckpts/ --motion_n_heads 8 --motion_hidden_dim 128 --motion_n_layers 1 --motion_latent_dim 128 --scene_feats_dim 128 --gaze_hidden_dim 128 --gaze_n_layers 2

python eval_traj_robot.py --batch_size 1 --sample_points 4096 --modelName TrajPredictor --dropout 0.4  --load_model_dir /data/wuyang/output/traj_ckpts/52.pth --occ --motion_n_heads 8 --motion_hidden_dim 128 --motion_n_layers 1 --motion_latent_dim 128 --scene_feats_dim 128 --gaze_hidden_dim 128 --gaze_n_layers 2

--eval_len 验证 0.5s（1） 2s（4）5s（10）
--dataset_csv 
