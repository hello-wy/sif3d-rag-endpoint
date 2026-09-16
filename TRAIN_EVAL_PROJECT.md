# SIF3D 训练与评估说明

## 说明范围

这份文档只基于 `train.py`、`eval_mod.py` 及它们直接依赖的关键代码整理而成，主要覆盖：

- `config/config.py`
- `dataset/gimo_dataset.py`
- `model/sif3d_mod.py`
- `model/gcn.py`
- `utils/logger.py`
- `utils/vis_utils.py` 中的 `latent_to_joints`

没有扩展解读仓库中其他无关脚本或实验分支。

## 1. 项目目标

这个项目的目标是根据以下信息预测人体未来运动：

- 历史 SMPL-X motion token
- 历史关节序列
- 第一人称 gaze
- 3D 场景点云
- 可选的 occupancy map

默认配置下，模型使用：

- `6` 帧历史输入
- `10` 帧未来预测

也就是：

- `input_seq_len = 6`
- `output_seq_len = 10`

训练和评估都围绕同一个核心模型 `SIF3D` 展开。

## 2. 模型预测的内容

每一帧人体运动被表示为一个 `38` 维向量：

- `3` 维全局朝向 `global_orient`
- `3` 维全局平移 `transl`
- `32` 维 VPoser latent

除此之外，模型还会结合关节序列进行监督和解码：

- SMPL-X 可输出 `127` 个 joints
- 训练和评估主流程里主要使用前 `23` 个 joints

`SIF3D` 的主要输出有两个：

- `latent_full`：完整序列的 motion token 预测，形状大致为 `[B, 16, 38]`
- `pred_joints`：经过 SMPL-X 重建并由 GCN 细化后的关节序列，形状大致为 `[B, 16, 23, 3]`

## 3. 模型整体思路

从代码实现上看，`SIF3D` 可以理解成一个两阶段的人体运动预测模型：

1. 先预测未来轨迹，也就是人体根部的朝向和位移。
2. 再在该轨迹基础上补全未来姿态 latent，并还原成 joints。

最后再加一层 GCN 对关节序列做时空细化。

所以它不是直接一步输出完整骨架，而是分成了：

- 轨迹预测
- 姿态 latent 补全
- SMPL-X 运动学重建
- GCN 关节细化

## 4. 模型是如何实现的

### 4.1 输入数据

`EgoEvalDataset` 每个样本返回：

- `gazes`
- `poses_input`
- `poses_label`
- `joints_input`
- `joints_label`
- `scene_points`
- `seq`
- `scene`
- `occupancy_map`

从训练代码可以推断默认输入大致为：

- `gazes`: `[B, 6, 1, 3]`
- `poses_input`: `[B, 6, 38]`
- `poses_label`: `[B, 10, 38]`
- `joints_input`: `[B, 6, J, 3]`
- `joints_label`: `[B, 10, J, 3]`
- `scene_points`: `[B, N, 3]`
- `occupancy_map`: `[B, 128, 128]`

### 4.2 第一阶段：轨迹预测器 TrajPredictor

`model/sif3d_mod.py` 中的 `TrajPredictor` 先预测未来轨迹：

- 用 `PointNet2SemSegSSGShape` 编码场景点云特征。
- 将历史 motion token 和 joints 拼接后做线性映射。
- 用 `MyFPModule` 把 gaze 投到场景特征上，再通过 `PerceiveEncoder` 编码。
- 用 `TIABlock` 融合 motion、scene 和 gaze 三类信息。
- 最后通过线性层输出每个 token 对应的 `6` 维结果：
  - `3` 维 orientation
  - `3` 维 translation

如果启用 `--occ`，还会把 `128 x 128` 的 occupancy map 展平后做 embedding，并加到 motion token 上。

### 4.3 第二阶段：姿态 latent 预测

拿到轨迹预测结果 `ori` 和 `trans` 之后，`SIF3D` 开始逐步预测姿态：

- 先把最后一帧观测到的 motion token 复制到未来时间段，作为初始化。
- 使用 `HumanGazeSceneUpSample.cut_by_step(...)` 按预测轨迹截取局部场景区域。
- 再次用 PointNet++ 编码这些局部场景。
- 用 `PerceiveEncoder` 编码当前 motion 序列。
- 基于局部场景点计算 `SpatialPrior`。
- 用 `SCABlock` 做语义感知注意力，把 motion 和局部 scene feature 融合。
- 用 `pose_fc` 预测每一步的 `32` 维 VPoser latent。

该过程是分块进行的，块大小由 `out_unit` 控制：

- 默认 `out_unit = 2`
- 预测 `10` 帧未来时，循环执行 `5` 次

### 4.4 用 VPoser 和 SMPL-X 还原关节

预测出的 motion token 中，后 `32` 维是 VPoser latent。

还原过程如下：

1. 用 `vposer.decode(...)` 把 latent 还原为 axis-angle 形式的 body pose。
2. 将 `body_pose`、`global_orient`、`transl` 一起送入 `smplx_model(...)`。
3. 得到 SMPL-X joints。

这一过程在 `utils/vis_utils.py` 的 `latent_to_joints(...)` 中实现。

### 4.5 用 GCN 细化 joints

从 SMPL-X 重建出的 joints 还会再经过 `model/gcn.py` 中的 `GCN`：

- 先把时序关节数据映射到 DCT 域
- 再做多层 graph convolution
- 最后用 IDCT 映射回时域

这一步的作用是进一步建模关节之间以及时间维度上的相关性，使输出更平滑、更稳定。

## 5. 数据处理流程

`EgoEvalDataset` 同时承担了缓存加载和首次预处理两部分工作。

### 5.1 已缓存数据的读取

如果处理后的目录已经存在，数据集会直接加载：

- `gazes.pth`
- `poses_input.pth`
- `poses_label.pth`
- `joints_input.pth`
- `joints_label.pth`
- `scene_points_<sample_points>.pth`
- `occ_map.pth`

### 5.2 首次运行的自动预处理

如果 `${dataroot}/${folder}/${split}` 不存在，数据集会自动执行预处理：

- 读取 `smplx_local/*.pkl` 中的原始 pose
- 读取 `eye_pc/*.ply` 中的 gaze 数据
- 把 pose、gaze 变换到场景坐标系
- 对场景点云做采样
- 调用 VPoser + SMPL-X 生成 joints
- 保存成后续直接可加载的 `.pth` 缓存文件

也就是说，第一次运行 `train.py` 或 `eval_mod.py` 时，不只是训练或评估，还可能先花时间构建缓存。

### 5.3 训练时的数据增强

训练集默认启用了数据增强：

- 绕竖直方向随机旋转，候选角度是 `[-180, -90, 0, 90]`
- 给场景点云加入小幅高斯噪声
- 对 gaze、pose、translation、joints 做同步旋转

## 6. 训练流程

`train.py` 中会依次构建：

- VPoser
- SMPL-X body model
- `SIF3D`
- AdamW 优化器
- 指数衰减学习率调度器
- 训练集和测试集 dataloader

### 6.1 损失函数

训练时同时使用了多组损失：

- orientation 重建误差
- translation 重建误差
- pose latent 重建误差
- 最后一帧的 orientation 误差
- 最后一帧的 translation 误差
- 最后一帧的 latent 误差
- 用 SMPL-X 重建 joints 后计算的 MPJPE
- GCN 分支上的 joint translation loss
- GCN 分支上的 MPJPE

另外代码还额外强调了预测段误差：

- `mpjpe_gcn[:, 6:10]`
- `loss_trans_gcn[:, 6:10]`

也就是优化目标并不只是整段平均误差，而是更偏向未来预测部分的质量。

### 6.2 验证与保存

训练过程中：

- 每隔 `val_fre` 个 epoch 做一次验证
- 每隔 `save_fre` 个 epoch 保存一次模型
- 用以下指标共同追踪最佳结果：
  - `loss_trans`
  - `loss_des_trans`
  - `mpjpe`
  - `des_mpjpe`

## 7. 评估流程

`eval_mod.py` 会加载与训练相同的 `SIF3D` 模型，并执行单样本推理。

支持的评估控制包括：

- `--eval_scene`：只评估指定场景，或评估全部场景
- `--eval_len`：只统计指定长度的预测区间
  - `1`
  - `4`
  - `10`

输出指标包括：

- 平均平移误差
- 末帧平移误差
- 平均 MPJPE
- 末帧 MPJPE

此外还计算了一个简单成功率：

- 若最终时刻的根关节预测位置与真值距离小于 `0.5m`，视为成功

### 7.1 评估时的 mesh 导出

`eval_mod.py` 中的 `save_smplx` 会把结果导出成 `.obj`：

- `PD_*.obj`：预测
- `IP_*.obj`：输入
- `GT_*.obj`：真值

这部分适合可视化，但当前实现里包含硬编码路径，正式使用前最好先改一下。

## 8. 初始化操作

这部分对应你说的 `init`。从这两份代码来看，它没有单独的初始化脚本，所以初始化本质上是把运行环境和外部资源准备好。

### 8.1 需要的 Python 依赖

根据训练和评估直接使用到的包，至少需要：

- `torch`
- `smplx`
- `human_body_prior`
- `trimesh`
- `numpy`
- `pandas`
- `scipy`
- `torchvision`
- `tqdm`
- `termcolor`

如果你要做一个最基本的环境初始化，可以参考：

```bash
pip install torch torchvision tqdm numpy pandas scipy trimesh termcolor smplx
```

`human_body_prior` 需要另外保证已正确安装。

### 8.2 外部资源准备

运行前需要保证以下内容存在：

- `--smplx_path` 指向可用的 SMPL-X 模型目录
- `--vposer_path` 指向可用的 VPoser 模型目录
- `--dataroot` 指向数据集根目录
- `${dataroot}/${dataset_csv}.csv` 存在
- `--traj_ckpts` 指向可用的轨迹预测器 checkpoint

这里有一个很关键的点：

`SIF3D` 在初始化时会无条件执行 `load_ckpts()`，也就是会立刻加载 `traj_ckpts`。所以这个训练脚本并不是纯粹“从零开始训练完整模型”，它依赖一个已存在的轨迹预测器权重。

### 8.3 最小训练命令

可参考：

```bash
python train.py \
  --dataroot /path/to/GIMO \
  --smplx_path /path/to/smplx_models \
  --vposer_path /path/to/vposer_v1_0 \
  --traj_ckpts /path/to/traj_ckpt.pth \
  --save_path /path/to/output/motion_ckpts \
  --batch_size 16 \
  --folder 318_4096 \
  --occ
```

### 8.4 最小评估命令

可参考：

```bash
python eval_mod.py \
  --dataroot /path/to/GIMO \
  --smplx_path /path/to/smplx_models \
  --vposer_path /path/to/vposer_v1_0 \
  --traj_ckpts /path/to/traj_ckpt.pth \
  --load_model_dir /path/to/output/motion_ckpts/epoch.pth \
  --folder 318_4096 \
  --eval_scene all \
  --eval_len 10 \
  --occ
```

### 8.5 首次运行会发生什么

如果缓存的 `.pth` 文件还不存在，代码会自动做预处理并写入缓存，这属于正常行为，不是报错。

## 9. 关键配置项

`config/config.py` 里对训练和评估影响最大的参数主要有：

- `--input_seq_len`：输入历史帧数
- `--output_seq_len`：输出未来帧数
- `--dataroot`：数据根目录
- `--folder`：缓存目录名，也会影响 `sample_points`
- `--smplx_path`：SMPL-X 模型目录
- `--vposer_path`：VPoser 模型目录
- `--traj_ckpts`：轨迹预测器权重
- `--load_model_dir`：完整模型权重
- `--occ`：是否启用 occupancy embedding
- `--traj_fusion`：是否把轨迹重新融合回 joints
- `--rope`：是否启用 rotary position embedding
- `--eval_len`：评估未来长度
- `--eval_scene`：评估哪个场景

## 10. 使用时需要注意的代码细节

从当前实现看，有几个地方值得提前注意：

- `train.py` 里的 train/test dataloader 都设置了 `drop_last=True`，所以训练过程中的验证结果会有一点近似性质。
- `eval_mod.py` 用的是单样本评估，更适合做最终结果统计。
- `dataset/gimo_dataset.py` 读取 occupancy map 时写死用了 `318_4096/<split>/occ_map.pth`，即使你传入了其他 `--folder`，这里也不一定会同步切换。
- `eval_mod.py` 中 `save_smplx` 里有硬编码路径：
  - VPoser 路径：`vposer_v1_0`
  - SMPL-X 路径：`/home/linyi/Code/SIF3D/dataset`
  - 导出路径：`/data/wuyang/output/visual`
- 从优化权重上看，训练脚本虽然保留了完整 `calculate_loss(...)`，但最终优化实际上明显更依赖 GCN 分支的 joints 误差。

## 11. 总结

如果只看 `train.py` 和 `eval_mod.py` 这条主链路，这个项目可以概括为：

- 用 gaze 和全局 scene 先推未来轨迹
- 沿着预测轨迹截取局部场景
- 逐步补全未来 pose latent
- 通过 VPoser 和 SMPL-X 还原人体 joints
- 再用 GCN 对关节序列做细化

它把：

- gaze 的意图信息
- scene 的几何信息
- motion 的时间连续性
- SMPL-X 的人体先验
- GCN 的结构建模能力

组合在了一起，最终完成未来人体运动预测。

