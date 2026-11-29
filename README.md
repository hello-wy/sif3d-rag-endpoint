# RAG Ending Pose — rag-endding-pose

这是本轮 gaze + scene → 终点姿态优化的精简发布版。核心代码和参数来自
run368_train_calibrated_three_objectives，精简后在全部 37 个测试窗口重新运行；
预测、原预测器输出、三个分支输出、query、Top-3 IDs/scores、future hidden 和标签
均与原实验逐值一致。

**实际结果：平均 MPJPE 137.378464 mm，终点 MPJPE 171.820267 mm。**
平均 <138 已满足；终点 <171.5 尚未满足，相差 0.320267 mm。
本分支保存当前最佳可复现实现，不将其标注为同时达标。

## 实验结果

| 同一评估协议 | 平均 MPJPE ↓ (mm) | 终点 MPJPE ↓ (mm) |
|---|---:|---:|
| 冻结的原始 AEGIS / 61.pth | 144.310623 | 187.871735 |
| 最终 run368 | **137.378464** | **171.820267** |
| 相对原预测器降低 | **6.932159** | **16.051468** |

评估为 GIMO 全部 37 个测试窗口，batch size=1，观察 6 帧、预测 10 帧，2 FPS；
原预测器和语义 scene 分支均使用 32768 个场景点，occupancy 开启，traj_fusion 关闭。
MPJPE 是 23 个关节的 pelvis-relative 欧氏误差；平均指标覆盖全部 10 帧，终点取最后一帧。
原预测器 587 个兼容张量未变，pelvis 每个坐标逐值不变，轨迹指标保持不变。

- [完整指标](results/ending_pose/metrics.json)
- [单分支与组合对比](results/ending_pose/comparison.json)
- [精简版原生复现与环境记录](results/ending_pose/verification.json)
- [原始权重来源、训练校准来源与 SHA-256](artifacts/ending_pose/manifest.json)
- [实验说明与验证边界](results/ending_pose/README.md)

## 核心实现

1. 原始 AEGIS 执行一次前向，保留原始轨迹和 post-GCN joints。
2. 使用原预测器的纯场景全局特征、纯 gaze tokens，以及观察 gaze 周围的几何摘要。
   检索 query 不接收人体 motion/joints、未来标签或任何样本身份。
3. 三个分支各自输出归一化的 256D key，在各自完整的 1650 项训练库上做 raw cosine Top-3。
   每个 value 是一个训练窗口的单个终点姿态，形状为 [23,3]，已减去 pelvis。
4. 使用观察人体的 heading 对齐检索后的姿态，再按训练集校准的 rank 系数融合；
   这些人体信息只进入检索之后的姿态融合。
5. 三分支 residual 固定等权平均，最终四帧额外使用固定 ramp 和训练集校准的
   terminal_scale=1.0670558974713087，pelvis 始终从原预测器逐值复制。

保留的三个训练目标分支是 pooled utility、uniform Top-3 utility、joint semantic/utility。
最后四帧是终点系数及额外 scale 的过渡区域；较早预测帧仍保留已有的 ending bridge。
推理无 metadata 筛选、无按样本拟合、无测试标签输入。

发布增量只有核心模型、推理需要的参数/训练姿态库、复现入口、结果与对应测试。
未纳入本轮无增益的 hidden gate、axis trust、骨长投影、其他候选搜索脚本、缓存或预测大文件。
底座是已有原始 AEGIS 提交 4e05ff6，未带入其后旧 RAG 实验代码。

## 运行环境与外部资产

已验证的 Python、PyTorch、CUDA 和 GPU 版本见 verification.json。
使用原 AEGIS 环境及 requirements.txt 中的依赖；PointNet++ 需要可用的 pointnet2_ops CUDA 扩展。
本仓库不包含 GIMO 数据、原预测器 61.pth、SMPL-X 模型或 VPoser 资产。
SMPL-X/VPoser 使用各自授权来源提供的原版资产。

随分支提供 artifacts/ending_pose/weights.pt，约 7.66 MiB，包含最终三个 encoder、keys、
ending poses、rank 系数与原预测器配置。该文件导出时只保留推理所需张量，未重新训练。
manifest.json 同时记录导出文件和原始 bank/fusion 文件的 SHA-256。

原预测器 61.pth 必须匹配：

    1629d3b2eed408ef30db8dd5dcb7764e095bed0a3e44871ae2fe26a82112a36b

数据路径需要如下结构，所有数值缓存保持原始单位米：

    DATA_ROOT/
      test.csv
      cache/test/
        poses_input.pth          # [37,6,38]
        joints_input.pth         # [37,6,J>=23,3]
        joints_label.pth         # [37,10,J>=23,3]，仅用于计算指标
        gazes.pth                # [37,6,1,3]
        scene_points_32768.pth    # [37,32768,3]
        occ_map.pth              # 原预测器对应的 occupancy 缓存

CSV 包含 sequence_path、scene、start_frame。身份信息仅用于记录输出和检查缓存对齐，
不会传入检索模型。valid 集使用相同目录结构，以 valid 替换 test。

## 一键复现

在当前实验机器可直接运行：

```bash
CUDA_VISIBLE_DEVICES=2 \
PYTHON=/home/customer/anaconda3/envs/afford/bin/python \
bash scripts/run_ending_pose.sh /tmp/ending_pose_new_run \
  --expected-metrics results/ending_pose/metrics.json
```

在其他机器覆盖本地资产路径，输出目录必须尚不存在：

```bash
CUDA_VISIBLE_DEVICES=0 \
PYTHON=python \
DATA_ROOT=/your/gimo_cache \
BASELINE_CHECKPOINT=/your/61.pth \
bash scripts/run_ending_pose.sh /your/fresh_result_dir \
  --smplx-path /your/smplx_models \
  --vposer-path /your/vposer_v1_0
```

默认数据与原 checkpoint 路径对应本机已验证实验。其他机器需显式覆盖，
SMPL-X/VPoser 路径也可通过上述参数覆盖。默认测试集，验证集添加 --split valid。

输出 metrics.json、verification.json、predictions.pt；最后一个包含所有预测及检索诊断张量。
同一环境可添加 --expected-metrics 进行严格数值复现断言；如有原实验的 predictions.pt，
还可添加 --reference-predictions /path/to/predictions.pt 逐值核对全部保存字段。
跨 GPU/依赖版本的浮点误差可能影响逐值一致性，不能据此自动认定跨环境复现已通过。

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m pytest -q tests/test_ending_pose.py
```

这套发布包含固定最佳参数的推理复现，不声称可用一个命令从头重建此前全部训练搜索。
训练及校准来源保存在 manifest.json，未把没有进入最终模型的实验实现作为发布依赖。
