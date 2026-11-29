# 最终实验记录

日期：2026-11-29。模型来源：run368_train_calibrated_three_objectives。
本分支精简代码的完整原生复现：run372_clean_branch_reproduction。

## 结果与贡献

冻结原预测器：平均 144.3106231689453 mm，终点 187.87173461914062 mm。
最终三分支：平均 137.3784637451172 mm，终点 171.8202667236328 mm。
平均降低 6.932159423828125 mm，终点降低 16.051467895507812 mm。

上一轮单分支 run314 为 137.5201416015625 / 172.10488891601562 mm。
最终版本相对它再降低平均 0.1416778564453125 mm、终点 0.2846221923828125 mm。
comparison.json 中各分支、未额外缩放的组合和最终版本均由同一份原生预测张量计算，
不混用不同采样或不同协议的实验结果。

## 参数来源

三分支按固定等权组合，训练库都包含 1650 个训练终点：

- run314_oof100_rank_balanced：标准 pooled utility。
- run307_uniform_top3_rank_balanced：uniform Top-3 straight-through utility。
- run306_joint_pooled_rank_balanced：联合 semantic head 与 utility 训练方案。

每个分支三个 rank 系数固定等权组合 in-head 和 recording-held-out-head 的训练集估计。
终点 scale 为 1.0670558974713087，是训练集两个估计
1.511444329924236 与 0.6226674650183817 的固定算术平均。
scale 的训练目标为 mean error + 3 × endpoint error，按 recording 平衡加权。
三分支组合曾在预定组合中按原生验证 endpoint + 0.2 × mean 选择。

原训练文件及哈希、retriever 选择 epoch、校准来源与估计值保存在 manifest.json。
所选 checkpoint 的 epoch 不等于训练停止 epoch；不得把 early-best epoch 当成完整训练长度。
导出只裁去未被最终前向读取的张量与 metadata，不改变 keys、values、encoder 或有效融合参数。

## 本次验证

- 完整重新加载原始 61.pth、SMPL-X、VPoser 和发布参数，运行全部 37 窗口。
- batch=1、32768 场景点、occupancy 开启、2 FPS、6→10 帧。
- prediction、baseline、member_predictions、future_hidden、query、retrieved_ids、scores、target
  共八类张量全部与原 run368 逐值一致；metadata 和完整指标也完全一致。
- 587 个兼容原预测器张量逐值不变；pelvis 最大改变量为 0 mm。
- 三分支分别核查 raw full-bank cosine Top-3，检索不使用身份筛选。
- 8 项针对发布核心的回归测试通过，覆盖权重哈希、库契约、检索、几何、rank 融合、
  最后四帧缩放、单次 backbone 前向、冻结约束、指标与缓存边界；依赖产生两条 distutils 弃用警告。

verification.json 记录本次发布代码的验证，不将此前覆盖其他实验分支的 177 项测试
视为本精简分支中仍然存在的测试。

## 必须保留的限制

严格目标为平均 MPJPE <138、终点 MPJPE <171.5 mm。目前前者通过、后者失败，
终点还差 0.3202667236328125 mm。metrics.json 的 target_met=false 是真实结果。

训练标签用于训练库和训练校准，验证用于无梯度选择；测试标签只进入评估。
但这 37 个测试窗口已在反复开发中被查看，因此属于开发基准，不能称为未触碰 holdout。
OOF ending heads 排除 query 的 recording，但共享 utility metric 由完整训练窗训练，
不是整个 retriever 的完整 cross-fitting。

未将旧的不同检索协议中约 171.44 mm 的结果当成本 gaze/scene-only 协议的结果。
未上传对最终结果无帮助的候选实现或 oracle 诊断，也未把任何 oracle 结果列为达标证据。
