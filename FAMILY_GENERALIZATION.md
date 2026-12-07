# 工件族关系编码：最小跑通版

保留原 `main.py`、Salabim 组件、Actor/Critic 类与 PPO 优势/损失计算。
链路是 `env.reset/step → 原始状态与族关系 → FRE → Transformer → remember/learn`。

## 核心改动

- `config.use_family_relations=True` 时，原始状态去掉族 one-hot，保留 5 个数值列。
- `family_relations.py`：查询标记与出/入成本统计 → 两层共享消息传递 → 16 维族向量。
  每行再拼接精确换型成本，网络输入宽度为 `5+1+16=22`，不随族数变化。
- 同一层共享计算参数，不为每个族创建参数；Actor 和 Critic 各有独立 FRE，
  由原来的优化器更新，并随各自 state_dict 保存。
- 对称换型图中不同族可以有相同的编码；因此注意力另接收两两同族关系作为每头分数偏置。
  机器行、补齐行不能作为动作；补齐行不参与注意力或价值汇聚。
- `EnvPMSP(init_jobs, new_jobs, machs, setup_matrix=None)` 保持原三个参数。
  默认仍是同族 0、异族 10；可传非负有向矩阵，族编号沿用原来的 `1...N_F`。
- `step()` 与 Salabim 组件共用派工时记录的换型耗时和开始时间，首次加工免换型。
  所有组件使用同一个 Salabim 环境；暂时没有候选作业但还有未来批次时，会等待到达。
- `main.py`、负值 `total_tardiness`、奖励规则、学习率调度及 PPO 计算方式保留原样。
  仅调整经验的原始数据保存与网络调用，确保 learn 时重新计算 FRE 并保留梯度。
  主程序仅修正末尾两处最近 10 轮统计切片，使不足 10 轮的短跑也能正常结束。

## 验证与使用

依赖沿用原项目的 PyTorch、NumPy、Gym、Salabim 和 Matplotlib。
本次只运行最小功能验证，不运行长时间训练或性能实验：

```bash
python -m unittest discover -s tests -v
```

测试覆盖原 Salabim 环境中的完整派工、一次 PPO 更新、保存加载、8/12/16/32 族、
重编号、同族信息保留与掩码。原主程序仍可通过 `python main.py` 使用，
训练轮数等参数继续在 `config.py` 设置。

当 `use_family_relations=False` 时，须将 `input_size` 恢复为原 one-hot 宽度（重新导入配置即可）。
这次未增加 L2 数据生成器、实验命令行、独立事件环境或新 PPO 算法。
原有 PPO 优势估计和固定实例训练的研究限制仍需后续单独处理；跑通不代表泛化性能已成立。
