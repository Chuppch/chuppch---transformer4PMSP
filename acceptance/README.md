# Transformer-PMSP 验收测试包

## 放在哪里

把整个 `acceptance/` 文件夹放到项目根目录，和 `pmsp/` 包并列：

```
项目根目录/
  pmsp/                 代码，接口见方案第六部分，不导入本测试包
  acceptance/           本测试包，不要改
  data/                 阶段 1 用：dev_main.json、holdout_main.json、anchor_b0.json、manifest.json
  results/              阶段 5、6 用：pilot/、formal/、holdout_tt.csv
  checkpoints/          阶段 5、6 用：pilot/、formal/
```

## 怎么跑

```
pip install pytest
python acceptance/run_acceptance.py --stage 1
```

`--stage N` 只跑阶段 N 的测试，加 `--upto` 则把阶段 1 到 N 全部跑一遍。报告写到 `results/验收报告_阶段N_时间.md`。

## 几点说明

- 测试里有一部分实例每次运行都换随机种子，种子写在报告里。要复现某次失败，设置环境变量 `ACCEPT_SEED=报告里的种子` 再运行 `python -m pytest acceptance/某个测试文件.py`。
- 失败信息里会给出出错的实例种子和位置，可以直接拿来单独调试。
- 测试包的校验值写在每份报告里。测试包改动过，校验值就会变，报告作废。
- 阶段 1、2 只需要 numpy；阶段 3 起需要 torch。阶段 1 到 4 几分钟内跑完，阶段 5、6 要在 dev 和测试实例上重新评估模型，时间长一些。
- 阶段 3、4 用学生模型里按方案命名的参数，由 `ref_net.py` 和测试中的参考公式独立重算前向输出和第一步梯度，再与学生代码的结果比较。
- 阶段 3 的重编号敏感性和查询有效性数据写在报告的"诊断数据"一节；阶段 6 的结果表由测试包根据 `holdout_tt.csv` 计算，以训练种子为独立单位，写在报告末尾。
