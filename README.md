# 当代人工智能作业三：CIFAR-10 图像分类

本工程完成 CIFAR-10 图像分类的模型设计、训练、评估和报告撰写。实验主线包括基础 CNN 的训练策略消融、自建 CNN 的残差与 SE 注意力改进、数据增强与扰动鲁棒性，以及相同样本上的 Grad-CAM 分析。

## 目录

```text
.
├── README.md
├── PROTOCOL.md
├── requirements.txt
├── 作业三要求.md
├── 当代人工智能作业三.pdf
├── scripts/
│   ├── training/
│   │   ├── experiment.py              # 第一阶段基础与鲁棒性实验
│   │   ├── experiment_revision.py     # 第二阶段结构实验与 R0 补跑
│   │   ├── preflight.py
│   │   └── run_pipeline.py
│   ├── analysis/
│   │   ├── analyze_revision.py        # 最终统计、图表和报告正文
│   │   └── audit_results.py
│   ├── report/
│   │   ├── render_report.py
│   │   └── accept_revision.py
│   └── tests/
│       ├── test_experiment.py
│       └── test_revision.py
└── outputs/
    ├── E0_42 ... R1_44               # 第一阶段冻结结果
    └── revision/                      # 第二阶段冻结结果与最终报告
```

## 环境

正式训练环境为 NVIDIA RTX 6000D、Python 3.10、PyTorch 2.14.1+cu130 和 torchvision 0.29.1+cu130。安装依赖：

```bash
pip install -r requirements.txt
```

原始训练集使用固定种子 42 分层划分。第一阶段基础与鲁棒性实验使用 45,000 张训练和 2,500 张验证；第二阶段结构比较保持训练索引不变，将原来两组 2,500 张保留索引合并为 5,000 张验证集。两阶段均使用官方 10,000 张测试集进行冻结后的最终评估。

## 实验配置

基础与鲁棒性实验：

| 编号 | 配置 |
| --- | --- |
| E0 | 自建 CNN，无随机增强，固定学习率 |
| E1 | E0 加随机裁剪和水平翻转 |
| E2 | E1 加余弦学习率调度 |
| E3 | CIFAR 输入适配的 ResNet-18 |
| R0 | E3 加四类等概率通用扰动增强 |
| R1 | E3 加验证诊断指导的针对性扰动增强 |

结构实验使用统一的 45,000/5,000 划分和三个随机种子：

| 编号 | 配置 |
| --- | --- |
| S0 | 重新训练的自建 CNN 基线 |
| A1 | 三个卷积块改为残差块 |
| A2 | 三个卷积块加入 SE 通道注意力 |
| S1 | 重新训练的 ResNet-18 基线 |

## 运行

生成第二阶段划分并检查模型：

```bash
python scripts/training/experiment_revision.py prepare
python -m pytest scripts/tests/test_revision.py -q
```

短跑示例：

```bash
python scripts/training/experiment_revision.py train --experiment A1 --seed 42 --epochs 3 --smoke
```

正式运行第二阶段的 14 次训练、冻结与评估：

```bash
python scripts/training/experiment_revision.py suite
```

正式训练为 100 轮、batch size 128、SGD、初始学习率 0.05、momentum 0.9、weight decay 5e-4，并使用余弦退火到 0.001。每个 epoch 原子保存断点；配置或数据划分发生变化时拒绝从旧断点恢复。

## 分析与报告

```bash
python scripts/analysis/analyze_revision.py
python scripts/report/render_report.py outputs/revision/report/report.md
python scripts/report/accept_revision.py
```

最终文件位于：

- `outputs/revision/report/report.md`：可编辑正文；
- `outputs/revision/report/report.html`：浏览器版本；
- `outputs/revision/report/report.pdf`：正式报告；
- `outputs/revision/report/summary.json`：报告汇总数据；
- `outputs/revision/report/structure_summary.csv`：结构实验逐种子结果。

## 复现约束

- 新增结构的 checkpoint 仅按 5,000 张验证集选择；第一阶段结果保留原 2,500 张验证协议。
- R0 的补跑沿用第一阶段划分、扰动概率和强度，保证与 E3、R1 可比。
- R0 与 R1 的额外扰动总触发概率均为 0.5；R1 只作为诊断指导策略的对照。
- 自定义噪声、模糊、亮度、遮挡和 JPEG 测试不等同于官方 CIFAR-10-C。
- Grad-CAM 使用相同样本、相同真实类别目标和显式指定的空间卷积层。
- 若重新训练，必须重新生成指标、图表和误分类讨论。
