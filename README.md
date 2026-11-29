# 实验三：CIFAR-10 图像分类

本项目完成当代人工智能实验课实验三的模型设计、训练、评估和结果分析。实验围绕 CIFAR-10 图像分类完成了从数据处理、自建卷积神经网络到模型评估的完整流程。基础部分先用一个结构较清楚的 CNN 建立基线，再依次加入随机裁剪、水平翻转和余弦学习率调度，最终自建模型的测试准确率达到 90.43%。基础要求完成后，实验继续从模型结构和数据增强两个方面改进：比较普通 CNN、残差 CNN、SE-CNN 和 ResNet-18，并测试模型在噪声、模糊、亮度降低和遮挡条件下的表现。结构对比中 ResNet-18 的平均准确率最高；通用扰动增强将 12 项扰动平均准确率提高到 91.55%。最后用误分类样本、错误转换统计和 Grad-CAM 热力图，分析不同模型分对或分错时使用的图像区域。

## 快速运行

建议使用 Python 3.10 或更新版本。安装依赖：

```powershell
pip install -r requirements.txt
```

所有命令均在项目根目录执行。完整实验按以下顺序运行：

```powershell
# 下载 CIFAR-10，生成固定的 45,000/2,500/2,500 分层划分
python scripts/experiment.py prepare

# 正式训练前的小样本学习与 checkpoint 读写检查
python scripts/preflight.py

# E0/E1/E2、E3 以及 R0/R1 三种子训练与评估
python scripts/experiment.py suite

# 生成 45,000/5,000 结构实验划分，运行 S0/A1/A2/S1 三种子实验
python scripts/structure_experiments.py prepare
python scripts/structure_experiments.py suite

# 生成报告使用的图表、JSON 和 CSV
python scripts/analyze_results.py

# 核验数据划分、冻结 checkpoint、训练历史和测试指标
python scripts/validate_results.py

# 运行不需要下载数据的单元测试
python -m unittest discover -s tests -v
```

单次短跑示例：

```powershell
python scripts/experiment.py train --experiment E2 --seed 42 --epochs 3 --smoke
python scripts/structure_experiments.py train --experiment A1 --seed 42 --epochs 3 --smoke
```


## 项目结构

```text
.
├── scripts/
│   ├── experiment.py             # 基础 CNN、ResNet-18、扰动增强、训练与评估
│   ├── structure_experiments.py  # 残差 CNN、SE-CNN 与统一结构比较
│   ├── analyze_results.py        # 曲线、混淆矩阵、误分类、Grad-CAM 与结果汇总
│   ├── validate_results.py       # 数据划分、checkpoint、训练历史与指标核验
│   └── preflight.py              # 小样本学习和 checkpoint 读写检查
├── tests/
│   ├── test_experiment.py
│   └── test_structure_experiments.py
├── report/
│   ├── report.md                 # 可编辑报告正文
│   ├── report.docx               # Word 报告
│   ├── report.pdf                # 正式 PDF 报告
│   ├── figures/                  # 报告使用的十张图
│   ├── summary.json              # 结构、鲁棒性和错误转换汇总
│   ├── shared_samples.json       # Grad-CAM 对照样本与预测
│   └── structure_summary.csv     # 结构实验逐种子结果
├── outputs/                      # 随代码提交的实验产物
│   ├── split.json                # 基础实验 45,000/2,500/2,500 划分
│   ├── split_structure.json      # 结构实验 45,000/5,000 划分
│   ├── frozen.json               # 基础实验冻结清单
│   ├── frozen_structure.json     # 结构实验冻结清单
│   └── <实验>_<种子>/            # 配置、环境、训练历史、最佳 checkpoint 与评估
├── requirements.txt
└── README.md
```

核心脚本的职责如下：

- `scripts/experiment.py`
  - 下载 CIFAR-10 并生成分层划分；
  - 实现自建 CNN、CIFAR-10 适配 ResNet-18、训练恢复和最佳 checkpoint 选择；
  - 实现噪声、模糊、亮度降低、遮挡和 JPEG 测试；
  - 运行 E0/E1/E2、E3、R0、R1 并保存训练历史与测试指标。
- `scripts/structure_experiments.py`
  - 实现普通卷积块、残差块、SE 模块和 ResNet-18；
  - 在统一 45,000/5,000 划分上运行四种结构的三种子实验；
  - 保存 Grad-CAM 所需的最后空间卷积层和冻结 checkpoint。
- `scripts/analyze_results.py`
  - 将训练历史、评估 JSON 和 checkpoint 转换为报告图表；
  - 汇总结构实验、鲁棒性、共同错误和错误转换数据。
- `scripts/validate_results.py`
  - 验证两套数据划分、24 个保留实验、checkpoint 哈希和 100 轮训练历史；
  - 检查混淆矩阵覆盖 10,000 张测试图像并与冻结清单一致。
- `tests/`
  - 检查指标计算、扰动确定性、模型前向与反向传播、断点续训；
  - 检查四种结构参数量、Grad-CAM 层和结构实验数据划分。

运行产物写入 `outputs/`，包括数据划分、冻结清单、每个实验的配置、环境、训练历史、最佳 checkpoint 和评估结果。最终报告和结构化汇总保存在 `report/`。

## 数据划分与使用规则

CIFAR-10 包含 50,000 张官方训练图像和 10,000 张官方测试图像。两套实验协议均固定划分种子 42：

| 协议 | 训练集 | 验证集 | 隔离集 | 用途 |
| --- | ---: | ---: | ---: | --- |
| 基础与鲁棒性实验 | 45,000 | 2,500 | 2,500 | E0–E3、R0、R1 |
| 结构比较实验 | 45,000 | 5,000 | — | S0、A1、A2、S1 |

- 基础协议按类别分层划分，每类分别取 4,500/250/250 张图像。
- 结构协议保持原来的 45,000 张训练索引不变，将基础协议的验证集和隔离集合并为 5,000 张验证集。
- checkpoint 首先按验证准确率选择；准确率相同时选择验证损失更低的轮次。
- 官方测试集只在计划内 checkpoint 全部训练并写入冻结清单后评估。
- 训练、验证、测试使用相同的 `(x-0.5)/0.5` 归一化；随机裁剪、水平翻转和扰动增强只作用于训练集。

## 实验设计

### 基础训练与 ResNet-18

| 编号 | 模型与训练变化 | 实验问题 |
| --- | --- | --- |
| E0 | 自建 CNN，无随机增强，固定学习率 | 建立基础训练结果 |
| E1 | E0 + 随机裁剪与水平翻转 | 基础增强是否改善泛化 |
| E2 | E1 + 余弦学习率调度 | 后期减小学习率是否改善收敛 |
| E3 | CIFAR-10 适配的 ResNet-18 | 更深残差结构能达到什么水平 |

自建 CNN 包含三个卷积阶段，通道数依次为 32、64、128。每个阶段使用两组 Conv-BatchNorm-ReLU 和一次最大池化，分类头使用全局平均池化、Dropout(0.3) 与十分类线性层。正式训练统一使用 100 个 epoch、batch size 128、SGD、momentum 0.9、初始学习率 0.05 和 weight decay 5×10^-4；E2、E3、R0、R1 使用余弦退火降至 0.001。

### 结构比较

| 编号 | 结构 |
| --- | --- |
| S0 | 在 45,000/5,000 协议上重训的自建 CNN |
| A1 | 将 S0 的三个卷积阶段改为残差块 |
| A2 | 在 S0 的三个卷积阶段加入 SE 通道注意力 |
| S1 | CIFAR-10 输入适配的 ResNet-18 |

四种结构使用相同数据索引、增强、优化器和学习率调度，并分别以种子 42、43、44 从头训练。A1 检验浅层主干加入残差连接后的变化，A2 检验通道重标定，S1 提供更深网络的对照。

### 扰动增强与鲁棒性

R0 和 R1 均基于 ResNet-18，训练阶段以 0.5 的总概率加入噪声、模糊、亮度降低或局部遮挡：

- R0：四种扰动等概率采样；
- R1：根据验证诊断提高模糊的采样比例，其余三类均分剩余概率。

测试包含四种扰动的三个强度，共 12 个条件；JPEG 质量 80、50、20 只用于冻结后的迁移测试。不同模型使用相同随机噪声和遮挡位置。

### 误差与解释性分析

`scripts/analyze_results.py` 从冻结结果生成报告中的十张图：

- E0/E1/E2 训练与验证曲线；
- 基础实验验证和测试准确率；
- E2 混淆矩阵、每类准确率与代表性误分类；
- S0/A1/A2/S1 验证曲线、测试准确率和参数量；
- E3/R0/R1 扰动与 JPEG 结果；
- 相同样本的 Grad-CAM；
- 相对 S0 的错误纠正和新增错误。

分析脚本只生成图表和结构化结果，不改写报告正文。


## 主要结果

基础训练逐步加入增强和学习率调度后，测试准确率从 E0 的 80.98% 提高到 E1 的 84.79%，再提高到 E2 的 90.43%。E3 的三个种子测试准确率为 94.44%、94.47% 和 94.47%。

| 结构 | 测试准确率均值 | 样本标准差 | 参数量 |
| --- | ---: | ---: | ---: |
| 自建 CNN（S0） | 90.29% | 0.14 | 288,746 |
| 残差 CNN（A1） | 90.25% | 0.30 | 299,530 |
| SE-CNN（A2） | 90.35% | 0.05 | 291,672 |
| **ResNet-18（S1）** | **94.44%** | **0.03** | 11,173,962 |

浅层残差改造没有提高平均准确率；SE-CNN 的均值变化较小，三个种子的结果更集中；ResNet-18 取得最高结构实验结果。

| 训练方案 | 干净测试准确率均值 | 12 项扰动准确率均值 |
| --- | ---: | ---: |
| E3 普通 ResNet-18 | 94.46% | 73.38% |
| **R0 通用扰动增强** | **94.38%** | **91.55%** |
| R1 模糊优先增强 | 94.06% | 91.10% |

R0 将 12 项扰动平均准确率提高 18.17 个百分点，同时保持 94.38% 的干净测试准确率；在未参与训练的三个 JPEG 压缩条件下，R0 也均高于 E3。

## 结果文件与复现约束

- `report/summary.json`：结构、鲁棒性、共享样本和错误转换的汇总；
- `report/structure_summary.csv`：四种结构、三个种子的验证与测试准确率；
- `report/shared_samples.json`：Grad-CAM 对照样本、标签和各模型预测；
- `outputs/split.json`、`outputs/split_structure.json`：两套固定数据划分；
- `outputs/frozen.json`、`outputs/frozen_structure.json`：最终 checkpoint 哈希；
- 各实验目录中的 `config.json`、`history.csv`、`complete.json` 和 `evaluation.json`：训练配置、逐轮历史、最佳验证结果和测试指标。

所有训练随机数生成器固定种子；扰动测试按样本索引固定随机噪声和遮挡位置。重新训练产生新 checkpoint 后，需要重新运行分析和验证脚本，再更新报告图表与结论。

## 正式报告

- [Markdown 正文](report/report.md)
- [Word 报告](report/report.docx)
- [PDF 报告](report/report.pdf)
