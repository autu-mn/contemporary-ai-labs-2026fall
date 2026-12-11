# 实验四：Seq2Seq（Multi30k 德译英，RNN vs Transformer）

在约 7.6M 参数的同等预算下，实现并对比 RNN Seq2Seq（无注意力 / Bahdanau / Luong）与 Transformer（`nn.Transformer` 版和自实现版）。测试集统一用 BLEU-1/2/4、ROUGE-L、BERTScore（`microsoft/deberta-large-mnli`，默认参数）评估。实验报告见 `report.pdf`，源文件为按课程模板编写的 `report.tex`，可用 `bash code/scripts/build_tex.sh` 编译（需要 xelatex 或 tectonic）。

## 1. 环境

- Python 3.10，CUDA 12.1，在 RTX 4090 上测试通过。
- 安装：

```bash
conda create -n seq2seq python=3.10 -y && conda activate seq2seq
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## 2. 数据与 BERTScore 模型（不随压缩包提供）

在仓库根目录下执行：

```bash
hf download bentrevett/multi30k --repo-type dataset --local-dir data/multi30k
hf download microsoft/deberta-large-mnli --local-dir models/deberta-large-mnli
```

目录结构：

```text
data/multi30k/{train,val,test}.jsonl     # 29000 / 1014 / 1000 行，字段 en / de
models/deberta-large-mnli/               # config.json, pytorch_model.bin, vocab.json, merges.txt ...
code/                                    # 全部源码
```

`models/deberta-large-mnli` 存在时，评测代码会自动把它组织成 HF 缓存结构并开启离线模式，因此 `bert_score.score(..., model_type="microsoft/deberta-large-mnli", lang="en")` 可以原样调用。如果不放本地模型、机器能联网，`bert_score` 会自动下载。

## 3. 快速自检（约 3 分钟）

```bash
python code/scripts/prepare_data.py --vocab-size 8000     # BPE 只在训练集上训练，输出到 artifacts/spm8000
python code/scripts/check_bertscore.py                    # 复现作业示例：Average F1 = 0.879202663898468
python -m pytest code/tests -q                            # 自实现与 nn.Transformer 逐数值一致、mask、解码等 6 项测试
python code/scripts/count_params.py                       # 打印所有配置的参数分解
# 短配置训练与测试集评估（T0 训练 2 个 epoch）
CUDA_VISIBLE_DEVICES=0 python code/scripts/train.py --config code/configs/F_T0.yaml --seed 42 --name smoke --set train.max_epochs=2
CUDA_VISIBLE_DEVICES=0 python code/scripts/evaluate.py --run outputs/smoke_42 --split test --beam 5 --alpha 1.0
```

## 4. 完整复现

`code/scripts/run_suite.sh` 按实际完成顺序串起了全部阶段。每个阶段的任务列表在 `code/jobs/*.txt` 中，由 `run_queue.py` 分配到多张 GPU 上执行：

```bash
GPUS=0,1,2,3 EVAL_GPUS=0,1 bash code/scripts/run_suite.sh            # 全部阶段
bash code/scripts/run_suite.sh final decode test analyze             # 也可以只跑指定阶段
```

| 阶段 | 内容 | 对应报告章节 | 在 6 张 4090 上的大致耗时 |
| --- | --- | --- | --- |
| `prepare` / `check` | 预处理（4k / 8k / 16k 词表）、BERTScore 复现、单元测试 | 第 1、2 章，9.2 节 | 2 分钟 |
| `baselines` | 8 个基线配置 × 3 种子（LSTM / GRU × R0 / R1 / R2，T0，T1） | 第 3、4 章，9.4 节 | 40 分钟 |
| `tuning` | 单因素调参 56 组 + 组合配置 16 组 × 2 种子（只用验证集） | 第 7 章 | 1.5 小时 |
| `ln` / `vocab` | LN 位置 × warmup 消融，词表大小对比 | 9.4 节，第 2 章 | 30 分钟 |
| `final` | 5 个最终配置 `code/configs/F_*.yaml` × 3 种子（每卡一个任务，保证计时干净） | 第 5、6 章 | 1.5 小时 |
| `ablation` | 位置编码（正弦 / 可学习 / RoPE）、参数规模（2.4M / 7.6M / 15.5M） | 9.4 节 | 40 分钟 |
| `decode` | 验证集 beam × α × checkpoint 网格，自动选出每个模型的解码设置 | 9.3 节 | 15 分钟 |
| `test` | **测试集只在这里使用一次**：贪心解码与最终解码各评估一次，并记录注意力 | 第 6、8 章，9.1、9.5 节 | 15 分钟 |
| `analyze` | 生成全部图（`outputs/figures`）和表（`outputs/tables`） | 全文 | 1 分钟 |

每次训练输出到 `outputs/<实验名>_<种子>/`，内容包括：

- `config.json`（配置与参数量）、`environment.json`；
- `history.csv`：逐 epoch 的 loss、验证 BLEU、耗时、tokens/s、显存、梯度范数；
- `grad_norms.npy`：逐 step 的裁剪前梯度范数；
- `train_summary.json`；
- `eval/*.json`（指标）与 `eval/*.pred.jsonl`（逐句译文和 BERTScore）；
- `best.pt` / `avg.pt`：权重，不提交。

## 5. 代码结构

```text
code/
├── configs/            # 基线配置 R0/R1/R2_{lstm,gru}、T0、T1；最终配置 F_R0 / F_R1 / F_R2 / F_T0 / F_T1
├── jobs/               # 各阶段任务列表（每行一条命令）
├── seq2seq/
│   ├── data.py         # 读取 jsonl、NFC 规范化、按长度分桶的 DataLoader
│   ├── tokenizer.py    # SentencePiece BPE（德英共享，只在训练集上训练）
│   ├── models/
│   │   ├── rnn.py                 # 双向编码器 + 解码器，attention = none / bahdanau / luong
│   │   ├── attention.py           # Bahdanau 加性注意力、Luong general 注意力
│   │   ├── transformer_torch.py   # T0：基于 nn.Transformer
│   │   ├── transformer_custom.py  # T1：自实现 PE / MHA / FFN / 残差 / LN，支持 Pre/Post-LN 与 RoPE
│   │   └── transformer_common.py  # 共享嵌入、位置编码、解码接口
│   ├── decoding.py     # 贪心解码；带 GNMT 长度惩罚的批量 beam search
│   ├── metrics.py      # BLEU-1/2/4（NLTK 语料级 + 13a 分词）、sacreBLEU、ROUGE-L、BERTScore
│   ├── trainer.py      # 训练循环、早停、checkpoint 平均、日志
│   └── utils.py        # 随机种子、参数统计、环境信息、BERTScore 离线缓存
├── scripts/            # prepare_data / train / evaluate / probe / analyze / count_params / run_queue / run_suite.sh ...
└── tests/              # 单元测试
```

## 6. 主要结果（测试集，3 种子均值 ± 标准差）

| 模型 | 参数 | 解码 | BLEU-1 | BLEU-2 | BLEU-4 | ROUGE-L | BERTScore F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R0 RNN（无注意力） | 7.59M | beam3, α=1.0, avg | 63.94 | 49.35 | 30.73 ± 0.15 | 61.18 | 0.8108 ± 0.0031 |
| R1 RNN + Bahdanau | 7.64M | beam10, α=0.6, avg | 70.10 | 57.59 | 39.80 ± 0.70 | 68.41 | 0.8609 ± 0.0050 |
| **R2 RNN + Luong** | 7.48M | beam10, α=1.0, avg | 71.56 | 59.50 | **41.97 ± 0.31** | **70.21** | **0.8756 ± 0.0023** |
| T0 nn.Transformer | 7.59M | beam10, α=1.0, avg | 70.44 | 58.27 | 40.50 ± 0.17 | 69.62 | 0.8734 ± 0.0014 |
| T0 nn.Transformer | 7.59M | 贪心 | 71.07 | 58.61 | 40.94 ± 0.55 | 68.95 | 0.8640 ± 0.0012 |
| T1 自实现 Transformer | 7.59M | 贪心（验证集选出） | 71.20 | 58.73 | 41.09 ± 0.75 | 69.09 | 0.8634 ± 0.0027 |

到达最佳 checkpoint 所需的训练时间：T0 321 秒，R2 644 秒（每张卡一个任务）。完整表格（含贪心解码行、训练效率与错误统计）见 `outputs/tables/`。

## 7. 选择规则

- train / valid / test 的划分保持原样；子词模型只在训练集上训练。
- 早停和超参数选择都只看验证集 BLEU-4（贪心解码）。解码设置（beam、α、checkpoint）在验证集上选定后冻结。
- 测试集只在 `test` 阶段对冻结的模型评估一次，贪心解码和最终解码两组结果都报告。
