# 逐句译｜从 LSTM 到 Transformer 的英中短句翻译

用同一套英中句对研究固定向量、加性注意力和 Transformer 对短句翻译的影响。当前版本包含 Tatoeba 数据预处理、共享 BPE、固定向量 LSTM 训练和命令行推理。

## 组员与分工

| 成员 | 姓名 | 学号 | 负责模块 |
| --- | --- | --- | --- |
| A | 吴泽澔 | 241850003 | 数据预处理、BPE 分词、共享训练流程与固定向量 LSTM 基线 |
| B | 胡源鹏 | 241870045 | LSTM 加性注意力、源序列掩码与注意力权重导出 |
| C | 杨致远 | 241230039 | 小型 Transformer、注意力掩码、模型训练与自回归推理 |
| D | 李熙 | 241830165 | 三组统一评测、分句长结果与误差分析、README 复现验证 |

## 环境

使用 Python 3.11 和 PyTorch 2.10。以下命令在仓库根目录执行。

```sh
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate
```

有兼容 NVIDIA GPU 的 Windows 或 Linux 环境可以先安装 CUDA 12.8 构建。CPU 环境可使用下面的 CPU 命令。macOS 直接安装依赖即可。其他 CUDA 构建见 [PyTorch 安装说明](https://pytorch.org/get-started/previous-versions/)。

```sh
# NVIDIA CUDA 12.8
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
# Windows / Linux CPU（与上一条选其一）
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

## 数据预处理与分词

从 [ManyThings 英中句对下载页](https://www.manythings.org/anki/) 下载 `cmn-eng.zip`，放到 `data/raw/`。已验证快照的 SHA-256 为 `d606361aa7312dcdfb15ef4fc51cb1e7ed8bc2dc608a7b192626cd36e8403106`。

```sh
python -m nmt.data --zip data/raw/cmn-eng.zip
```

脚本保留署名，归一化英文空白与字符，中文统一成简体，再按英文源句分组切分。分组键忽略大小写，模型输入保留大小写。同一英文的多条译文在同一 split 中，训练时展开为句对，验证时保留多参考。

| 划分 | 英文源句 | 去重后英中句对 |
| --- | ---: | ---: |
| 训练 | 24,155 | 25,535 |
| 验证 | 3,019 | 3,179 |
| 测试 | 3,019 | 3,183 |

仅使用训练集拟合 4,000 词表的共享 SentencePiece BPE。默认输出在 `data/processed/`，包含三个 JSONL、`tokenizer.model` 与记录切分种子和文件哈希的 `manifest.json`。可用 `--output` 指定独立的输出目录。

## 训练和推理

```sh
# 小规模验证流程
python -m nmt.train --run-dir runs/lstm-smoke --epochs 1 --train-limit 256 --valid-limit 64
# 完整数据训练
python -m nmt.train --run-dir runs/lstm --epochs 20
# 加载权重和其中保存的分词器进行推理
python -m nmt.translate --checkpoint runs/lstm/best.pt --text "Thank you very much."
```

训练自动选择 CUDA 或 CPU，也可通过 `--device cpu` 显式使用 CPU。每次训练使用新的 `--run-dir`。运行目录包含 `config.json`、每轮训练损失及验证集 chrF 的 `metrics.jsonl`，以及按验证集 chrF 选出的 `best.pt`。

### 基线运行记录

种子 42，在 RTX 4070 Laptop GPU 上用 25,535 个训练句对训练 20 轮。以验证集 chrF 选择第 20 轮 checkpoint，再在 3,019 个独立测试源句上评估。指标使用 SacreBLEU 2.5.1 的多参考 chrF，解码使用贪心策略。

| 训练轮数 | 训练 token 交叉熵（第 1 → 20 轮） | 验证集 chrF | 测试集 chrF |
| ---: | ---: | ---: | ---: |
| 20 | 5.5328 → 2.8355 | 10.58 | 10.47 |

该次全量训练使用 Python 3.10.19 和 PyTorch 2.1.2（CUDA 12.1）。推荐环境 PyTorch 2.10.0（CUDA 12.8）另行验证了小样本训练、checkpoint 加载和推理。

## 模型设计

编码器和解码器各用一层 LSTM，词嵌入维度 128，隐藏维度 192。编码器的最终隐藏状态和细胞状态用于初始化解码器。固定的编码摘要与每步的目标词嵌入拼接后送入解码器。训练用右移目标序列做 teacher forcing，交叉熵忽略 padding。推理从 BOS 开始做贪心解码，遇到 EOS 结束。

代码入口是 `nmt/data.py`（预处理与分词）、`nmt/model.py`（模型）、`nmt/train.py`（训练和验证）、`nmt/translate.py`（推理）。

## 数据署名与参考

- 语料来自 [Tatoeba](https://tatoeba.org/en/terms_of_use)，由 [ManyThings](https://www.manythings.org/anki/) 整理。使用快照中的句子按 CC BY 2.0 France 署名，原始句子作者信息在每条数据的第三列，预处理结果保留该信息。
- [SentencePiece](https://github.com/google/sentencepiece) 与 [SacreBLEU](https://github.com/mjpost/sacrebleu) 采用 Apache-2.0 许可证。中文繁简转换使用 [opencc-python-reimplemented](https://github.com/yichen0831/opencc-python)。
- [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
