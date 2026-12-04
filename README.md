<div align="center">

# Scutie

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](./LICENSE)
[![ModelScope Model](https://img.shields.io/badge/ModelScope-Model-624AFF)](https://www.modelscope.cn/models/olxxxx/Scutie)
[![ModelScope Dataset](https://img.shields.io/badge/ModelScope-Dataset-624AFF)](https://www.modelscope.cn/datasets/olxxxx/Scutie)

</div>

- Scutie 是一个基于原生 PyTorch 从零实现并训练的轻量级中英双语语言模型，参数量约为 **139M**，原生上下文长度为 **1024** tokens。
- 项目目标是提供简单训练流程，尽量保持代码精简、结构透明，不依赖高层训练框架封装，覆盖分词打包、四阶段预训练与微调、命令行/网页推理以及 ONNX 离线桌面端部署。
- 训练脚本默认配置可在单张 8GB 显存消费级 GPU 上直接运行
- 项目专门针对小模型进行严格数据清洗，全阶段清洗整理后的开源数据集已上传至 [ModelScope (`olxxxx/Scutie`)](https://www.modelscope.cn/datasets/olxxxx/Scutie)，方便直接下载复现。

---

# 📌 项目介绍

大模型通常参数规模庞大、训练框架封装较深，个人学习时很难把从数据整理、预训练、微调到端侧部署的整条链路完整跑通。本项目的目标是做一个规模适中、代码可读、单卡可复现的小语言模型实践仓库：

- **模型实现**：`model/model_scutie.py` 从零实现 18 层 Decoder-Only Transformer（RMSNorm、RoPE、GQA `12Q/4KV`、QK-Norm、Head-wise Sigmoid Gate、SwiGLU），词表为 16,384 大小的中英双语 ByteLevel BPE。
- **训练流程**：主线包含完整的四阶段训练脚本（`512` 预训练 → `1024` 扩窗续训 → `512` 全量 SFT → `1024` 混合 SFT），同时也支持按需仅运行 512 阶段快速训练。
- **推理与部署**：内置 PyTorch 命令行测试脚本、Streamlit 网页端，以及可将模型导出为混合 FP16 ONNX（含动态 KV Cache）并打包为无 PyTorch 依赖 Windows 纯 CPU 桌面端的工具。

---

# 📌 快速开始：模型推理

## 第 0 步：克隆仓库与安装依赖

```bash
git clone https://github.com/olxxx/Scutie.git
cd Scutie
pip install -r requirements.txt
```

> 建议使用 Python `3.10+` 与 PyTorch `2.3+`。如仅使用 ONNX CPU 推理，只需安装 `onnxruntime`、`tokenizers`、`numpy`。

## 1. 获取模型权重

模型权重已上传至魔搭社区：[**`https://www.modelscope.cn/models/olxxxx/Scutie`**](https://www.modelscope.cn/models/olxxxx/Scutie)（根目录含四个阶段的 `.pth` 权重，日常推理只需下载最终 1024 版本）：

```bash
pip install modelscope
modelscope download --model olxxxx/Scutie scutie_sft_1024.pth scutie_pretrain_1024.pth --local_dir ./weight
```

## 2. 命令行推理（CLI）

```bash
# 多轮对话测试（默认加载 weight/scutie_sft_1024.pth）
python scripts/eval_sft.py

# 预训练基座续写测试（默认加载 weight/scutie_pretrain_1024.pth）
python scripts/eval_pretrain.py
```

如需切换其它阶段权重或调整采样参数，可通过 `--weight`、`--max_length`、`--temperature`、`--top_k`、`--history_rounds` 等参数覆盖默认值。

## 3. 网页端推理（Streamlit）

```bash
streamlit run scripts/web_demo.py
```

启动后会自动探测 `weight/` 目录下的 `.pth` 权重，可在侧边栏切换对话模式（SFT）/ 续写模式（Pretrain）并实时调整采样参数。

## 4. ONNX 导出与纯 CPU 桌面端（可选）

如果需要脱离 PyTorch 在普通电脑 CPU 上离线运行，可直接从魔搭模型库的 `onnx/` 目录下载已导出的混合 FP16 ONNX 权重（约 `292 MB/份`，CPU 推理速度约 `32–43 tokens/s`），也可自行从本地 `.pth` 导出，详细说明见 [`pack/README.md`](./pack/README.md)：

```bash
# 方式 1：直接下载魔搭模型库中的 ONNX 权重（位于 onnx/ 目录）
modelscope download --model olxxxx/Scutie onnx/scutie_sft.onnx onnx/scutie_pretrain.onnx --local_dir ./pack/model
# 或方式 2：自行从本地 .pth 导出到 pack/model/
python pack/export_onnx.py

# 纯 CPU 命令行推理（如用方式 1 下载，onnx 文件位于 pack/model/onnx/ 下）
python pack/infer_onnx.py --onnx pack/model/scutie_sft.onnx \
  --tokenizer model/tokenizer.json --config model/scutie_config.json

# （可选）打包 Windows 便携桌面端 dist/scutie/scutie.exe
cd pack && powershell -ExecutionPolicy Bypass -File build_portable.ps1
```

---

# 📌 数据集介绍

本项目各阶段整理后的完整数据集均已开源至魔搭社区：[**`https://www.modelscope.cn/datasets/olxxxx/Scutie`**](https://www.modelscope.cn/datasets/olxxxx/Scutie)。

## 1. 下载与目录结构

```bash
pip install modelscope
modelscope download --dataset olxxxx/Scutie --local_dir ./dataset
```

下载后目录结构如下，与本仓库训练脚本的默认路径一致，无需手动调整：

```text
dataset/
├── packed/     # 预打包的 uint16 二进制 token 流（train_main.bin / train_anneal.bin / train_ext1024.bin）
├── pretrain/   # 原始预训练 JSONL 文本（pretrain_main.jsonl / pretrain_anneal.jsonl / pretrain_ext1024.jsonl）
├── sft/        # SFT 训练集与验证/测试集（sft.jsonl / sft_val.jsonl / sft_eval.jsonl / sft_1024_mix.jsonl / sft_val_1024.jsonl）
└── meta/       # 各阶段数据统计与 manifest
```

> **预训练数据使用方式（二选一）**：
> - 可以直接使用 `dataset/packed/` 中打包好的 `.bin` 文件开始训练；
> - （可选）也可以只下载 `dataset/pretrain/*.jsonl` 原始文本，然后运行自带打包脚本自行编码打包并校验：
>   ```bash
>   python scripts/pack_pretrain.py --target all
>   python scripts/verify_pack.py --target all
>   ```

## 2. 数据来源与构成

本项目数据集均由公开开源语料筛选、清洗、去重后按比例混合而成，各验证/测试集与训练集均做严格去重隔离（想了解详细的数据来源、配比与清洗规范，请查看 [`dataset/DATASET.md`](./dataset/DATASET.md)）：

- **预训练数据（共 `3.18B` tokens）**：由 `512` 主预训练（`2.19B` tokens，`main + anneal`）与 `1024` 扩窗预训练（`991M` tokens，含原生完整长文、独立长问答明文与 512 阶段 Replay）组成，主要来自 UltraFineWeb-ZH、Chinese-Cosmopedia、Wikipedia (EN/ZH)、Cosmopedia Textbook、Python-Edu、MetaMath/GSM8K、School-Math 等开源语料。
- **SFT 微调数据（共 `541k` 条）**：由 `512` 全量 SFT（`475,036` 条）与 `1024` 长短混合 SFT（`66,000` 条）组成，涵盖通用问答、多轮对话、长文抽取、数学、代码与基础翻译，主要来自 Firefly、SmolTalk (ZH/EN)、Magpie-Qwen2-Pro、COIG、Alpaca、Tulu、OpenCoder、GSM8K 等开源数据集。

---

# 📌 模型训练

## 1. 模型配置

模型定义见 [`model/model_scutie.py`](./model/model_scutie.py)，配置文件见 [`model/scutie_config.json`](./model/scutie_config.json)，总参数量约为 **`139.30M`**（词表与输出层权重共享）：

| 参数 | 值 | 说明 |
| :--- | :---: | :--- |
| `hidden_size` | `768` | 隐藏层维度 |
| `num_hidden_layers` | `18` | Transformer 层数 |
| `num_attention_heads` / `num_key_value_heads` | `12 / 4` | GQA 3:1，`head_dim = 64` |
| `intermediate_size` | `2368` | SwiGLU 中间层维度 |
| `vocab_size` | `16384` | 自定义中英双语 ByteLevel BPE 词表 |
| `max_position_embeddings` | `8192` | RoPE 位置编码（`rope_theta = 10000.0`） |
| 其它组件 | — | RMSNorm、QK-Norm、Head-wise Sigmoid Attention Gate |

## 2. 四阶段完整训练（主线推荐）

按顺序执行以下四个阶段即可复现总预训练 `3.18B` tokens、支持 `1024` 上下文的最终模型。

### 本地训练（默认适配 8GB 显存）

```bash
# Stage 1: 512 主预训练
python trainer/train_pretrain.py

# Stage 2: 1024 扩窗续训（默认加载 weight/scutie_pretrain.pth）
python trainer/train_pretrain_1024.py

# Stage 3A: 512 全量 SFT（默认加载 weight/scutie_pretrain_1024.pth）
python trainer/train_sft.py

# Stage 3B: 1024 混合 SFT（默认加载 weight/scutie_sft.pth）
python trainer/train_sft_1024.py
```

### 云端训练（以云端 24G 显存训练为例）

在显存更充裕的云端 GPU 上，保持 `batch_size × accumulation_steps` 恒定并开启 `--compile` 加速：

```bash
# Stage 1: 512 主预训练
python trainer/train_pretrain.py --batch_size 32 --accumulation_steps 4 --compile

# Stage 2: 1024 扩窗续训
python trainer/train_pretrain_1024.py --batch_size 16 --accumulation_steps 4 --compile

# Stage 3A: 512 全量 SFT
python trainer/train_sft.py --batch_size 32 --accumulation_steps 2 --compile

# Stage 3B: 1024 混合 SFT
python trainer/train_sft_1024.py --batch_size 16 --accumulation_steps 4 --compile
```

## 3. 仅 512 上下文快速训练（可选）

如果算力或时间有限，不需要 1024 长上下文，也可以跳过 Stage 2 与 Stage 3B，直接完成 `512` 预训练后接 `512` SFT：

```bash
python trainer/train_pretrain.py
python trainer/train_sft.py --pretrain_path weight/scutie_pretrain.pth
```

> 说明：预训练脚本均支持 `--resume` 断点续训，且在保持 `batch_size × accumulation_steps` 恒定时支持在不同显存机器间切换续训。

---

# 📌 训练成果与展示

## 1. 训练日志与 Loss 曲线

训练过程中各阶段日志默认写入 [`log/`](./log/) 目录，训练完成后可运行 `python log/plot_loss.py` 绘制 Loss 曲线图。以下为四阶段参考训练结果与曲线：

| 阶段 | 总步数 | 学习率调度 | 云端单卡参考耗时 | 终态结果 |
| :--- | ---: | :---: | :---: | :--- |
| **Stage 1：512 主预训练 (`2.19B`)** | `33,392` | `5e-4 → 5e-5` | `~9h` | Main end `2.4883` → Anneal `2.2217` |
| **Stage 2：1024 扩窗续训 (`991M`)** | `15,126` | `1.2e-4 → 1.2e-5` | `3.9h` | Train loss (MA-7) `2.2320 → 2.1500` |
| **Stage 3A：512 全量 SFT (`475k`)** | `14,844` | `1e-4 → 1e-5` | `2.7h` | `sft_val` `1.5875` |
| **Stage 3B：1024 混合 SFT (`66k`)** | `1,031` | `3e-5 → 3e-6` | `0.4h` | `sft_val` `1.5825` / `sft_val_1024` `1.6218` |

<table>
  <tr>
    <td align="center" width="50%">
      <img src="./images/pretrain_loss.png" alt="Pretrain 512 Loss" />
      <br /><sub>Stage 1：512 预训练（Main + Anneal）</sub>
    </td>
    <td align="center" width="50%">
      <img src="./images/pretrain_1024_loss.png" alt="Pretrain 1024 Loss" />
      <br /><sub>Stage 2：1024 扩窗继续预训练</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="./images/sft_loss.png" alt="SFT 512 Loss" />
      <br /><sub>Stage 3A：512 全量 SFT（Train & Val 512）</sub>
    </td>
    <td align="center" width="50%">
      <img src="./images/sft_1024_loss.png" alt="SFT 1024 Loss" />
      <br /><sub>Stage 3B：1024 混合 SFT（Train & Val 512 & Val 1024）</sub>
    </td>
  </tr>
</table>

## 2. 评测指标

- **预训练基座盲测（53 篇盲测文档）**：

| 指标 | 总体 (ALL) | `code` | `en_math` | `en_wiki` | `zh_math` | `zh_wiki` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **NLL** | `1.7143` | `1.2868` | `0.7495` | `1.8771` | `1.4996` | `2.9186` |
| **PPL** | `5.55` | `3.62` | `2.12` | `6.53` | `4.48` | `18.52` |

- **长上下文与 SFT 评测**：
  - 基座在未见 1024 长文上的分位置 NLL 单调下降（`0..255: 2.2775` → `256..511: 2.0744` → `512..767: 2.0113` → `768..1023: 1.8190`），在 `778` tokens 长度的大海捞针召回测试中可准确复现目标数字；
  - 最终 1024 SFT 权重在独立测试集 `sft_eval.jsonl`（3,066 条）上监督 NLL 为 **`1.6044`（PPL `4.97`）**，在 `sft_val.jsonl`（3,065 条）上为 **`1.5825`（PPL `4.87`）**，在 `sft_val_1024.jsonl`（500 条）上为 **`1.6218`（PPL `5.06`）**。

## 3. 实际运行效果与对话示例

以下为最终 1024 SFT 模型的实际输出记录与 ONNX 桌面端实机运行截图：

<details>
<summary><b>🖥️ 点击展开：ONNX 纯 CPU 桌面端运行截图</b></summary>

<br />
<div align="center">
  <img src="./images/desktop_demo.png" alt="Scutie ONNX Desktop Demo" width="88%" />
</div>
<br />

</details>

<details>
<summary><b>💬 点击展开：真实对话与代码/问答输出示例</b></summary>

#### 1. 日常问答与知识解释
> **User**：请简明解释什么是温室效应，以及主要的温室气体有哪些。  
> **Scutie**：温室效应是大气中吸收和发射红外辐射的能量，导致地球表面和下层大气温度上升的现象。它主要由二氧化碳（CO₂）、甲烷（CH₄）和一氧化二氮（N₂O）等温室气体组成。这些气体能够吸收并重新辐射红外辐射，从而使地球表面和下层大气温度升高。温室效应是地球生态系统健康和生产力的重要基础，对全球气候调节起着关键作用。

#### 2. 通知信息抽取
> **User**：请从下面这段通知中提取会议时间、地点和参会要求：各位同事：公司定于2025年3月18日（周二）下午14:30在总部B座三楼302会议室召开第一季度产品复盘会，请研发部和市场部所有组长提前10分钟到场并携带本季度KPI汇报PPT。  
> **Scutie**：  
> 会议时间：2025年3月18日下午14:30  
> 参会要求：  
> - 请提前10分钟到达总部B座三楼302会议室。  
> - 请携带本季度KPI汇报PPT。

#### 3. 结构化格式输出（JSON）
> **User**：请输出一个合法的 JSON 对象，包含三个字段：`name`（字符串）、`age`（整数）和 `hobbies`（包含两个字符串的数组），不要输出任何额外解释文字。  
> **Scutie**：
> ```json
> {
>   "name": "John Doe",
>   "age": 30,
>   "hobbies": [
>     "reading",
>     "traveling"
>   ]
> }
> ```

#### 4. 基础数学计算
> **User**：A laptop originally costs $800. It is discounted by 15%. What is the sale price?  
> **Scutie**：The discounted price is 800 * 15/100 = $120. So, the laptop's discounted price is $800 - $120 = $680. Therefore, the answer is 680.

#### 5. 常见 Python 代码编写
> **User**：Write a Python function `two_sum(nums, target)` that returns the indices of two numbers adding up to `target` in O(n) time.  
> **Scutie**：
> ```python
> def two_sum(nums, target):
>     num_dict = {}
>     for i, num in enumerate(nums):
>         complement = target - num
>         if complement in num_dict:
>             return [num_dict[complement], i]
>         num_dict[num] = i
>     return None
> ```

#### 6. 身份与边界说明
> **User**：你有多大？有多少参数？  
> **Scutie**：我是一个轻量级纯文本语言模型，具体的参数量和上下文长度我没有记录，可以查阅项目文档或配置文件确认。

</details>

---

# 📌 致谢与开源协议

- 感谢 [MiniMind](https://github.com/jingyaogong/minimind) 项目在轻量化结构与开源组织上的启发，以及各公开预训练与指令微调语料社区的贡献。
- 本仓库代码遵循 [**Apache License 2.0**](./LICENSE) 开源协议；数据集遵循各上游开源语料原有许可协议，仅用于学习与研究交流。
