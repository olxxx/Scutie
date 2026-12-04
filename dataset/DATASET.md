# Scutie 数据集配比与来源文档

本文档记录 **Scutie**（`139.30M` 参数，18 层扁平 Transformer，`hidden_size=768, 12Q/4KV, vocab_size=16384`）全流程 **4 个训练阶段** 与 **4 个验证/评测集** 的完整数据来源、精确配比、清洗策略与防泄漏规范。

> **开源数据集地址（ModelScope）**：[`https://www.modelscope.cn/datasets/olxxxx/Scutie`](https://www.modelscope.cn/datasets/olxxxx/Scutie)

---

## 一、魔搭数据集目录结构与获取方式

```text
dataset/                       # modelscope download --dataset olxxxx/Scutie --local_dir ./dataset
├── pretrain/                  # 原始预训练 JSONL（可选下载：可配合 scripts/pack_pretrain.py 自行打包）
│   ├── pretrain_main.jsonl
│   ├── pretrain_anneal.jsonl
│   └── pretrain_ext1024.jsonl
├── packed/                    # 预打包 uint16 二进制 token 流（可直接用于 Stage 1 / Stage 2 训练）
│   ├── train_main.bin
│   ├── train_anneal.bin
│   └── train_ext1024.bin
├── sft/                       # Stage 3A / 3B 训练集与冻结验证/测试集
│   ├── sft.jsonl
│   ├── sft_val.jsonl
│   ├── sft_eval.jsonl
│   ├── sft_1024_mix.jsonl
│   └── sft_val_1024.jsonl
└── meta/                      # 各阶段打包 meta_*.json、manifest 与统计元数据
```

```bash
# 安装魔搭 CLI 并下载完整数据集到 ./dataset
pip install modelscope
modelscope download --dataset olxxxx/Scutie --local_dir ./dataset

# （可选）若只下载了 pretrain/*.jsonl，可用自带脚本重新打包并校验：
python scripts/pack_pretrain.py --target all
python scripts/verify_pack.py --target all
```

---

## 二、全流程数据集总览

| 阶段 | 数据集文件 | 序列长度 | 规模 | 语言比例 (ZH / EN / Code) | 核心目标 |
| :--- | :--- | :---: | :--- | :---: | :--- |
| **Stage 1: 512 主预训练** | `packed/train_main.bin` + `train_anneal.bin` | `512` | **`2,188.41M` tokens** (`6,449,848` 篇) | `64.1% / 28.9% / 7.0%` | 夯实基础双语语感、百科知识、数学与代码底座 |
| **Stage 2: 1024 扩窗续训** | `packed/train_ext1024.bin` | `1024` | **`991.30M` tokens** (`2,155,319` 篇, `968,069` blocks) | `~62% / ~30% / ~8%` | 扩展原生 1024 长窗口 + 扩容知识密度至 **`3.18B` (`22.8 tok/param`)** + 零 SFT 重合长 QA 退火 |
| **Stage 3A: 512 主 SFT** | `sft/sft.jsonl` | `512` | **`475,036` 条** (`106.62M` 总 / `73.78M` 监督 tok) | `67.7% / 32.3%` | 全面指令遵循、去规格化自然身份、清洗并扩容双向翻译 (`6.79%`) |
| **Stage 3B: 1024 混合 SFT** | `sft/sft_1024_mix.jsonl` | `1024` | **`66,000` 条** (`29.33M` 总 / `20.03M` 监督 tok) | `67.3% / 32.7%` | 激活 513~1020 长多轮/长问答/长文抽取，短锚点防遗忘 |

---

## 三、Stage 1：512 主预训练（`2,188.41M` tokens）

- **打包脚本**：`scripts/pack_pretrain.py` + `scripts/verify_pack.py`
- **两阶段结构**：
  - `pretrain_main`：**`1,941.67M` tokens**（`5,637,734` 篇）
  - `pretrain_anneal`：**`246.75M` tokens**（`812,114` 篇，含 `22.7%` QA 明文 + 高纯度百科/数学/代码）
- **最大单篇原文**：`<= 510` tokens（加 `BOS/EOS` 共 `<= 512`）

| 内部源名 | 原始数据集来源 | Main (M tok) | Anneal (M tok) | 合计 (M tok) | 占比 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `zh_ufw` | `ultrafineweb_zh` | 745.00 | 55.00 | 800.00 | 36.56% |
| `en_wiki` | `wikipedia-en` | 385.00 | 34.00 | 419.00 | 19.15% |
| `zh_cosmopedia` | `chinese_cosmopedia` | 375.00 | 35.00 | 410.00 | 18.74% |
| `code_python_edu` | `python_edu` | 118.00 | 17.00 | 135.00 | 6.17% |
| `en_textbook` | `cosmopedia_en_textbook` | 100.00 | 12.00 | 112.00 | 5.12% |
| `zh_wiki` | `wikipedia-cn` | 76.00 | 14.00 | 90.00 | 4.11% |
| `en_math` | `metamath_en` / `gsm8k` | 49.83 | 12.47 | 62.29 | 2.85% |
| `sft_qa_zh` | 高质中文 QA 明文（退火期） | 0.00 | 40.00 | 40.00 | 1.83% |
| `zh_math` | `school_math_zh` | 19.00 | 7.00 | 26.00 | 1.19% |
| `en_stories` | `tinystories` | 22.00 | 0.00 | 22.00 | 1.01% |
| `zh_babylm` | `babylm_zho` | 20.00 | 0.00 | 20.00 | 0.91% |
| `code_opencoder_magpie` | `opencoder_educational` / `magpie` 代码 | 16.00 | 3.00 | 19.00 | 0.87% |
| `zh_poetry` | `chinese_poetry` | 15.69 | 1.13 | 16.81 | 0.77% |
| `sft_qa_en` | 高质英文 QA 明文（退火期） | 0.00 | 16.00 | 16.00 | 0.73% |
| `scut_intro_zh` / `en` | 华南理工大学中英介绍 | 0.15 | 0.15 | 0.31 | 0.01% |
| **合计** | — | **1,941.67** | **246.75** | **2,188.41** | **100.00%** |

---

## 四、Stage 2：1024 扩窗与扩容续训（`991.30M` tokens）

- **打包脚本**：`scripts/pack_pretrain.py --target ext1024` + `scripts/verify_pack.py --target ext1024`
- **核心设计**：
  1. **原生完整长文（`460.98M` / `46.5%`）**：6 大高质量来源全部严筛 `551..1,022` 完整自然文档（`zh_ufw >= 0.85` 严筛，0% 截断、0% 拼接）；
  2. **100% 零 SFT 重合长 QA/数学明文（`52.42M` / `5.3%`）**：反向排除 `1,018,312` 条全部 SFT/Val/Eval 哈希，仅保留干净 `{问题}\n{回答}` 明文；
  3. **防遗忘 Replay（`477.90M` / `48.2%`）**：全量 `pretrain_anneal` + 均匀抽样 `pretrain_main`，保证 512 短文与基础能力零遗忘。

| 板块 | 内部源名 | 原始数据集来源 | 篇数 | Token | 占比 | 均长 (tok) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| **6 源纯 `551..1022` 长文** | `zh_ufw` | `ultrafineweb_zh` (`score>=0.85`) | 172,532 | 130.97M | 13.21% | 759.1 |
| **(`460.98M` / `46.5%`)** | `zh_cosmopedia` | `chinese_cosmopedia` (`score>=0.80`) | 150,782 | 118.00M | 11.90% | 782.6 |
| | `en_wiki` | `wikipedia-en` | 122,612 | 94.00M | 9.48% | 766.7 |
| | `en_textbook` | `cosmopedia_en_textbook` | 56,550 | 45.00M | 4.54% | 795.8 |
| | `code_python_edu` | `python_edu` | 61,008 | 45.00M | 4.54% | 737.6 |
| | `zh_wiki` | `wikipedia-cn` | 37,755 | 28.00M | 2.82% | 741.6 |
| **独立长 QA / 多轮 / 数学** | `qa_magpie_zh` | `magpie_qwen2_pro_1m` 剩余中文长问答 | 22,508 | 15.00M | 1.51% | 666.5 |
| **(`52.42M` / `5.3%`)** | `qa_smol_en_multi` | `smol_smoltalk` 剩余英文多轮 | 14,223 | 12.76M | 1.29% | 897.3 |
| | `qa_coig_pc_zh` | `coig_pc` 剩余中文长理解 | 11,509 | 8.00M | 0.81% | 695.2 |
| | `qa_metamath_en` | `metamath_en` 剩余英文长数学 | 14,863 | 8.00M | 0.81% | 538.3 |
| | `qa_magpie_math_en` | `magpie_qwen2_pro_1m` 剩余英文数学 | 6,985 | 5.00M | 0.50% | 715.8 |
| | `qa_magpie_math_zh` | `magpie_qwen2_pro_1m` 剩余中文数学 | 5,273 | 3.66M | 0.37% | 693.9 |
| **防遗忘 Replay** | `anneal_replay` | `pretrain_anneal.jsonl` 全量 | 809,543 | 246.43M | 24.86% | 304.4 |
| **(`477.90M` / `48.2%`)** | `main_replay` | `pretrain_main.jsonl` 均匀抽样+兜底 | 669,176 | 231.47M | 23.35% | 345.9 |
| **Stage 2 合计** | — | — | **2,155,319** | **991.30M** | **100.00%** | **459.9** |

---

## 五、Stage 3A：512 主 SFT（`475,036` 条）

- **总体指标**：`475,036` 条 | 总 tokens `106.62M` | 监督 tokens `73.78M` | 多轮 `31,853` 条 | 中文 token 占比 `67.65%` | `max_tok = 512` | `0% system` 角色
- **清洗重点**：
  1. 身份集彻底去规格化与去死板“全小写”口径，补入中英对抗套话纠偏样本；
  2. 清除 `2,502` 条脏模板翻译与 `2,000` 条含中文分词空格/繁体噪声的机翻数据，补入 `15,000` 条超严筛选的双向翻译（`coig_tr 2,006` + `opus100_v4 12,994`，84 种自然问法）；
  3. 严格执行首轮前缀 `pkey` 防泄漏，清除全部与 `sft_val_1024.jsonl` 重叠的多轮前缀样本。

| 来源 (`source`) | 行数 | 总 Tokens | 监督 Tokens | 多轮数 | 中文 Token% |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `firefly` | 101,215 | 12,792,277 | 3,989,099 | 0 | 92.47% |
| `smoltalk_zh` | 89,890 | 18,123,683 | 11,095,892 | 18,948 | 96.33% |
| `magpie_zh` | 85,825 | 29,074,024 | 26,180,558 | 0 | 100.00% |
| `coig_pc` | 40,000 | 5,847,647 | 1,291,962 | 0 | 90.57% |
| `magpie_en` | 32,000 | 9,841,521 | 8,297,600 | 0 | 0.00% |
| `smol_en` | 25,957 | 10,271,912 | 7,626,662 | 12,146 | 0.01% |
| `alpaca` | 15,000 | 3,026,961 | 2,452,553 | 0 | 0.00% |
| `coig` | 13,248 | 4,348,056 | 3,558,641 | 0 | 100.00% |
| `tulu` | 13,000 | 3,705,669 | 2,591,776 | 0 | 0.09% |
| `opus100_v4` | 12,994 | 802,828 | 268,514 | 0 | 55.90% |
| `opencoder` | 8,000 | 1,454,422 | 981,454 | 0 | 0.00% |
| `code` | 6,000 | 729,268 | 458,916 | 0 | 0.00% |
| `gsm8k` | 5,000 | 989,961 | 557,914 | 0 | 0.00% |
| `magpie_math_zh` | 5,000 | 1,621,196 | 1,385,333 | 0 | 100.00% |
| `school_math_zh` | 5,000 | 629,942 | 447,643 | 0 | 100.00% |
| `self` (身份) | 4,164 | 318,137 | 187,256 | 628 | 74.25% |
| `magpie_math_en` | 3,000 | 994,157 | 813,791 | 0 | 0.00% |
| `magpie_reason_zh` | 3,000 | 1,052,727 | 900,096 | 0 | 100.00% |
| `scut` (华工常识) | 2,421 | 152,290 | 92,874 | 0 | 64.03% |
| `coig_tr` | 2,006 | 148,100 | 63,691 | 0 | 9.36% |
| `magpie_reason_en` | 2,000 | 671,865 | 518,724 | 0 | 0.00% |
| `combo` (综合人设) | 316 | 25,319 | 16,166 | 131 | 80.57% |
| **合计** | **475,036** | **106,621,962** | **73,777,115** | **31,853** | **67.65%** |

---

## 六、Stage 3B：1024 混合 SFT（`66,000` 条）

- **硬性不变量**：`max_train_tok=1020`、`max_val_tok=1020`、单轮助手回复 `L_max <= 550` tokens、`0` 截断、`0` `system` 角色、`0` 泄漏、`0` 重复。

| 形态 (`shape_type`) | 行数 | 行占比 | 总 Tok 占比 | 监督 Tok 占比 | `bs=2` 梯度权重 | 说明 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `multi_turn` | 14,500 | 22.0% | 37.9% | 44.7% | 31.4% | `smoltalk_zh_multi 7,900` + `smol_en_multi 6,600` |
| `long_qa` | 12,500 | 18.9% | 24.4% | 30.2% | 25.7% | `magpie` 双语通识/数学/代码、`coig_cqia`、`opencoder`、`tulu` 等 |
| `long_in_short_out` | 7,000 | 10.6% | 15.1% | 2.6% | 6.5% | `firefly` 阅读理解/摘要/抽取、`coig_pc` 等 |
| `short_anchor` | 30,200 | 45.8% | 22.1% | 22.1% | 34.9% | 从新版 `sft.jsonl` 分层抽样（含双向干净翻译保底） |
| `short_handgen` | 1,800 | 2.7% | 0.5% | 0.4% | 1.5% | 模板去重身份/华工常识抽样 |
| **LONG / SHORT** | **34,000 / 32,000** | **51.5% / 48.5%** | **77.4% / 22.6%** | **77.5% / 22.5%** | **63.6% / 36.4%** | — |

---

## 七、冻结验证集与全链路防泄漏规范

| 验证/评测集 | 路径 | 规模 | 说明 |
| :--- | :--- | :---: | :--- |
| Base Held-out 基准 | 五域冻结盲测文档（不入训练仓） | `53` 篇 | 5 域（`code / en_math / en_wiki / zh_math / zh_wiki`），跨代永久冻结 |
| 512 SFT 验证集 | `dataset/sft/sft_val.jsonl` | `3,065` 条 | 用于 Stage 3A / 3B 过程监控与跨版本同口径对比 |
| 512 SFT 独立测试集 | `dataset/sft/sft_eval.jsonl` | `3,066` 条 | 全程不参与选模与调参的独立盲测集 |
| 1024 长文本验证集 | `dataset/sft/sft_val_1024.jsonl` | `500` 条 | `multi_turn 200 + long_qa 200 + long_in_short_out 100` |

**防泄漏规则**：
1. 全部预训练与 SFT 均对 `heldout_docs.json` 做 `prefix40` 硬排除；
2. SFT 训练与全部 3 个 SFT 验证/测试集做 `group_id` + `conv_hash` + 首轮 `pkey` 零重叠断言；
3. Stage 2 预训练与 Stage 3A / Stage 3B 全部 SFT 样本严格零重合。
