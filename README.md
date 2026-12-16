# 期末项目：用 NumPy 实现 OpenCLIP ViT-B-32 图文双向检索

本项目在**纯 NumPy**（不依赖 PyTorch、open_clip、GPU）环境下，实现微调版
OpenCLIP ViT-B-32 的图像塔与文本塔前向推理，并计算对称 CLIP 对比损失，
支持“根据文字找图片”和“根据图片找 caption/headline”的双向检索。

模型权重由课程提供且保持冻结；本仓库只做前向推理与损失计算，不涉及训练。
课程原始实验说明保留在 [`ASSIGNMENT.md`](ASSIGNMENT.md)。

## 结果速览

| 检查项 | 结果 |
| --- | --- |
| `python test.py --check` | **PASS**（退出码 0） |
| 图像 / 文本嵌入与 teacher FP32 reference 的最大绝对误差 | 约 `4e-7` / `2.5e-7`（容差 `rtol=5e-4, atol=5e-5`） |
| 对称 CLIP 损失（10 对 demo） | `1.2922582147024077e-05` |
| 精选检索案例 | T2I 5/5、I2T 5/5，共 **10/10** |
| 图像 / 文本向量长度 | 约 `1.0` |

> 10/10 是课程提供的 10 个精选展示案例，**不是** 20,000 条数据上的整体准确率；
> 本项目没有在完整数据集上重新评估准确率。

## 1. 代码结构与职责

| 文件 / 目录 | 来源 | 职责 |
| --- | --- | --- |
| `image_encoder.py` | **本项目完成** | TODO-01～06：patchify、多头注意力、TransformerBlock、图像 token 构建、12 层图像塔与 CLS 池化 |
| `text_encoder.py` | **本项目完成** | TODO-07：12 层因果文本 Transformer、首个 EOT 池化与投影 |
| `clip.py` | **本项目完成** | TODO-08～09：双向余弦相似度矩阵、对称 CLIP 对比损失 |
| `preprocess_image.py` | 课程提供（未改动） | 短边 BICUBIC 缩放、中心裁剪、CLIP 均值方差归一化 |
| `preprocess_text.py` | 课程提供（未改动） | 原始 BPE merges、caption+headline 清洗、token ID 与 77 位补齐 |
| `test.py` | 课程提供（未改动） | reference 数值检查、10 个检索案例、命令行/交互入口 |
| `demo_data/` | 课程提供 | 10 张本地图片、caption/headline、`cases.json` 与独立 FP32 `reference.npz` |
| `原理解析.md` / `原理解析.docx` | 本项目整理 | 原理、公式、九个 TODO 分步说明与实测数字（学习笔记，**不是**正式实验报告） |
| `ASSIGNMENT.md` | 课程提供 | 原始课程 README |
| `requirements.txt` / `.gitignore` | 本项目添加 | 依赖清单与版本控制忽略规则 |

数据流（以 B 张图片 / B 段文本为例）：

```text
图片 [B,3,224,224]
  → 49 个 32×32 patch [B,49,3072]
  → patch 投影 + CLS + 位置编码 [B,50,768]
  → 12 × TransformerBlock（pre-norm、12 头、head_dim=64）
  → 取 CLS [B,768] → ln_post → visual.proj → L2 归一化 [B,512]

文本 [B,77]
  → 词向量 + 位置编码 [B,77,512]
  → 12 × TransformerBlock（因果注意力、8 头、head_dim=64）
  → 取首个 EOT [B,512] → ln_final → text_projection → L2 归一化 [B,512]

S = U Vᵀ                 # 余弦相似度矩阵
logits = exp(logit_scale) · S
L = 1/2 [ CE(logits, 对角线) + CE(logitsᵀ, 对角线) ]
```

## 2. 环境与依赖

- Python ≥ 3.10（实测 3.10.20、3.12.14）
- NumPy（实测 2.2.6、2.3.5）
- Pillow（实测 12.2.0、12.3.0，均带 `libjpeg-turbo`）
- 其余均为 Python 标准库

```bash
python -m pip install -r requirements.txt
```

### JPEG 解码器说明（重要）

reference 校验对图像预处理中的 JPEG 解码器构建敏感，**不是**九个 TODO 的算法问题。
实测发现：

- Pillow 的 BICUBIC 缩放在相同解码像素上结果一致；
- 但 conda 构建的 Pillow 12.0.0（`libjpeg_turbo=False`）与 pip wheel 的
  Pillow 12.2.0 / 12.3.0（`libjpeg_turbo=True`）对 gallery JPEG 解码出的像素不同，
  后者与 teacher reference 一致；
- 因此若 `test.py --check` 在图像嵌入处报不一致，请先检查：

```bash
python -c "from PIL import features; print(features.check_feature('libjpeg_turbo'))"
```

应输出 `True`。建议使用 pip wheel 版 Pillow，或课程提供的已验证 Python 环境。

## 3. 模型权重与数据获取

`openclip.npz`（约 613 MB / 584.6 MiB）与 `data.csv`（约 24 MB）**没有提交到仓库**：
GitHub 单文件限制为 100 MB，且它们属于课程提供的模型/原始数据，不属于本次实现代码。

运行前：

1. 从畅课/课程压缩包 `Python_Final_Project.zip` 中获取这两个文件；
2. 把 `openclip.npz` 放到项目根目录；
3. 执行 `python test.py --check`。

`demo_data/` 已随仓库提供，因此补上 `openclip.npz` 后即可运行默认的 10 个案例。
`data.csv` 只在全量 gallery / 数据恢复相关流程中需要，默认 demo 不依赖它。

## 4. 运行步骤

以下命令均在仓库根目录执行：

```bash
# 1) 参考向量、损失与 10 个检索案例的完整校验
python test.py --check

# 2) 任意文本找图
python test.py --text "a person riding a bicycle"

# 3) 任意图片找 caption/headline
python test.py --image "demo_data/images/n24_0001e992-dc11-5150-88f8-950f63d314c1.jpg"

# 4) 交互模式（输入文字或图片路径，q 退出）
python test.py --interactive
```

预期输出（节选）：

```text
PASS: image/text embeddings agree with teacher FP32 reference
PASS: symmetric CLIP loss = 1.2922582147024077e-05
T2I-01 PASS ...
I2T-01 PASS ...
Passed 10/10 curated examples; 10 candidates; this is not dataset accuracy.
```

## 5. 九个 TODO 的实现

| 编号 | 位置 | 做法 |
| --- | --- | --- |
| TODO-01 | `ImageEncoder.patchify` | `[B,3,224,224] → [B,3,7,32,7,32] → [B,7,7,3,32,32] → [B,49,3072]`；按行优先排列 patch，块内顺序为 C,H,W |
| TODO-02 | `MultiHeadAttention.split_heads` | `[B,L,D] → [B,L,H,64] → [B,H,L,64]`；视觉 12 头，文本 8 头 |
| TODO-03 | `MultiHeadAttention.__call__` | Q/K/V 投影、K 末两轴转置、`QKᵀ/√64`、因果 mask、减行最大值后 softmax、加权 V、并头、输出投影 |
| TODO-04 | `TransformerBlock.__call__` | `x ← x + Attn(LN1(x))`；`x ← x + MLP(LN2(x))`，MLP 使用精确 erf GELU |
| TODO-05 | `ImageEncoder.embed` | `patches @ patch_weight.T`（无 bias）+ 前置 CLS + 位置编码，输出 `[B,50,768]` |
| TODO-06 | `ImageEncoder.__call__` | `pre_norm` → 12 层非因果 block → 取 CLS → `post_norm` → `visual.proj` → L2 归一化 |
| TODO-07 | `TextEncoder.__call__` | 12 层因果 block → `post_norm` → 首个 EOT=49407 → 投影 → 归一化；EOT 之后的 token 不影响结果 |
| TODO-08 | `CLIP.similarity` | `images @ texts.T`，得到 `[N,M]` 余弦相似度矩阵 |
| TODO-09 | `CLIP.contrastive_loss` | `logits = exp(logit_scale) · S`；对 `logits` 与 `logits.T` 双向做稳定 log-sum-exp；对角线为正样本，双向平均 |

几个关键约定：

1. 注意力/MLP 的线性权重是 `[out,in]`，统一写 `x @ W.T + b`；
2. `visual.proj`、`text_projection` 是 `[in,out]`，**不要转置**；
3. 视觉塔有 `ln_pre` 与 `ln_post`，文本塔只有 `ln_final`；
4. 图像取 CLS（位置 0），文本取**首个** EOT（49407），不是平均池化；
5. 文本注意力必须 `causal=True`，图像为 `False`；本 checkpoint 没有额外的 padding-key mask；
6. 损失必须同时计算 `logits` 与 `logits.T` 两个方向。

更详细的推导、代码片段和踩坑说明见 [`原理解析.md`](原理解析.md)。

## 6. 验证记录

`python test.py --check` 会：

1. 校验 `preprocess_text` 的 token ID 与 `reference.npz['tokens']` 完全一致；
2. 校验图像/文本嵌入与独立 FP32 reference 在 `rtol=5e-4, atol=5e-5` 内一致；
3. 计算对称 CLIP loss 并检查有限且非负；
4. 跑 5 个文本→图像与 5 个图像→文本案例，检查 Top-1 是否为预期文章。

另外做了几项边界检查：

- `patchify` 与逐块裁剪再展平完全一致；
- `split_heads` 输出 `[B,H,L,64]`；
- `B=1` 时 loss 为 `0.0`，类型为 Python `float`；
- 文本中出现额外 EOT 时取第一个；把后续 token 改为不同值，池化结果不变；
- 图像/文本向量范数在 `1.0` 附近。

在 `qwen_env`（Python 3.10.20 / NumPy 2.2.6 / Pillow 12.2.0）与
Python 3.12.14 + NumPy 2.3.5 + Pillow 12.3.0 环境中均通过。

## 7. 已知限制

- 本仓库只做前向推理与损失计算，不包含训练、反向传播或微调代码；
- 由于权重 `openclip.npz` 未入库，直接 clone 后需要按第 3 节补回权重才能运行；
- 默认只验证 10 个精选 demo，不代表 20,000 条数据的泛化准确率；
- 全量 gallery 模式需要恢复课程完整数据集与 teacher 特征，本仓库不包含该流程；
- `GELU` 按课程要求用 Python 循环调用 `math.erf`，未做向量化加速；
- 数值结果依赖 Pillow 的 JPEG 解码构建，详见第 2 节。

## 8. 文档

- [`原理解析.md`](原理解析.md)：术语版/通俗版原理、九个 TODO 的分步说明、公式、实测数字与环境说明；
- [`原理解析.docx`](原理解析.docx)：同一内容的 Word 排版版（10 页）；
- [`ASSIGNMENT.md`](ASSIGNMENT.md)：课程原始 README；
- 正式实验报告 PDF 按课程 LaTeX 模板另行提交，**不是**上述 Word 学习笔记。

## 9. 提交与版本记录

仓库按模块保留了分步提交记录：

1. `chore: 导入课程起始代码与演示数据`
2. `feat(image): 完成视觉塔 TODO-01～06`
3. `feat(text): 完成文本塔 TODO-07`
4. `feat(clip): 完成相似度与对称对比损失 TODO-08～09`
5. `docs: 添加项目 README`
6. `docs: 添加原理解析与 Word 版`

查看完整历史：

```bash
git log --oneline --stat
```

## 10. 学术诚信与 AI 使用说明

课程提供了起始代码、模型权重、BPE merges 与 `demo_data`；九处 TODO 的补全、
测试和文档整理在 AI 编程助手辅助下完成。所有数值均由仓库脚本重新运行得到，
并经过独立复核。正式实验报告中的本人贡献、AI 使用说明与代码仓库地址以报告为准。
