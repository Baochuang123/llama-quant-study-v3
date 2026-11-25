# Llama 3.1 8B 量化实验 v3

主表按 E0–E7 排列。所有 PPL 表的第一行是全 FP16 基线。主表列出每项相对 E0 和相对上一项的测试 ΔPPL，以未舍入的 PPL 计算。E6 和 E7 加载同一份 E5 权重，E7 对 E6 直接比较 FP8 与 INT8 的激活量化误差对 PPL 的影响。

| 实验 | 配置 | 入口 | 上一项 | WikiText-2 PPL |
|---|---|---|---|---:|
| E0 | W16A16KV16（FP16 Baseline） | [run00_fp16.py](experiments/run00_fp16.py) | 基线 | 6.23846 |
| E1 | W16A16KV4（Naive KV4） | [run01_naive_kv4.py](experiments/run01_naive_kv4.py) | E0 | 6.50434 |
| E2 | W16A16KV4（SmoothAttention） | [run02_smoothattention_kv4.py](experiments/run02_smoothattention_kv4.py) | E1 | 6.42992 |
| E3 | W4A16KV4（SmoothAttention + RTN） | [run03_paired_rtn_w4.py](experiments/run03_paired_rtn_w4.py) | E2 | 7.06161 |
| E4 | W4A16KV4（SmoothAttention + AWQ） | [run04_paired_awq_w4.py](experiments/run04_paired_awq_w4.py) | E3 | 6.83813 |
| E5 | W4A16KV4（SmoothAttention + AWQ + BitMoD） | [run05_paired_awq_bitmod.py](experiments/run05_paired_awq_bitmod.py) | E4 | 6.77477 |
| E6 | W4A8KV4（SmoothAttention + AWQ + BitMoD + INT8 Activations） | [run06_paired_bitmod_int8.py](experiments/run06_paired_bitmod_int8.py) | E5 | 6.89293 |
| E7 | W4A8KV4（SmoothAttention + AWQ + BitMoD + FP8 E4M3FN Activations） | [run07_paired_bitmod_fp8.py](experiments/run07_paired_bitmod_fp8.py) | E6 | 6.80376 |

W、A、KV 后的数字分别表示权重、激活和 KV 缓存的位宽。所有 W4 权重均按 G128 分组。SmoothAttention 表示将 α=0.5 的 RoPE 配对平滑因子融合进 Q/K 权重。

主表 E0–E7 的原始作业编号依次为 `E0`、`E1a`、`E1b`、`E2b`、`E3b`、`E4d`、`E5b`、`E6b`。已有运行目录与 checkpoint 路径沿用这些旧编号。

### E2 的配对平滑

1. 用加载为 FP16 的原始模型处理项目内的 63,488 个 Pile 校准 token。把原来的 124 × 512 个 token 按原顺序排成 31 × 2,048，每段的位置从零开始，在启用 KV4 前收集每层、每个原生 KV head 的 RoPE 后 Key 峰值。通道 `i` 和 `i+64`（`i=0…63`）共享平滑因子。取两通道在全部校准 token 上的最大绝对值，再按 QServe 默认的 α=0.5 取平方根。固定因子保存在 `artifacts/e1b-paired-smoothing/`。[QServe SmoothAttention](https://proceedings.mlsys.org/paper_files/paper/2025/file/fbe2b2f74a2ece8070d8fb073717bda6-Paper-Conference.pdf)
2. 在内存中把尺度融合进投影权重。对每一对通道，将 `k_proj.weight` 对应的两个输出行除以因子，将 `q_proj.weight` 对应的两个输出行乘以因子。同一个 KV head 的 4 个 Query heads 共用该因子。成对缩放与 RoPE 可交换，因此在精确算术下，量化前的 QK 点积保持一致。
3. 之后沿用 E1 的 attention forward。平滑因子在校准结束后固定，而 K、V 的 KV4 量化步长和零点仍按当前 token、当前 KV head 分别动态计算。V 直接量化。

E2 支持用 `--alpha` 覆盖论文经验值，用 `--validation` 在完整 WikiText-2 验证集上比较指数。

E3–E5 均先将 E2 的 α=0.5 配对 scale 融合进 FP16 Q/K 投影，再做 W4/G128。E3 使用 RTN，E4 在平滑后的权重上运行官方 AWQ 的 AutoScale 和 AutoClip，E5 在 AWQ 的两项搜索以及最终权重量化中使用 BitMoD 码本。

E6、E7 直接加载 E5 的 `artifacts/awq-bitmod/E4d/retuned/fake_w4/`，沿用同一套动态 KV4。E6 对 E5 测量逐 token INT8 激活相对 FP16 的代价。E7 对 E6 将激活格式从 INT8 换成 FP8 E4M3FN，测试 PPL 下降 **0.08917**。

## 准备新的工作目录

在仓库根目录准备评测与校准输入。模型使用有访问权限的 Hugging Face 账号下载，或将现有 checkpoint 链接到 `weights/Llama-3.1-8B/`。WikiText-2 和 Pile 的固定版本、输入路径及校验步骤见 [数据准备说明](data/README.md)。

```bash
mkdir -p logs third_party weights
hf download meta-llama/Llama-3.1-8B --revision d04e592bb4f6aa9cfee91e2e20afa771667e1d4b --local-dir weights/Llama-3.1-8B
git clone https://github.com/mit-han-lab/llm-awq.git third_party/llm-awq
git -C third_party/llm-awq checkout --detach d6e797a42b9ef7778de8ee2352116e0f48a78d61
```

## 在 ORCD 上运行

在登录节点用当前主实验编号提交作业。每项使用一张 L40S。首次运行时先完成 E4，以生成配对平滑后的官方 AWQ 搜索结果，然后运行 E5 生成 BitMoD 权重。E5 完成后可同时提交 E6 和 E7。例如，E5–E7 默认评测完整 WikiText-2 验证集和测试集。

```bash
cd ~/projects/llama-quant-study-v3
sbatch slurm/run.sbatch E0
sbatch slurm/run.sbatch E1
sbatch slurm/run.sbatch E2
sbatch slurm/run.sbatch E3
e4=$(sbatch --parsable slurm/run.sbatch E4)
e5=$(sbatch --parsable --dependency="afterok:${e4}" slurm/run.sbatch E5)
sbatch --dependency="afterok:${e5}" slurm/run.sbatch E6
sbatch --dependency="afterok:${e5}" slurm/run.sbatch E7
```

在 Python 入口传入 `--show-config` 可查看配置。提交历史配置时用 `legacy:` 前缀消除编号歧义，例如旧 E3 为直接 KV4 的官方 AWQ 实验，当前 E3 为配对平滑的 RTN 实验。旧字母后缀编号也可通过 `legacy:E3b` 这类写法提交。

```bash
python experiments/run07_paired_bitmod_fp8.py --show-config
sbatch slurm/run.sbatch legacy:E3
```

在 `llm_quant` 环境中执行 `python -m pip install -r requirements.txt` 安装评测依赖。Slurm 使用 `llm_quant` 环境评测，用 `llm_awq` 环境调用固定版本的官方 AWQ。两个环境均使用 Python 3.10，Transformers 在评测环境为 5.10.2，在 AWQ 环境为 4.46.0。可以用 `AWQ_PYTHON` 指定 AWQ 解释器。[评测依赖](requirements.txt)

## 代码与数据

| 位置 | 用途 |
|---|---|
| [experiments/runtime.py](experiments/runtime.py) | 加载 Llama 3.1 8B Base、准备权重、安装指定 forward、记录评测结果 |
| [quantization/weights.py](quantization/weights.py) | W4 RTN、七个投影的选择、AWQ 缓存复用 |
| [quantization/prepare_awq.py](quantization/prepare_awq.py) | 在独立环境调用官方 AWQ 的 AutoScale、AutoClip 和 W4 量化 |
| [quantization/bitmod.py](quantization/bitmod.py) | 对每行每组 128 个输入权重比较四个 4-bit 码本，以组内权重 MSE 选一个 |
| [quantization/paired_smoothing.py](quantization/paired_smoothing.py) | RoPE 配对校准与 Q/K 权重融合 |
| [quantization/precision.py](quantization/precision.py) · [quantization/forward.py](quantization/forward.py) | QServe KV4 与两种 A8 数值格式，及其在 Llama forward 中的位置 |
| [evaluation/perplexity.py](evaluation/perplexity.py) | WikiText-2 raw test，2,048-token 不重叠完整块，141 块，共 288,627 个预测位置 |
| `weights/Llama-3.1-8B/` · `third_party/llm-awq/` | 链接到已有的模型文件和固定版本 AWQ 源码 |
| `data/` · `artifacts/awq-w4-g128-fp16/` | 锁定的测试文本、校准 token 以及 v3 的 FP16 AWQ 搜索和导出模型 |
| `runs/main/E<n>/` | 以新编号提交的主实验记录，包括配置、PPL、逐块 NLL、预测位置数和作业号 |
| `runs/E*/` | 原始作业记录，以历史实验编号归档 |

## 数值口径

- 原始 Hugging Face checkpoint 以 BF16 发布。v3 加载时转为 FP16，权重量化从这些 FP16 值开始。E0 使用原生 Hugging Face FP16 forward。
- W4 只处理 32 层中的 Q、K、V、O、gate、up、down 共 224 个线性投影。G128 表示每个输出行沿输入维每 128 个权重为一组。E3 与 E4 使用相同的带零点均匀 INT4 网格。E5 用 BitMoD 重新搜索 AWQ 的 scale 和 clip，每个 G128 在四个 FP4 码本中按权重重建 MSE 选择最终格式。[AWQ 固定版本](https://github.com/mit-han-lab/llm-awq/tree/d6e797a42b9ef7778de8ee2352116e0f48a78d61) · [BitMoD 作者的 AWQ 扩展](https://github.com/abdelfattah-lab/BitMoD-HPCA-25/tree/e445a5f31100a5057b4c5c4373da223ce95f1c3b/AWQ-BitMoD)
- 所有 KV4 实验选用 QServe fine-grained with zeros 格式。K 在 RoPE 后、V 在投影后，各自按 token × 原生 KV head 对 128 维计算动态范围，scale 和分数零点采用 FP16 精度。主表中从 E2 起沿用配对平滑。精度评测对每个 token 模拟写入与读出，attention 接收 FP16 重建值。HF 主评测使用整块因果 forward。[QServe KV4 参数](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/fused_attention/fused_attention_fine_grained/fine_grained_common/applyBiasRopeUpdateKVCache.h#L320-L375)
- E6/E7 在 Q/K/V 的共享输入、O 的输入、gate/up 的共享输入和 down 的输入各做一次量化与反量化（QDQ）。逐 token 用 FP32 计算 absmax，INT8 将峰值映射到 127，E4M3FN 映射到 448，然后还原为 FP16 做投影。
