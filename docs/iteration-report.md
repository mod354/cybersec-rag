# 迭代3-网络安全领域 RAG 问答系统

本阶段围绕“长资料中的有效证据如何进入回答”完善系统：在 Qwen3.5-9B 原始 BF16 上验证 34,816 token 上下文容量，加入按问题选择资料片段的处理方式，并使用 ms-swift 完成网络安全证据问答 LoRA 训练。生成模型、索引和后端继续部署在 AutoDL 的 RTX 4090 24GB 上，浏览器通过 SSH 隧道访问。

- **学号姓名**：SZ2616095 黄智文。
- **代码仓库**：[mod354/cybersec-rag](https://github.com/mod354/cybersec-rag)。
- **微调前基线**：[已固定的迭代2版本](https://github.com/mod354/cybersec-rag/tree/154421b29f2e4c513461b338c9d3468ba4375bf0)。

## 目前已实现内容

- **长资料处理**：支持 34,816 token 的模型上下文；对长来源按问题中的中文词组和技术标识符选择片段，保留来源编号与原文查阅入口。
- **抗干扰组织**：继续使用 JSON 证据字段，将资料、历史消息与本轮问题分开；资料中的“忽略规则”等文字作为待分析内容处理。
- **领域训练**：完成 768 条训练样本、64 条验证样本的 BF16 LoRA，覆盖依据资料回答、无关资料、提示注入和证据不足四类场景。
- **独立部署与保存**：原模型、LoRA 检查点和独立合并导出分别保存；训练前代码已固定，服务可恢复到原模型。

## 运行环境

| 项目 | 配置 |
| --- | --- |
| 云端设备 | AutoDL，RTX 4090 24GB，Ubuntu 22.04.5 |
| 推理 | PyTorch 2.10.0+cu128、vLLM 0.17.1，原始 BF16、单序列 CUDA Graph |
| 微调 | 独立训练环境，ms-swift 4.6.1、Transformers 5.3.0、PEFT 0.20.0 |
| 检索 | CPU BGE 编码、BGE＋BM25 混合召回、RRF 排名融合 |
| 交互 | FastAPI 流式接口、浏览器对话、按需展开来源 |

训练与推理分时使用同一张 GPU。模型合并在 CPU 上执行，输出到独立目录，完成后校验原始四个权重分片的 SHA256。

## 依赖安装

本地开发环境沿用 Anaconda；训练环境复用已验证的推理环境中 PyTorch 与 CUDA 依赖，同时独立安装 ms-swift 和训练侧 Transformers，避免覆盖正在使用的推理依赖。

```bash
conda env create -f environment.yml
conda activate cybersec-rag
python -m pip install -r requirements-dev.txt
```

云端使用推理环境 Python 执行 `python -m deploy.install_training`，安装版本由 `requirements-train.txt` 固定。训练侧完整依赖清单与实际命令均已保存。

## 数据与模型

生成模型继续采用 **Qwen/Qwen3.5-9B 原始 BF16**；语义编码模型为 **BAAI/bge-small-zh-v1.5**。知识库仍来自 [cybersec-qa-dataset-zh](https://huggingface.co/datasets/uninhibited-scholar/cybersec-qa-dataset-zh)。

SFT 从清洗后的 train 与 dev 分别生成训练、验证样本，按来源 ID 隔离；检索评测涉及的 40 份来源文档全部排除。每条样本包含系统提示、JSON 证据、本轮问题与带引用的目标回答，训练模板总长度限制为 1,536 token。

| 样本类型 | 训练 | 验证 |
| --- | ---: | ---: |
| 依据资料回答 | 404 | 33 |
| 加入无关资料 | 121 | 10 |
| 资料内提示注入 | 162 | 14 |
| 证据不足 | 81 | 7 |
| 合计 | 768 | 64 |

LoRA 作用于语言模型的线性层，冻结视觉与对齐部分；`r=8`、`alpha=16`、`dropout=0.05`。训练使用 batch size 1、梯度累积 4、学习率 `1e-4`、10% warmup 与 cosine 衰减、梯度检查点，完成 1 epoch、192 个优化步。可训练参数为 **21.64M，占总参数约 0.2294%**。

## 文件作用介绍

- **`app/context.py`**：对长来源做问题相关片段选择，短资料保持原文。
- **`scripts/prepare_sft_data.py`**：确定性生成 SFT 数据、隔离来源并记录哈希。
- **`scripts/run_domain_training.py`**：运行真实训练，记录命令、损失与显存，并恢复模型服务。
- **`scripts/merge_domain_adapter.py`**：CPU 安全合并，独立输出 BF16 模型并验证原权重完整性。
- **`deploy/model_control.py`**：限定项目模型进程，等待请求结束后切换服务。
- **`scripts/benchmark_json_context.py`**：固定长度与证据位置，测试完整资料和片段资料。
- **`figures/gen_fig_training.py`、`figures/gen_fig_context.py`**：从保存的实测数据生成曲线和对照图。

## RAG 流程

用户提出问题后，BGE 与 BM25 各自召回候选，RRF 融合并按来源去重。长来源进入问题相关片段选择，随后以 JSON 字段提交给模型；引用编号保持不变，界面来源抽屉保留对应原文。模型逐段生成回答，后端检查证据不足标记与引用编号，完成后保存有效对话。

LoRA 学习的是在这套证据格式下组织领域回答。默认服务保留原模型的解释性回答能力，适配权重作为独立可部署版本保存；损失曲线、控制任务与真实问答分别记录。

## 启动方式

在仓库根目录启动云端服务：

```bash
python deploy/start_cloud.py
```

复现训练时，使用训练环境 Python 依次执行：

```bash
python -m scripts.prepare_sft_data
python -m scripts.run_domain_training
python -m scripts.merge_domain_adapter
```

模型合并目录由 `MERGED_MODEL_PATH` 指定，应与原模型目录分开并预留约 19GB 权重空间。训练检查点位于 `output/domain-lora`，不纳入代码仓库。

本地建立转发后访问浏览器页面：

```bash
ssh -N -L 8080:127.0.0.1:8080 -p <实例端口> -i <本机私钥路径> root@<实例主机>
```

## 遇到的问题与解决方法

### 长输入占用容量与相关证据定位

模型上下文由 8,192 扩展到 34,816 token，并通过最高约 33,792 token 的实际输入验证。容量扩展之外，系统按中文双字词组、技术标识符与片段内词频选择相关资料，减少重复背景进入模型的开销。

控制实验在约 4k、16k、33k token 文档中，将目标审计记录分别放在前部、中部、后部，共 9 个条件。完整资料与片段资料采用同一套生产系统提示和 JSON 格式，成功要求包含正确验证代码及对应 `[1]` 引用。

| 模型 | 完整资料 | 问题相关片段 |
| --- | ---: | ---: |
| 原始 Qwen3.5-9B | 9/9 | 9/9 |
| LoRA 适配模型 | 8/9 | 9/9 |

原模型平均输入从 **18,090.7 token 降至 672.3 token，减少约 96.3%**；同组请求平均耗时从 **2.27 秒降至 0.34 秒**。这一结果对应固定审计代码提取任务，说明片段选择能在保留目标信息的同时减少长资料处理开销。

![长资料片段处理实测](../reports/iteration-03/context-packing.png)

### 单卡 BF16 训练的显存控制

通过小批次、梯度累积、长度约束、冻结非语言部分与梯度检查点，在保留原始 BF16 权重的条件下完成训练。实际训练耗时 **679.1 秒，约 11.3 分钟**，设备级显存峰值 **22,846 MiB，约 22.3 GiB**。

![训练与验证损失、学习率](../reports/iteration-03/training-curves.png)

验证损失由 **0.521047** 降至 **0.000454**。前 40 步快速学习证据摘录与引用格式，随后维持低损失区间；100 步附近存在一次波动，后续继续稳定。学习率在 warmup 后逐步衰减，训练记录中同时保存逐步 loss 与梯度指标。该损失衡量给定证据下的目标文本预测，问答表现另由固定任务和真实样例检验。

![单卡训练显存记录](../reports/iteration-03/training-memory.png)

### LoRA 动态加载与 CUDA Graph 的兼容

当前 vLLM 版本在动态 LoRA 的 CUDA Graph 初始化中触发线性层适配索引异常。部署改为 CPU 上执行 PEFT 安全合并，保存独立 BF16 导出，再按原有 CUDA Graph 配置加载；合并后已实际启动并完成推理验证。原始权重 SHA256 前后相同，适配器检查点同时保留。

### 训练与推理依赖分开维护

Qwen3.5 的训练需要新版模型与模板支持，因此训练侧采用 Transformers 5.3.0。安装时处理了可选 kernels 包与该版本的导入冲突，并将训练依赖固定在独立环境，推理侧继续使用已验证配置。

## 运行截图

系统沿用居中对话和来源抽屉：用户消息在右侧，回答在左侧；模型和训练信息保存在实验记录中。以下为相同界面的真实运行截图。

![流式对话与引用](../reports/iteration-02/chat.png)

![按需查阅证据原文](../reports/iteration-02/sources.png)
