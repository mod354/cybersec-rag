# 迭代1-网络安全领域 RAG 问答系统

本项目基于 **Qwen3.5-9B** 大模型与 **cybersec-qa-dataset-zh** 中文网络安全问答数据集，构建网络安全领域 RAG（检索增强生成）问答系统。系统通过服务器知识库检索相关资料，为用户提供带有原文引用的中文回答，支持多轮对话、流式输出和来源查阅。

- **GitHub 仓库**：[mod354/cybersec-rag](https://github.com/mod354/cybersec-rag)。

## 目前已实现内容

- **环境部署**：在 AutoDL 平台完成 RTX 4090 24GB 单卡环境下的原始 BF16 模型部署，模型、知识库与问答后端统一运行在服务器。
- **知识库构建**：完成数据清洗、问题去重与数据划分，使用 bge-small-zh-v1.5 构建持久化稠密向量索引。
- **问答功能**：实现检索增强问答、多轮追问、证据不足提示、引用编号校验和历史对话预算管理。
- **流式输出**：打通 vLLM、FastAPI 与浏览器的流式传输，支持边生成边显示，以及中途停止生成。
- **UI 定制**：采用窄导航、居中对话和来源抽屉布局。用户消息在右侧、助手回答在左侧，引用原文按需展开。

## 运行环境

- **平台**：AutoDL。
- **系统与推理环境**：Ubuntu 22.04.5，PyTorch 2.10.0+cu128，CUDA 12.8 运行时，vLLM 0.17.1。
- **GPU**：NVIDIA RTX 4090 24GB。
- **CPU**：16 vCPU Intel(R) Xeon(R) Platinum 8358P CPU @ 2.60GHz
- **关键库**：FastAPI、Uvicorn、HTTPX、PyTorch、vLLM、Transformers、NumPy。

云端使用 `cybersec-infer` 和 `cybersec-api` 两个独立环境管理推理与 Web 后端。BGE 查询编码在 CPU 上执行，生成模型使用 GPU。

## 依赖安装

以下命令在仓库根目录执行。使用 Anaconda 创建并激活本地开发环境：

```bash
conda env create -f environment.yml
conda activate cybersec-rag
python -m pip install -r requirements-dev.txt
```

云端推理与 API 依赖分别由 `deploy/install_inference.sh` 和 `deploy/install_backend.sh` 管理，使用阿里云 PyPI 镜像并固定关键版本。模型权重与独立环境保存在仓库外的 `models/`、`envs/` 目录，生成的数据与索引保存在仓库内的 `data/` 目录。

## 数据与模型

- **基础模型**：[Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B)，使用官方原始 BF16 权重。
- **Embedding 模型**：[BAAI/bge-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5)，使用 CLS 池化和 L2 归一化，输出 512 维向量。
- **向量存储**：NumPy 持久化稠密向量索引，归一化后通过点积计算余弦相似度。
- **数据集**：[cybersec-qa-dataset-zh](https://huggingface.co/datasets/uninhibited-scholar/cybersec-qa-dataset-zh)。

数据集原始包含 21,799 条 QA，删除 5 条重复问题后保留 21,794 条。按归一化问题的哈希分组划分为 train 17,405 条、dev 2,171 条和 test 2,218 条，train 数据用于构建知识库。

回答文本按 384 tokens 分块，相邻块重叠 64 tokens，并加入最多 96 tokens 的标题信息，共生成 51,870 个片段。索引保存向量、标题、原文、来源位置等信息，便于回答时查阅依据。

## 文件作用介绍

- **`scripts/download_generation_model.py`**：通过 ModelScope 下载 Qwen3.5-9B 原始权重，保存至服务器模型目录。
- **`scripts/prepare_data.py`**：读取原始 QA 数据，完成问题归一化、去重和 train／dev／test 划分。
- **`scripts/build_dense_index.py`**：按 token 长度分块，调用 BGE 模型编码，并将向量和片段信息保存到 `data/index-bge/`。
- **`app/retrieval.py`**：加载知识库索引，通过 BGE 查询编码与余弦相似度完成资料检索。
- **`app/embedding.py`**：提供 BGE 查询编码接口。
- **`app/main.py`**：实现问答 API，负责检索、提示词组装、历史控制、模型流式调用和引用编号校验。
- **`web/index.html`、`web/style.css`、`web/app.js`**：构建网页界面，实现消息显示、停止生成和引用抽屉。
- **`deploy/start_cloud.py`**：启动模型、编码器与问答 API，保留已经运行的监听服务。
- **`deploy/serve_qwen35_bf16.sh`、`deploy/warmup_model.py`**：配置 BF16 推理服务，执行生成预热并保存部署日志。

模型下载使用项目脚本执行：

```bash
python -m scripts.download_generation_model
```

该命令在安装了 ModelScope 的下载环境中运行，生成权重默认保存在 `../models/Qwen3.5-9B/`，路径相对于仓库根目录。

## RAG 数据流向说明

- **数据准备**：`prepare_data.py` 清洗并划分 QA 数据 → `build_dense_index.py` 对 train 数据分块、编码 → 保存服务器知识库索引。
- **检索阶段**：浏览器提交问题 → `app/main.py` 调用检索模块 → BGE 编码问题 → 在向量索引中筛选相关片段。
- **生成阶段**：将相关原文、当前问题和对话历史组成提示词 → Qwen3.5-9B 生成带编号引用的回答 → FastAPI 通过 SSE 持续返回文字。
- **展示阶段**：浏览器逐步显示回答 → 生成结束后完成引用编号校验 → 点击引用展开原文和数据集来源链接。

检索阶段最多保留 4 条候选资料，当前相似度门限为 0.60。缺少相关资料时，系统提示补充问题；多轮对话发送前计算 token 数，超过预算时移除最早的历史问答，保留本轮问题与证据。

## 启动方式

完成依赖安装、权重下载和知识库索引构建后，在云端仓库根目录执行：

```bash
python deploy/start_cloud.py
```

本地使用自己的实例连接信息建立 SSH 隧道，替换下方尖括号中的占位符：

```powershell
ssh -N -L 8080:127.0.0.1:8080 -p <SSH端口> -i <私钥文件> <用户名>@<实例主机>
```

保持隧道运行，在浏览器打开 [http://127.0.0.1:8080](http://127.0.0.1:8080)。模型加载和预热完成后，页面显示“可以提问”，即可开始问答。实例连接地址及端口以 AutoDL 当前信息为准。

## 系统实现与问题处理

### 环境部署与模型加载

完成 Qwen3.5-9B 原始 BF16 模型与查询编码服务部署。

- **遇到的问题**：云端访问部分下载源时出现连接、证书或域名解析问题，影响权重和依赖准备。
- **解决方法**：生成模型通过 ModelScope 下载，BGE 权重和数据集通过本地下载后上传；Python 依赖采用实际可用的阿里云镜像安装。
- **资源配置**：设置纯文本推理、8k 总上下文和并发 1，查询编码放在 CPU。一次容量测试完成了 6,950 输入 tokens 加 1,200 输出 tokens，全卡显存峰值为 22,530 MiB。

### 知识库分块与检索

使用 BGE 将 QA 资料组织为可检索、可引用的知识片段。

- **遇到的问题**：部分答案较长，直接编码完整回答会受到 Embedding 模型输入容量限制。
- **解决方法**：按照 tokenizer 的 token 数分块，使用重叠区衔接相邻内容，同时保存标题和原文位置。形成的 51,870 个片段可以独立检索并展示引用依据。

### 网页布局与流式交互

实现居中对话与按需展开的来源抽屉，回答支持基础 Markdown 显示。

- **遇到的问题**：等待完整回答返回后再展示，会让用户在生成期间持续停留在等待状态；固定的来源区域也会挤占对话空间。
- **解决方法**：采用 SSE 增量显示文字，并加入停止生成；引用来源收纳到抽屉中，通过按钮或回答中的编号打开。完成后的回答下方不展示耗时、生成方式等实验信息。
- **引用处理**：生成过程中标记引用待校验；生成结束后验证编号。停止后的文字保留在页面上，并提示该片段未完成引用校验。

### 推理加速与启动预热

在同一模型上采用单序列 CUDA Graph 解码配置。

- **遇到的问题**：原 Eager 配置的解码速度影响长回答的完成时间，重启后的首次请求也有较长等待。
- **解决方法**：采用 `FULL_DECODE_ONLY`，捕获大小设为 `[1]`；启动时执行真实生成预热，预热完成后再报告模型就绪。
- **实验结果**：同一请求固定生成 256 tokens，每种配置预热 1 次后测量 3 次。解码速度中位数从 28.68 提升至 55.86 tokens/秒，约为原来的 1.95 倍；固定工作量完成耗时从 9.005 秒降至 4.680 秒。原始 BF16 精度、上下文容量及生产输出预算保持不变。

![同模型推理速度与显存曲线](../reports/performance/inference-acceleration.png)

三个测量点的速度分别稳定在约 29 和 56 tokens/秒，提升体现在持续解码阶段。预热后显存采样保持稳定。固定生成长度下，完成时间缩短约 48%，改善了单卡问答时的持续生成速度。

## 运行截图（未微调）

### 核心交互界面

用户问题在右侧，助手回答在左侧。回答完成后不附加耗时或生成方式标签。

![真实问答界面](../reports/iteration-report/chat.png)

### 流式输出

模型生成时文字逐步显示，用户可以通过输入框旁的按钮停止生成。

![真实流式输出](../reports/iteration-report/streaming.png)

### 引用原文查阅

点击回答中的引用编号，展开对应资料和来源链接。

![真实引用来源抽屉](../reports/iteration-report/sources.png)
