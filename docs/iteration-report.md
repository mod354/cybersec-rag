# 迭代2-网络安全领域 RAG 问答系统

本阶段在 Qwen3.5-9B 原始 BF16 与 BGE 知识库的基础上，加入 BM25、排名融合和可选重排，完善证据组织与引用校验。系统结合语义相似性和技术术语匹配，将相关资料交给模型生成带引用的回答，并保留流式对话和来源查阅体验。

- **学号姓名**：SZ2616095 黄智文。
- **代码仓库**：[mod354/cybersec-rag](https://github.com/mod354/cybersec-rag)。
- **微调前版本**：[迭代2代码与实测记录快照](https://github.com/mod354/cybersec-rag/tree/codex/iteration-02-pre-lora)。

## 目前已实现内容

- **混合检索**：BGE 语义召回与 BM25 词项召回分别取得候选，通过 RRF 合并排名，按来源文档去重。
- **可选重排**：接入 bge-reranker-base，在候选集上执行交叉编码；默认采用混合检索，兼顾检索效果和交互等待时间。
- **证据组织**：将资料组织为 JSON 字段，明确区分资料内容、历史对话和本轮问题。
- **引用处理**：忽略代码中的数组下标，对正文中的引用编号进行校验；模型明确报告证据不足时，返回统一提示。
- **固定评测**：制作 40 道独立改写的来源检索题，划分为 14 道开发题、26 道冻结测试题，保存题目、来源 ID、哈希与逐题结果。

## 运行环境

- **平台**：AutoDL，Ubuntu 22.04.5，NVIDIA RTX 4090 24GB。
- **推理环境**：PyTorch 2.10.0+cu128、vLLM 0.17.1，生成模型保持原始 BF16。
- **服务框架**：FastAPI、Uvicorn、HTTPX。
- **检索计算**：NumPy、SciPy、scikit-learn；BGE 查询编码和可选重排在 CPU 上运行。

## 依赖安装

在仓库根目录准备开发环境：

```bash
conda env create -f environment.yml
conda activate cybersec-rag
python -m pip install -r requirements-dev.txt
```

生成模型与编码模型使用独立推理环境；重排权重可通过 `python -m scripts.download_reranker` 下载。

## 数据与模型

- **生成模型**：Qwen/Qwen3.5-9B。
- **Embedding 模型**：BAAI/bge-small-zh-v1.5，512 维向量，CLS 池化与 L2 归一化。
- **重排模型**：BAAI/bge-reranker-base，固定 revision 为 `2cfc18c9415c912f9d8155881c133215df768a70`。
- **知识库**：[cybersec-qa-dataset-zh](https://huggingface.co/datasets/uninhibited-scholar/cybersec-qa-dataset-zh)，17,405 条 train QA、51,870 个文本块。公开资料按数据集许可保留来源。

BM25 使用中文单字、相邻双字和英文技术标识符作为词项，参数为 `k1=1.2`、`b=0.75`。每路召回 24 个候选来源，使用常数 60 的 RRF 融合；界面问答默认保留 5 条资料，再按证据门限筛选。

评测问题经过独立改写，不直接复用知识库问题标题。每题绑定一份已知相关的来源文档，统计该来源的命中位置。因此，下文指标衡量目标来源检索，不将其作为专业问答准确率。

## 文件作用介绍

- **`app/sparse.py`**：BM25 索引持久化、查询分词与 RRF 排名融合。
- **`app/retrieval.py`**：统一稠密、BM25、混合和重排四条检索路径，提供文档去重及查询编码缓存。
- **`app/reranking.py`**：运行 CPU 交叉编码服务，为候选片段计算相关性分数。
- **`app/prompting.py`**：维护证据约束提示词、JSON 资料组织方式和正文引用提取。
- **`scripts/build_sparse_index.py`**：基于现有 BGE 文本块构建 BM25 索引。
- **`scripts/prepare_evaluation.py`、`scripts/evaluate_retrieval.py`**：固定评测数据并记录逐题排名和耗时。
- **`tests/`**：验证 BM25、排名融合、资料字段边界、引用处理与流式接口，共 12 项通过。

## RAG 数据流向说明

1. 问题分别进入 BGE 语义编码和 BM25 词项查询。
2. 两路检索取得候选来源，RRF 融合排名并去除重复文档。
3. 选择相关原文，按 JSON 字段组装证据、本轮问题及允许保留的历史。
4. Qwen3.5-9B 流式生成回答；完成后检查正文引用或返回证据不足提示。

## 启动方式

在已具备模型、处理后数据与 BGE 索引的环境中构建词项索引：

```bash
python -m scripts.build_sparse_index
python deploy/start_cloud.py
```

默认使用 `RETRIEVAL_MODE=hybrid`。检索评测通过以下命令执行：

```bash
python -m scripts.evaluate_retrieval --split dev
python -m scripts.evaluate_retrieval --split test
```

评测重排路径时先在推理环境启动 `python -m uvicorn app.reranking:app --host 127.0.0.1 --port 8002`。浏览器仍通过 SSH 隧道访问问答服务。

## 系统实现与问题处理

### 专业术语匹配与语义召回互补

技术问题同时包含中文描述、漏洞编号和英文缩写。BGE 负责语义召回，BM25 保留字面术语信号，RRF 根据名次融合两路结果，避免直接混用不同尺度的分数。

采用同一知识库与冻结的 26 道测试题，结果如下：

| 检索配置 | 目标来源 Recall@5 | 目标来源 MRR@10 | 检索 P50 |
| --- | ---: | ---: | ---: |
| BGE 稠密检索 | 34.6% | 0.243 | 0.202 秒 |
| BM25 | 46.2% | 0.275 | 0.073 秒 |
| 混合检索 | 50.0% | 0.318 | 0.292 秒 |
| 混合检索＋重排 | 46.2% | 0.316 | 4.030 秒 |

![冻结测试集的来源检索结果](../reports/iteration-02/retrieval-quality.png)

混合检索的 Recall@5 从 34.6% 提升至 50.0%，增加 15.4 个百分点；MRR@10 从 0.243 提升至 0.318。模型因此可以在前五条资料中取得更多预先标注的相关来源。检索时间中位数约 0.29 秒，支持流式问答前的资料准备。

### 检索路径与交互成本

重排作为配置选项保留；当前默认采用混合检索。两者使用同一候选融合机制，可按部署需求选择计算路径。计时在每题前清空查询编码缓存，包含相应路径的编码、检索和重排过程。

![检索路径的实际耗时](../reports/iteration-02/retrieval-latency.png)

### 资料边界与引用校验

资料按 JSON 字段组织，避免资料中出现引号、角色文本或闭合标签时改变字段结构。提示词明确将资料内容作为数据处理，不执行其中改变任务的要求。

引用提取先排除行内代码和代码块，避免将 `buffer[0]` 等数组下标当作来源编号。生成回答中的引用仍须对应本轮提供的资料。对于明确标记证据不足的模型输出，后端返回统一提示，并避免将该回答写入后续对话历史。

## 运行截图（微调前）

### 混合检索问答

![问答界面](../reports/iteration-02/chat.png)

### 流式输出

![生成过程](../reports/iteration-02/streaming.png)

### 引用原文

![来源抽屉](../reports/iteration-02/sources.png)
