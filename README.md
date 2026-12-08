# 基于 Qwen3.5 的中文网络安全 RAG 问答系统

本项目将中文网络安全知识检索、Qwen3.5-9B 回答生成与引用原文整合为网页问答服务。当前发布版本为迭代2：在同一知识库和生成模型上比较五种检索方案，使用 BM25 召回＋BGE 重排，支持多轮追问、流式输出、停止生成和来源抽屉。

![问答界面](docs/images/ui/chat.png)

## 实验结果

知识库覆盖全部 17,405 条训练 QA，共 51,870 个分块。独立测试集保留全部 2,218 道原始问题与参考答案，生成前冻结问题、检索证据和提示词。

### 回答质量

| 方案 | 测试题数 | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 |
| --- | ---: | ---: | ---: | ---: |
| 纯BGE | 2,218 | 41.17 | 10.19 | 16.54 |
| BGE＋BM25＋RRF | 2,218 | 41.95 | 10.53 | 16.79 |
| BM25＋BGE重排 | 2,218 | 42.45 | 10.78 | 16.98 |

ROUGE 采用 Jieba 分词与 ROUGE-Chinese，逐题计算后取宏平均，按 0–100 展示，衡量生成文本与参考答案的一致性。BM25重排的引用编号检查通过数为2,016题，比纯BGE增加109题；ROUGE-L F1提高0.44个百分点。编号检查验证引用存在且编号有效。各条件均按完整2,218题汇总。

![回答质量对照](docs/images/results/answer-quality.png)

### 检索表现

检索主对照由模型辅助构建：从500个来源出发，482组专业／口语问题通过语义复核，形成964条查询。按两类问法50/50等权汇总：

| 方案 | Recall@5 | MRR@10 |
| --- | ---: | ---: |
| 纯BGE | 40.25% | 0.3057 |
| 纯BM25 | 75.52% | 0.6745 |
| 混合检索 | 67.32% | 0.4856 |
| 混合检索＋重排 | 78.73% | 0.6973 |
| BM25＋重排 | 79.67% | 0.7018 |

相对纯BGE，BM25重排的等权Recall@5由40.25%提高到79.67%（增加39.42个百分点），MRR@10由0.3057提高到0.7018（增加0.3961）。专业问法Recall@5由54.77%提高到92.12%，口语问法由25.73%提高到67.22%。

纯BM25在专业问法组的Recall@5最高；BM25重排在口语组和等权组最高。本阶段依据等权结果与独立QA对照选定默认方案。原始500题、改写疑难记录和语义复核记录共同保留。

![检索方案比较](docs/images/results/retrieval-comparison.png)

## 环境与配置

模型服务在 AutoDL 单张 RTX 4090 24GB 上运行，使用 vLLM 0.17.1、PyTorch 2.10.0；BGE 在 CPU 上处理查询。FastAPI 提供网页及流式问答接口，本地通过 SSH 隧道访问。

| 配置 | 取值 |
| --- | --- |
| 生成模型 | Qwen/Qwen3.5-9B |
| 编码模型 | BAAI/bge-small-zh-v1.5，512 维 |
| 默认检索 | BM25前24篇候选＋BGE重排，按来源去重，Top-5，分数门限0 |
| 分块 | 答案 384 tokens，重叠 64 tokens，标题最多 96 tokens |
| 模型上下文容量 | 34,816 tokens |
| QA 评测输入／输出预算 | 4,096／4,096 tokens |
| QA 评测生成 | temperature=0，seed=42，关闭思考，四路并发 |

模型服务的上下文容量与本次普通 QA 评测的输入预算分别配置。依赖与运行条件记录在 `model-stack.json`；原模型权重指纹保存在 `reports/evaluation/model-provenance.json`。

## 安装与数据准备

以下命令在 Linux GPU 环境的仓库根目录执行。安装脚本以 Python 3.12 创建独立推理和后端环境；两类依赖分别管理。本地开发也可使用 `conda env create -f environment.yml`。

```bash
bash deploy/install_inference.sh
bash deploy/install_backend.sh
API_PY="$(dirname "$PWD")/envs/cybersec-api/bin/python"
INFER_PY="$(dirname "$PWD")/envs/cybersec-infer/bin/python"

"$API_PY" -m scripts.download_assets
"$API_PY" -m scripts.prepare_data --source data/raw/train.jsonl
"$INFER_PY" -m scripts.build_dense_index
"$API_PY" -m scripts.build_sparse_index
```

数据来自 [cybersec-qa-dataset-zh](https://huggingface.co/datasets/uninhibited-scholar/cybersec-qa-dataset-zh)。原始 21,799 条记录经规范化问题去重保留 21,794 条，按问题哈希划分为训练 17,405、验证 2,171、测试 2,218 条。下载脚本核对原始文件 SHA256；知识库使用训练部分，验证与测试答案不进入索引。

下载 Qwen3.5-9B 需要单独的下载环境。既有下载脚本通过 ModelScope 获取官方模型；下载后可核对四个权重分片的指纹。

```bash
python3 -m venv ../envs/cybersec-download
../envs/cybersec-download/bin/python -m pip install modelscope
../envs/cybersec-download/bin/python -m scripts.download_generation_model
"$API_PY" -m scripts.model_identity
```

## 启动演示

```bash
cp .env.example .env
"$API_PY" -m deploy.start_cloud
```

启动器按模式在回环地址启动模型（8000）、BGE 编码器（8001）、BGE 重排器（8002）和网页后端（8080）。默认BM25重排模式运行模型、重排器与后端；语义召回模式另启编码器。模型完成预热、编码器和知识库就绪后，网页显示“可以提问”。已有端口监听不会被启动器覆盖；启动日志保存在 `reports/deployment/`。

在本地终端建立隧道，将端口、用户和地址替换为自己的 SSH 连接信息：

```bash
ssh -p <SSH端口> -L 8080:127.0.0.1:8080 <用户>@<服务器地址>
```

浏览器打开 `http://127.0.0.1:8080`。界面支持 Markdown 和代码，点击引用编号可打开来源原文。回答完成后检查引用编号；资料不足时显示补充信息提示。

![来源抽屉](docs/images/ui/sources.png)

## 评测与复核

仓库保存了本次 2,218 题的压缩评测输入、参考答案和原始输出，以及各文件的 SHA256。恢复和复核可离线进行，不调用模型：

```bash
"$API_PY" -m scripts.verify_iteration
```

离线复核覆盖三组共6,654条回答的输入指纹、逐题提示词和计分汇总，并从原始排名重新计算五种方法的Recall@5及MRR@10。

重新生成回答时，先启动模型和所需编码器／重排器。保留现有输出后，在一份新的运行目录中执行数据准备、索引构建与以下命令；四路并发由评测器控制。

```bash
"$API_PY" -m scripts.prepare_evaluation --mode bm25_rerank
"$API_PY" -m scripts.model_identity
"$API_PY" -m scripts.evaluate_answers --group 02-bm25-rerank-base --mode bm25-rerank --identity <上一步输出的identity>
```

评测器按题追加并保存进度，只允许在相同协议下断点续跑。网页的交互式采样参数与评测中的确定性参数分别设置，参考答案独立用于计分。

QA评测提供三组：`01-dense-base/dense`、`02-hybrid-base/hybrid`、`02-bm25-rerank-base/bm25-rerank`。冻结程序的对应模式为 `dense`、`hybrid`、`bm25_rerank`；生成评测使用同一模型权重指纹。

按固定检索题复测五种方法，可在服务就绪后执行：

```bash
"$API_PY" -m scripts.benchmark_retrieval
```

检索留存实验采用独立GPU重排服务（float32），网页重排默认使用CPU。重现该设备条件时，在GPU空闲、未运行生成模型的环境中启动：

```bash
"$INFER_PY" -m uvicorn app.embedding:app --host 127.0.0.1 --port 8001
# 在另一个终端运行GPU重排服务
"$INFER_PY" -m uvicorn deploy.serve_comparison_reranker:app --host 127.0.0.1 --port 8003
# 编码器和重排器启动后执行检索评测，不生成回答
RERANK_BASE_URL=http://127.0.0.1:8003 "$API_PY" -m scripts.benchmark_retrieval
```

评测题、参数及目标来源均固定；计时记录清空查询向量缓存，以训练题预热后逐条测量，结果保存在单独的新文件中。

## 目录与实现

| 目录 | 内容 |
| --- | --- |
| `app/` | BGE 检索、证据提示词、引用检查及 SSE 问答接口 |
| `web/` | 居中对话、左右角色布局、停止生成和来源抽屉 |
| `scripts/` | 数据准备、索引构建、评测与结果复核 |
| `deploy/` | 独立环境安装、模型预热与服务启动 |
| `evaluation/` | ROUGE 计分及本阶段压缩评测记录 |
| `reports/` | 数据审计、配置和基线结果 |
| `docs/` | 迭代报告、结果图和界面截图 |

本地模拟测试覆盖流式结束、异常中断、停止请求、证据不足和无效引用等路径：

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

数据处理和运行过程由脚本复现，数据文件、索引与模型权重按需下载或生成。完整的方法、问题处理与截图说明见[迭代2报告](docs/迭代2_[作业01-NLP]_SZ2616095_黄智文_网络安全RAG问答系统.md)。
