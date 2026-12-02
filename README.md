# 知安 · 网络安全 RAG 问答系统

中文网络安全问答 Demo，支持流式回答、停止生成、多轮对话、检索原文引用、证据不足拒答、长资料片段选择和对话历史预算控制。**模型、知识库、检索与问答后端均部署在 AutoDL，本地通过浏览器和 SSH 隧道访问。**

## 当前已运行

| 组件 | 当前配置 |
| --- | --- |
| 生成模型 | 官方 Qwen3.5-9B 原始 BF16，未量化 |
| 推理加速 | 单序列 CUDA Graph 解码，启动时真实生成预热 |
| GPU | RTX 4090 24GB，34,816 token 总上下文，并发 1 |
| 语义检索 | BGE 512 维语义向量＋BM25＋RRF，CPU 查询编码 |
| 领域适配 | ms-swift BF16 LoRA，768 条训练＋64 条验证，独立适配权重和合并导出 |
| 知识库 | 17,405 条 QA，51,870 个 token 分块，持久化稠密向量索引 |
| 服务 | 云端模型 8000、编码器 8001、问答 API 与界面 8080，均绑定回环地址 |

完成部署并建立 SSH 隧道后，在浏览器访问 [http://127.0.0.1:8080](http://127.0.0.1:8080)。

```mermaid
flowchart LR
  Browser[本地浏览器] --> Tunnel[SSH 隧道]
  Tunnel --> API[AutoDL FastAPI]
  API --> Dense[BGE 语义召回]
  API --> Sparse[BM25 词项召回]
  Dense --> Fusion[RRF 融合与来源去重]
  Sparse --> Fusion
  Fusion --> Focus[问题相关片段]
  Focus --> LLM[Qwen3.5-9B BF16]
  LLM --> API
  API --> Browser
```

## 项目结构

```text
cybersec-rag/
├── app/                    # 问答 API、检索与查询编码服务
├── web/                    # 对话页面、样式与流式交互
├── scripts/                # 数据处理、索引构建与实验验证
├── deploy/                 # 环境安装、模型启动与预热脚本
├── docs/                   # 迭代报告
├── reports/                # 运行截图、数据审计与实验记录
├── data/                   # 运行时数据与索引，不随仓库提交
├── environment.yml         # Anaconda 开发环境
├── requirements.txt        # 后端依赖
├── requirements-dev.txt    # 开发与验证依赖
├── model-stack.json        # 模型版本与推理配置
└── .env.example            # 服务连接与检索参数示例
```

模型权重和独立运行环境位于仓库外；生成的数据和索引保存在 `data/` 中。

## 服务重启

完成云端环境、模型与索引准备后，在仓库根目录执行：

```bash
python deploy/start_cloud.py
```

该脚本保留现有监听端口；初次启动后查看 `reports/deployment/*-launcher.log` 确认就绪。

本地建立 SSH 转发：

```bash
ssh -N -L 8080:127.0.0.1:8080 -p <实例端口> -i <本机私钥路径> root@<实例主机>
```

## 复现与记录

数据处理、索引构建和运行验证均有对应脚本，下面列出复现时需要使用的文件及其记录位置。

- 原始资料 `data/raw`，清洗划分 `data/processed`，正式索引 `data/index-bge`。
- `scripts/prepare_data.py` 清洗去重和分组划分；`scripts/build_dense_index.py` 构建 BGE 索引。
- 生成模型下载脚本 `scripts/download_generation_model.py` 使用独立下载环境的 ModelScope。
- `deploy/install_inference.sh` 和 `deploy/install_backend.sh` 记录已采用的云端安装方式。
- 模型配置和 BGE revision/hash 在 `model-stack.json`；数据 SHA256 在数据审计中。
- 界面验证开发依赖见 `requirements-dev.txt`；`scripts/smoke_browser.py` 执行真实浏览器问答测试。
- 数据、模型缓存和 `.env` 不纳入 Git。不要提交 SSH 私钥。

## 实测与验证

固定评测与实际运行记录覆盖检索、证据处理、领域训练和完整对话链路：

- 26 道冻结来源检索题：混合检索 Recall@5 为 50.0%，比稠密检索提高 15.4 个百分点。
- 长资料控制实验：平均输入从 18,090.7 降至 672.3 token，原模型在完整资料与相关片段下均完成 9/9 个代码与引用提取条件。
- RTX 4090 原始 BF16 LoRA：192 步，训练设备显存峰值 22,846 MiB，适配权重与微调前版本分别保存。
- 17 项自动化测试通过；真实浏览器完成流式回答、来源抽屉和拒答验证。

图表、任务定义、训练曲线与完整结果见下方报告。检索命中、控制任务的引用评分和真实问答样例分别记录。

## 迭代报告

[迭代4：评测、运行验证与交付整理](docs/iteration-report.md)

[最终报告：基于 Qwen3.5 与 BGE 的中文网络安全 RAG 问答系统](docs/final-report.md)

四个阶段分别保留在 `codex/iteration-01`、`codex/iteration-02`、`codex/iteration-03`、`codex/iteration-04` 分支。微调前另有 `codex/iteration-02-pre-lora` 快照。各阶段报告结合对应版本的代码与实测图表阅读。
