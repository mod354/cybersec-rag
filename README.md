# 知安 · 网络安全 RAG 问答系统

中文网络安全问答 Demo，支持流式回答、停止生成、多轮对话、检索原文引用、证据不足拒答和对话历史预算控制。**模型、知识库、检索与问答后端均部署在 AutoDL，本地通过浏览器和 SSH 隧道访问。** 本地项目保留开发和复现副本。

## 当前已运行

| 组件 | 当前配置 |
| --- | --- |
| 生成模型 | 官方 Qwen3.5-9B 原始 BF16，未量化 |
| 推理加速 | 单序列 CUDA Graph 解码，启动时真实生成预热 |
| GPU | RTX 4090 24GB，8k 总上下文，并发 1 |
| 语义检索 | BAAI/bge-small-zh-v1.5，512 维，CPU 查询编码 |
| 知识库 | 17,405 条 QA，51,870 个 token 分块，持久化稠密向量索引 |
| 服务 | 云端模型 8000、编码器 8001、问答 API 与界面 8080，均绑定回环地址 |

完成部署并建立 SSH 隧道后，在浏览器访问 [http://127.0.0.1:8080](http://127.0.0.1:8080)。

```mermaid
flowchart LR
  Browser[本地浏览器] --> Tunnel[SSH 隧道]
  Tunnel --> API[AutoDL FastAPI]
  API --> Encoder[BGE CPU 编码]
  Encoder --> Index[服务器向量索引]
  Index --> API
  API --> LLM[Qwen3.5-9B BF16 / 4090]
  LLM --> API
```

## 项目结构

```text
cybersec-rag/
├── app/                    # 问答 API、检索与查询编码服务
├── web/                    # 对话页面、样式与流式交互
├── scripts/                # 数据处理、索引构建与实验验证
├── deploy/                 # 环境安装、模型启动与预热脚本
├── docs/                   # 项目周报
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

- 原始资料 `data/raw`，清洗划分 `data/processed`，正式索引 `data/index-bge`。
- `scripts/prepare_data.py` 清洗去重和分组划分；`scripts/build_dense_index.py` 构建 BGE 索引。
- 生成模型下载脚本 `scripts/download_generation_model.py` 使用独立下载环境的 ModelScope。
- `deploy/install_inference.sh` 和 `deploy/install_backend.sh` 记录已采用的云端安装方式。
- 模型配置和 BGE revision/hash 在 `model-stack.json`；数据 SHA256 在数据审计中。
- 界面验证开发依赖见 `requirements-dev.txt`；`scripts/smoke_browser.py` 执行真实浏览器问答测试。
- 数据、模型缓存和 `.env` 不纳入 Git。不要提交 SSH 私钥。

[项目周报与运行说明](docs/weekly-report.md)

基础联调已通过，完整质量基准尚未完成。当前相似度阈值为初始值 0.60，尚未完成开发集标定。引用编号校验不等同于逐句事实核验；公开 QA 资料可能存在概念错误。
