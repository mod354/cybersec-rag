# 评测记录来源

问题、参考答案与检索原文来自 uninhibited-scholar 发布的 [cybersec-qa-dataset-zh](https://huggingface.co/datasets/uninhibited-scholar/cybersec-qa-dataset-zh)，原项目标注 CC-BY-4.0。数据处理包括字符规范化、问题去重、按问题哈希划分以及训练资料分块。

`inputs-dense.jsonl.gz` 保存本次 BGE 检索后冻结的模型输入；`references.jsonl.gz` 保存对应的原始测试问题和参考答案；`answers.jsonl.gz` 保存 Qwen3.5-9B 的逐题生成结果及计分。三者覆盖全部 2,218 道测试题。原始字节的 SHA256 记录在 `manifest.json`。

`protocol.json.gz` 是生成时的原始冻结协议，保留其原始字节及指纹。其中 `modes` 字段记录了冻结程序当时支持的检索路线；本发布包提供 `dense` 路线的输入与结果。

迭代2追加混合检索、BM25重排的冻结输入与原始回答，以及模型辅助构建的来源明确检索题、口语改写、复核和排名记录。三组QA各覆盖2,218题；检索主对照包含482个来源、964条查询。
