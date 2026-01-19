# 更新日志

本文档记录了项目的所有重要更改。

格式基于 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.0.0/)，
版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

## [Unreleased]

### 计划添加
- [ ] 支持更多基础模型（Llama, Mistral等）
- [ ] 添加自动化测试
- [ ] Web演示界面
- [ ] 模型压缩和加速
- [ ] 多语言支持

## [1.0.0] - 2024-01-19

### 首次发布

这是项目的首个正式版本，包含完整的训练和推理pipeline。

### 新增功能

#### 数据处理
- ✅ GPT-4o图像数据提取 (`gpt_data.ipynb`)
- ✅ 困难负样本挖掘 (`new_mining.py`)
- ✅ 5折交叉验证数据划分
- ✅ Extra数据生成和整合

#### 模型训练
- ✅ Qwen2.5-14B向量模型训练 (`LLM_vector_train.py`)
- ✅ LoRA微调支持
- ✅ DeepSpeed ZeRO-2优化
- ✅ 混合精度训练 (FP16)
- ✅ Gradient checkpointing
- ✅ InfoNCE损失函数
- ✅ 批内负样本对比学习

#### 模型推理
- ✅ 向量检索推理 (`infer.ipynb`)
- ✅ LLM重排序 (Qwen2.5-72B)
- ✅ LLM生成式推理 (Qwen2.5-32B)
- ✅ 多模型融合
- ✅ vLLM加速支持
- ✅ AWQ量化推理

#### 文档
- ✅ 详细的README文档
- ✅ 环境配置指南 (SETUP.md)
- ✅ 模型详细说明 (MODEL_DETAILS.md)
- ✅ 数据格式说明 (DATA_FORMAT.md)
- ✅ FAQ常见问题 (FAQ.md)
- ✅ 贡献指南 (CONTRIBUTING.md)

#### 配置文件
- ✅ requirements.txt依赖列表
- ✅ .gitignore配置
- ✅ MIT许可证
- ✅ 训练脚本 (LLM_vector_train.sh)

### 性能指标

- **向量检索 Recall@100**: ~0.85
- **最终 MAP@25**: ~0.49
- **训练时间**: ~7.5小时 (30 epochs, 3×A100 40GB)
- **推理速度**: ~10s per query (包含向量检索+LLM重排序)

### 技术栈

- PyTorch 2.0+
- Transformers 4.44+
- DeepSpeed
- vLLM
- PEFT (LoRA)
- Sentence-Transformers

### 已知问题

- [ ] LLM生成阶段可能出现格式不一致
- [ ] 大模型推理需要高显存GPU (2×80GB)
- [ ] 部分数据清洗规则可能过于严格

### 实验结果

| 配置 | MAP@25 | 备注 |
|------|--------|------|
| Baseline (Qwen2.5-14B) | 0.45 | 仅向量检索 |
| + LoRA Fine-tuning | 0.47 | 使用困难负样本 |
| + Extra Data | 0.48 | GPT-4o生成数据 |
| + LLM Rerank (72B) | 0.49 | 3轮选择 |
| + LLM Generate (32B) | 0.48 | 生成+BGE检索 |
| Ensemble (3 models) | **0.49+** | 投票融合 |

---

## 版本说明

### 主版本号 (Major)
不兼容的API修改时递增

### 次版本号 (Minor)
向下兼容的功能性新增时递增

### 修订号 (Patch)
向下兼容的问题修正时递增

---

## 致谢

感谢以下贡献者和项目：

- Kaggle Eedi竞赛团队
- Qwen团队和阿里云
- HuggingFace社区
- DeepSpeed团队
- vLLM团队
- 所有开源贡献者

---

查看完整的提交历史: [GitHub Commits](../../commits/main)

