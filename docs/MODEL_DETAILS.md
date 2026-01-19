# 模型详细说明

## 📦 模型架构

### 1. 向量检索模型

**基础模型**: Qwen2.5-14B-Instruct

**微调方法**: LoRA (Low-Rank Adaptation)
- Rank (r): 64
- Alpha: 128
- Target Modules: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
- Dropout: 0.05

**架构设计**:
```
BiEncoderModel
├── Query Encoder (Qwen2.5-14B + LoRA)
│   └── Last Token Pooling
│   └── L2 Normalization
└── Document Encoder (Qwen2.5-14B + LoRA, 参数共享)
    └── Last Token Pooling
    └── L2 Normalization
```

**训练目标**:
- InfoNCE Loss with in-batch negatives
- Temperature: 0.02
- Cosine Similarity

### 2. 重排序模型

**模型**: Qwen2.5-72B-Instruct-AWQ
- 量化方式: AWQ (4-bit)
- 推理框架: vLLM
- Tensor Parallel: 2 GPUs

**推理配置**:
```python
vllm.SamplingParams(
    n=1,
    top_k=1,
    temperature=0,
    seed=777,
    max_tokens=1,
    logits_processors=[MultipleChoiceLogitsProcessor]
)
```

### 3. 生成模型

**模型**: Qwen2.5-32B-Instruct-AWQ
- 量化方式: AWQ (4-bit)
- 推理框架: vLLM
- Tensor Parallel: 2 GPUs

**生成配置**:
```python
vllm.SamplingParams(
    n=1,
    top_p=0.8,
    temperature=0,
    seed=777,
    max_tokens=1024
)
```

## 🎯 训练细节

### 数据准备

1. **正样本**: 正确的误解概念ID
2. **负样本策略**:
   - 7个困难负样本（通过初始检索得到）
   - 批内其他样本作为负样本

3. **数据增强**:
   - Random token masking (10%概率，10%token)
   - 5折交叉验证

### 训练超参数

```bash
# 模型配置
model: Qwen2.5-14B-Instruct
quantization: 4-bit NF4
lora_rank: 64
lora_alpha: 128

# 训练配置
batch_size: 8 per GPU
num_gpus: 3
gradient_accumulation: 1
effective_batch_size: 24

# 优化器
optimizer: AdamW
learning_rate: 1e-4
lora_learning_rate: 5e-4
weight_decay: 0.01
warmup_steps: 100
scheduler: cosine

# 序列长度
query_max_len: 256
passage_max_len: 128

# 训练策略
num_epochs: 30
zero_stage: 2 (DeepSpeed)
fp16: True
gradient_clipping: 1.0
```

### 训练时间

- 单个epoch: ~15分钟 (3×A100 40GB)
- 总训练时间: ~7.5小时 (30 epochs)

## 🔍 推理流程

### Stage 1: 向量检索

```python
# 1. 编码查询
query_embedding = model.encode(query)

# 2. 相似度计算
scores = cosine_similarity(query_embedding, doc_embeddings)

# 3. 检索Top-100
top_100_candidates = argsort(scores)[:100]
```

**性能**: 
- Recall@100: ~85%
- 延迟: ~50ms per query (batch=32)

### Stage 2: LLM重排序（多轮选择）

```python
# 第一轮：从25个候选中选择最佳
best_1 = llm_select(query, candidates[:25])

# 第二轮：从剩余24个中选择
best_2 = llm_select(query, candidates_without(best_1))

# 第三轮：从剩余23个中选择
best_3 = llm_select(query, candidates_without(best_1, best_2))

# 组合结果
final_ranking = [best_1, best_2, best_3] + remaining
```

**性能**:
- MAP@25提升: +0.02~0.03
- 延迟: ~5s per query (Qwen2.5-72B)

### Stage 3: LLM生成

```python
# 基于Top-100候选生成误解概念描述
description = llm_generate(
    query=query,
    candidates=top_100_candidates,
    temperature=0
)
```

**生成Prompt**:
```
Here is a question about {ConstructName}({SubjectName}).
Question: {Question}
Correct Answer: {CorrectAnswer}
Incorrect Answer: {IncorrectAnswer}

You are a Mathematics teacher. Your task is to reason and 
identify the misconception behind the Incorrect Answer.
Answer concisely what misconception it is.

There are some relative and possible misconceptions below:
{Top100Candidates}
```

### Stage 4: 二次检索

```python
# 使用生成的描述进行二次检索
final_ranking = bge_model.retrieve(
    query=generated_description,
    corpus=misconception_mapping,
    top_k=25
)
```

**性能**:
- MAP@25: ~0.48
- 端到端延迟: ~10s per query

## 📊 模型评估

### 验证集性能

| 模型 | Recall@100 | MAP@25 |
|------|-----------|--------|
| Qwen2.5-14B (base) | 0.82 | 0.45 |
| Qwen2.5-14B + LoRA | 0.85 | 0.47 |
| + LLM Rerank (72B) | - | 0.49 |
| + LLM Generate + BGE | - | 0.48 |
| Ensemble (3 models) | - | **0.49+** |

### 不同数据量的影响

| 训练数据量 | Recall@100 | MAP@25 |
|-----------|-----------|--------|
| 1000样本 | 0.75 | 0.40 |
| 3000样本 | 0.82 | 0.45 |
| 5000样本 | 0.85 | 0.47 |
| 5000 + Extra | 0.87 | 0.49 |

## 💡 优化建议

### 训练优化

1. **数据质量**
   - 清洗重复样本
   - 平衡不同科目分布
   - 增加Extra数据（GPT-4o生成）

2. **困难负样本**
   - 提高困难负样本比例
   - 动态更新困难负样本

3. **训练策略**
   - 增加训练轮数（30→50）
   - 调整温度参数（0.02→0.01）
   - 使用更大的batch size

### 推理优化

1. **速度优化**
   - 使用FP16推理
   - 批量处理
   - 模型蒸馏

2. **效果优化**
   - 多模型集成
   - 后处理规则
   - Prompt工程

## 🔧 故障排查

### 常见问题

**Q1: OOM (Out of Memory)**
```bash
# 解决方案：
# 1. 减小batch size
per_device_train_batch_size=4

# 2. 启用gradient checkpointing
--gradient_checkpointing

# 3. 使用ZeRO-3
--zero_stage 3
```

**Q2: 训练loss不下降**
```bash
# 检查：
# 1. 学习率是否过大或过小
# 2. 数据是否正确加载
# 3. 负样本质量
```

**Q3: 推理速度慢**
```bash
# 优化方案：
# 1. 使用AWQ/GPTQ量化
# 2. 增加tensor parallel
# 3. 减小max_length
```

## 📚 参考资料

- [Qwen2.5技术报告](https://qwenlm.github.io/blog/qwen2.5/)
- [LoRA论文](https://arxiv.org/abs/2106.09685)
- [InfoNCE Loss](https://arxiv.org/abs/1807.03748)
- [vLLM文档](https://docs.vllm.ai/)

