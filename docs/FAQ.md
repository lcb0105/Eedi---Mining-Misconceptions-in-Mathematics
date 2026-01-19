# 常见问题解答 (FAQ)

## 🤔 通用问题

### Q1: 这个项目是做什么的？

**A**: 这是一个Kaggle竞赛项目，目标是通过机器学习识别学生在数学问题中的误解概念。给定一道数学题、正确答案和学生的错误答案，模型需要从2500+个误解概念中找出最可能的25个。

### Q2: 我需要什么硬件才能运行这个项目？

**A**: 
- **仅推理**: 2×GPU (16GB+ VRAM)，推荐A100
- **训练**: 3×GPU (24GB+ VRAM)，推荐A100 40GB
- **预算有限**: 可以在Kaggle免费GPU上运行推理部分

### Q3: 训练需要多长时间？

**A**: 
- 完整训练 (30 epochs): ~7.5小时 (3×A100 40GB)
- 单个epoch: ~15分钟
- 推理 (test set): ~10分钟 (包含向量检索+LLM重排序)

### Q4: 可以在CPU上运行吗？

**A**: 理论上可以，但非常慢，不推荐。向量检索部分可以用CPU，但LLM推理需要GPU。

## 📊 数据相关

### Q5: 训练数据从哪里来？

**A**: 
1. 主要数据: Kaggle竞赛提供的train.csv (~4000样本)
2. Extra数据: 使用GPT-4o从图像生成的额外数据 (~1500样本)

### Q6: 为什么要用GPT-4o生成额外数据？

**A**: 
- 原始训练数据较少 (~4000样本)
- GPT-4o可以从数学问题图像中提取高质量的结构化数据
- 增加数据多样性，提升模型泛化能力
- 实验表明：加入Extra数据后MAP@25提升~0.02

### Q7: 困难负样本是什么？如何挖掘？

**A**: 困难负样本是指与正样本相似但实际上是错误的样本。挖掘方法：
1. 使用基础模型检索Top-100候选
2. 排除正确答案后，剩余的作为困难负样本
3. 在训练时随机采样7个困难负样本

### Q8: 为什么要做5折交叉验证？

**A**: 
- 充分利用有限的训练数据
- 获得更可靠的性能评估
- 可以训练5个模型进行集成

## 🎯 模型相关

### Q9: 为什么选择Qwen2.5模型？

**A**: 
- **性能优秀**: Qwen2.5在多个NLP任务上表现出色
- **支持中文**: 数据中可能包含中文数学术语
- **商业友好**: Apache 2.0许可证
- **社区活跃**: 有丰富的资源和示例

### Q10: LoRA是什么？为什么使用LoRA？

**A**: LoRA (Low-Rank Adaptation)是一种参数高效的微调方法：
- **节省显存**: 只训练少量参数（<1%）
- **训练快速**: 比全量微调快2-3倍
- **效果好**: 在很多任务上接近全量微调效果
- **易于部署**: adapter文件很小（~200MB vs 28GB）

### Q11: 向量检索 vs LLM生成，哪个更好？

**A**: 各有优劣：

| 方法 | 优点 | 缺点 | MAP@25 |
|------|------|------|--------|
| 向量检索 | 速度快、可扩展 | 语义理解有限 | ~0.47 |
| LLM生成 | 理解深入、灵活 | 慢、成本高 | ~0.48 |
| 混合方法 | 结合两者优点 | 复杂度高 | **~0.49** |

推荐使用混合方法。

### Q12: 为什么要做多阶段推理？

**A**: 
1. **向量检索**: 快速缩小候选范围（2500→100）
2. **LLM重排序**: 精细排序Top候选（准确但慢）
3. **LLM生成**: 生成概念描述（灵活但不稳定）
4. **二次检索**: 基于描述重新检索（结合前面优点）

这种pipeline在速度和精度间取得平衡。

## 🔧 训练相关

### Q13: batch size设置多大合适？

**A**: 取决于GPU显存：
- 24GB GPU: batch_size=4
- 40GB GPU: batch_size=8
- 80GB GPU: batch_size=16

同时要考虑有效batch size = batch_size × num_gpus × gradient_accumulation_steps

### Q14: 学习率应该设置多少？

**A**: 推荐设置：
- Base model: 1e-4
- LoRA layers: 5e-4
- Warmup: 3-10% of total steps

可以根据loss曲线调整。

### Q15: 训练loss不下降怎么办？

**A**: 检查以下几点：
1. 学习率是否过大或过小
2. 数据是否正确加载（打印几个样本检查）
3. 负样本质量（是否太简单或太难）
4. 梯度是否正常（不要出现NaN）
5. 是否需要更长的warmup

### Q16: 如何判断模型是否过拟合？

**A**: 
- 训练loss持续下降，验证loss不再下降或上升
- 在训练集上MAP@25很高，验证集很低
- 解决方法：
  - 增加训练数据
  - 增加Dropout
  - 减少训练轮数
  - 使用更强的正则化

### Q17: DeepSpeed ZeRO Stage选哪个？

**A**: 
- **Stage 1**: 优化器状态分片，节省显存最少
- **Stage 2**: 优化器+梯度分片，**推荐用于多GPU训练**
- **Stage 3**: 优化器+梯度+参数分片，节省最多但通信开销大

对于3×40GB GPU，推荐使用Stage 2。

## 🚀 推理相关

### Q18: 推理太慢怎么优化？

**A**: 
1. **使用量化**: AWQ/GPTQ (4-bit)
2. **使用vLLM**: 比HF快2-5倍
3. **增加batch size**: 充分利用GPU
4. **Tensor Parallel**: 多GPU并行
5. **减小max_length**: 根据实际需要设置

### Q19: vLLM和HuggingFace推理有什么区别？

**A**: 

| 特性 | HuggingFace | vLLM |
|------|-------------|------|
| 速度 | 基准 | 2-5× faster |
| 显存 | 基准 | 更高效 |
| 灵活性 | 高 | 中等 |
| 易用性 | 简单 | 需要配置 |

推荐用vLLM进行批量推理。

### Q20: 如何选择合适的temperature？

**A**: 
- **temperature=0**: 确定性输出，用于需要一致性的场景（推荐）
- **temperature=0.1-0.5**: 轻微随机性
- **temperature=0.8-1.0**: 较大随机性，用于生成多样化输出

对于这个任务，推荐temperature=0。

## 📈 性能提升

### Q21: 如何提升MAP@25分数？

**A**: 尝试以下方法：
1. **数据增强**: 增加训练数据，改进困难负样本
2. **模型融合**: 训练多个模型投票
3. **Prompt优化**: 改进prompt模板
4. **后处理**: 添加规则过滤
5. **更大模型**: 使用Qwen2.5-32B/72B
6. **更多训练**: 增加训练轮数

### Q22: 模型融合怎么做？

**A**: 
```python
# 简单投票
from collections import Counter

def ensemble_predictions(pred_lists):
    results = []
    for preds in zip(*pred_lists):
        # 按出现顺序和频率排序
        counter = Counter()
        order = []
        for p in preds:
            if p not in order:
                order.append(p)
            counter[p] += 1
        
        # 先按频率，再按首次出现位置
        final = sorted(order, key=lambda x: (-counter[x], order.index(x)))
        results.append(final[:25])
    return results
```

### Q23: Prompt工程有什么技巧？

**A**: 
1. **清晰的任务描述**: "Given a math question and incorrect answer, identify the misconception"
2. **结构化输入**: 使用###分隔不同部分
3. **Few-shot examples**: 提供1-3个示例（可选）
4. **输出约束**: "Pick from the below misconceptions" 引导模型选择
5. **角色设定**: "You are a Math teacher" 增强专业性

### Q24: 什么时候应该停止训练？

**A**: 
- 验证loss不再下降（连续5个epoch）
- MAP@25不再提升
- 出现明显过拟合
- 达到预设的最大epoch数

本项目训练30 epochs通常是安全的。

## 🐛 错误排查

### Q25: RuntimeError: CUDA out of memory

**A**: 
```bash
# 1. 清空缓存
python -c "import torch; torch.cuda.empty_cache()"

# 2. 减小batch size
--per_device_train_batch_size 4

# 3. 启用gradient checkpointing
--gradient_checkpointing

# 4. 使用ZeRO-3
--zero_stage 3
```

### Q26: ImportError: No module named 'deepspeed'

**A**: 
```bash
# 重新安装
pip uninstall deepspeed -y
pip install deepspeed

# 如果失败，从源码安装
git clone https://github.com/microsoft/DeepSpeed.git
cd DeepSpeed
pip install -e .
```

### Q27: Model loading error

**A**: 
1. 检查模型路径是否正确
2. 检查网络连接（如果从HF下载）
3. 清空缓存重新下载
4. 检查磁盘空间

### Q28: Tokenizer error

**A**: 
```python
# 显式指定trust_remote_code
tokenizer = AutoTokenizer.from_pretrained(
    model_path,
    trust_remote_code=True
)
```

## 💡 其他问题

### Q29: 可以用其他模型吗？

**A**: 可以！理论上任何encoder模型都可以用于向量检索：
- BGE系列
- E5系列
- Sentence-BERT
- Llama系列

需要相应修改代码。

### Q30: 如何在Kaggle上运行？

**A**: 
1. 创建Kaggle Notebook
2. 添加数据集和模型作为Input
3. 开启GPU加速
4. 运行推理notebook (infer.ipynb)
5. 提交结果

注意Kaggle的GPU时限和网络限制。

### Q31: 项目可以商用吗？

**A**: 
- 代码: MIT许可证，可以商用
- Qwen模型: Apache 2.0许可证，可以商用
- 数据: 需要检查Kaggle竞赛的使用条款

### Q32: 如何贡献代码？

**A**: 
1. Fork项目
2. 创建feature分支
3. 提交改动
4. 创建Pull Request
5. 等待review

详见 [CONTRIBUTING.md](../CONTRIBUTING.md)

---

## 🔗 更多资源

- [项目文档](../README.md)
- [环境配置](SETUP.md)
- [模型详情](MODEL_DETAILS.md)
- [数据格式](DATA_FORMAT.md)

---

**还有其他问题？** 在 [GitHub Issues](../../issues) 中提问！

