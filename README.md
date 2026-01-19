# Eedi - 数学误解概念挖掘

这是一个Kaggle竞赛项目，旨在通过机器学习方法识别学生在数学问题中的误解概念。

## 📋 项目简介

本项目通过大语言模型(LLM)和向量检索技术，分析学生的错误答案，自动识别背后的数学误解概念。主要采用了多阶段的检索-重排序-生成流程。

## 🏗️ 项目结构

```
Eedi/
├── gpt_data.ipynb              # GPT-4o数据处理：从图像提取数学问题
├── infer.ipynb                 # 推理流程：包含多模型集成推理
├── new_merge.ipynb             # 数据合并处理
├── new_mining.py               # 困难负样本挖掘
├── LLM_vector_train.py         # LLM向量模型训练主程序
├── LLM_vector_train.sh         # 训练启动脚本
├── requirements.txt            # Python依赖包
├── .gitignore                  # Git忽略文件
└── README.md                   # 项目说明文档
```

## 🚀 快速开始

### 环境要求

- Python 3.10+
- CUDA 11.8+ (用于GPU加速)
- 至少16GB GPU显存 (推理时)
- 至少32GB GPU显存 (训练时)

### 安装依赖

```bash
pip install -r requirements.txt
```

### 数据准备

1. 从Kaggle下载比赛数据：
   - [Eedi Mining Misconceptions in Mathematics](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics)

2. 将数据放置在 `data/` 目录下：
   ```
   data/
   ├── train.csv
   ├── test.csv
   └── misconception_mapping.csv
   ```

## 📊 方法流程

### 1. 数据处理 (`gpt_data.ipynb`)

使用GPT-4o从数学问题图像中提取：
- 问题文本
- 选项内容
- 科目和知识点
- 正确答案

### 2. 困难负样本挖掘 (`new_mining.py`)

- 使用预训练模型进行初始检索
- 挖掘困难负样本用于训练
- 生成5折交叉验证数据

### 3. 向量模型训练 (`LLM_vector_train.py`)

基于Qwen2.5-14B模型进行LoRA微调：
- 双编码器架构
- InfoNCE损失函数
- 批内负样本对比学习

启动训练：
```bash
bash LLM_vector_train.sh
```

### 4. 推理流程 (`infer.ipynb`)

多阶段推理pipeline：

1. **向量检索阶段**：使用微调的向量模型检索Top-100候选
2. **LLM重排序阶段**：使用Qwen2.5-72B进行多轮选择
3. **LLM生成阶段**：生成误解概念描述
4. **二次检索阶段**：基于生成的描述进行最终检索
5. **模型融合**：多个模型结果投票融合

## 🎯 核心技术

### 模型架构

- **向量检索模型**：Qwen2.5-14B + LoRA
- **重排序模型**：Qwen2.5-72B-Instruct-AWQ
- **推理加速**：vLLM + AWQ量化

### 提示词工程

```python
task_description = 'Given a math question and a misconcepte incorrect answer, please retrieve the most accurate reason for the misconception.'

prompt = f"""###question###: {question}
###Correct Answer###: {correct_answer}
###Misconcepte Incorrect answer###: {wrong_answer}"""
```

### 训练策略

- **学习率**：1e-4 (base) + 5e-4 (LoRA)
- **批次大小**：8 per GPU × 3 GPUs
- **训练轮数**：30 epochs
- **负样本数量**：7个困难负样本 + 批内负样本
- **最大序列长度**：Query 256, Passage 128

## 📈 性能指标

主要评估指标：**MAP@25** (Mean Average Precision at 25)

- 向量检索 Recall@100: ~0.85
- 最终MAP@25: ~0.49+

## 🔧 配置说明

### 训练配置 (`LLM_vector_train.sh`)

```bash
DATA_NAME="训练数据文件名"
MODEL_PATH="Qwen2.5-14B-Instruct"
ZERO_STAGE=2                    # DeepSpeed ZeRO优化级别
per_device_train_batch_size=8
gradient_accumulation_steps=1
learning_rate=1e-4
num_train_epochs=30
```

## 📝 注意事项

1. **API密钥**：如使用GPT-4o处理数据，需要在 `gpt_data.ipynb` 中设置OpenAI API密钥
2. **模型下载**：首次运行需要从HuggingFace下载模型，请确保网络连接
3. **显存要求**：
   - 推理（Qwen2.5-72B）：需要2×A100 (80GB)
   - 训练（Qwen2.5-14B）：需要3×GPU (24GB+)
4. **数据路径**：请根据实际情况修改代码中的路径配置

## 🤝 贡献

欢迎提交Issue和Pull Request！

## 📄 许可证

本项目采用MIT许可证 - 详见 [LICENSE](LICENSE) 文件

## 🙏 致谢

- Kaggle Eedi竞赛组织方
- Qwen团队提供的优秀基础模型
- 开源社区的各种工具和库

## 📧 联系方式

如有问题，欢迎通过以下方式联系：
- GitHub Issues
- Kaggle Discussion

---

**注意**：本项目仅供学习和研究使用。

