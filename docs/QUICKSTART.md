# 快速开始指南

这是一个10分钟快速上手指南，帮助你快速运行项目。

## 🎯 目标

完成以下任务：
- ✅ 配置环境
- ✅ 下载数据和模型
- ✅ 运行推理
- ✅ 提交结果

## 📦 第1步: 环境准备 (2分钟)

### 方法A: 使用Conda (推荐)

```bash
# 克隆项目
git clone https://github.com/你的用户名/Eedi.git
cd Eedi

# 创建环境
conda create -n eedi python=3.10 -y
conda activate eedi

# 安装依赖
pip install -r requirements.txt
```

### 方法B: 使用Kaggle (最简单)

直接在Kaggle Notebook中运行，跳过环境配置步骤。

## 📊 第2步: 准备数据 (2分钟)

### 在Kaggle上

1. Fork [竞赛页面](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics)
2. 在Notebook中添加竞赛数据作为Input
3. 数据自动可用

### 在本地

```bash
# 安装Kaggle API
pip install kaggle

# 下载数据
kaggle competitions download -c eedi-mining-misconceptions-in-mathematics

# 解压
mkdir data
unzip eedi-mining-misconceptions-in-mathematics.zip -d data/

# 验证
ls data/
# 应该看到: train.csv, test.csv, misconception_mapping.csv
```

## 🤖 第3步: 下载模型 (3分钟)

```bash
# 安装HuggingFace CLI
pip install huggingface_hub

# 下载基础模型 (可选，会自动下载)
huggingface-cli download Qwen/Qwen2.5-14B-Instruct --local-dir models/Qwen2.5-14B

# 或使用镜像 (国内用户)
export HF_ENDPOINT=https://hf-mirror.com
```

## 🚀 第4步: 快速推理 (3分钟)

### 方法A: 使用预训练模型推理

打开 `infer.ipynb` 并按顺序运行所有单元格：

```bash
# 启动Jupyter
jupyter notebook infer.ipynb
```

主要步骤：
1. 加载数据
2. 加载向量模型
3. 向量检索 (Top-100)
4. (可选) LLM重排序
5. 生成提交文件

### 方法B: 运行简化版推理

创建 `quick_infer.py`:

```python
import pandas as pd
from sentence_transformers import SentenceTransformer, util

# 1. 加载数据
test_df = pd.read_csv('data/test.csv')
misconception_df = pd.read_csv('data/misconception_mapping.csv')

# 2. 加载模型 (使用预训练BGE)
model = SentenceTransformer('BAAI/bge-large-en-v1.5')

# 3. 编码
misconceptions = misconception_df['MisconceptionName'].tolist()
doc_embeddings = model.encode(misconceptions, convert_to_tensor=True)

# 4. 推理
results = []
for _, row in test_df.iterrows():
    for choice in ['A', 'B', 'C', 'D']:
        if choice == row['CorrectAnswer']:
            continue
        
        # 构造查询
        query = f"{row['QuestionText']} Correct: {row[f'Answer{row.CorrectAnswer}Text']} Wrong: {row[f'Answer{choice}Text']}"
        query_embedding = model.encode(query, convert_to_tensor=True)
        
        # 检索Top-25
        hits = util.semantic_search(query_embedding, doc_embeddings, top_k=25)[0]
        pred_ids = ' '.join([str(hit['corpus_id']) for hit in hits])
        
        results.append({
            'QuestionId_Answer': f"{row['QuestionId']}_{choice}",
            'MisconceptionId': pred_ids
        })

# 5. 保存
submission = pd.DataFrame(results)
submission.to_csv('submission.csv', index=False)
print("✅ 提交文件已生成: submission.csv")
```

运行:
```bash
python quick_infer.py
```

## 📤 第5步: 提交结果

### 在Kaggle上提交

1. 确保生成了 `submission.csv`
2. 点击 "Submit to Competition"
3. 查看分数

### 验证格式

```python
import pandas as pd

sub = pd.read_csv('submission.csv')
print(f"行数: {len(sub)}")
print(f"列名: {sub.columns.tolist()}")
print(f"样例:\n{sub.head()}")

# 检查格式
assert 'QuestionId_Answer' in sub.columns
assert 'MisconceptionId' in sub.columns
assert all(len(ids.split()) == 25 for ids in sub['MisconceptionId'])
print("✅ 格式正确!")
```

## 🎓 下一步

### 提升性能

1. **训练自己的模型**
```bash
bash LLM_vector_train.sh
```

2. **使用LLM重排序**
- 参考 `infer.ipynb` 中的完整pipeline
- 需要更多GPU资源 (2×A100 80GB)

3. **模型融合**
```python
# 训练多个模型并融合
model1_preds = pd.read_csv('submission1.csv')
model2_preds = pd.read_csv('submission2.csv')
# ... 融合逻辑
```

### 学习更多

- 📖 阅读 [详细文档](../README.md)
- 🔧 查看 [环境配置](SETUP.md)
- 🤔 查看 [FAQ](FAQ.md)
- 💡 查看 [模型详情](MODEL_DETAILS.md)

## ⚠️ 常见问题

### Q: CUDA out of memory?
```bash
# 使用更小的batch size
batch_size = 8  # 改为 4 或 2
```

### Q: 模型下载慢?
```bash
# 使用镜像
export HF_ENDPOINT=https://hf-mirror.com
```

### Q: 推理太慢?
```python
# 使用GPU
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = model.to(device)
```

## 🎉 完成！

恭喜！你已经完成了快速入门。现在你可以：

- ✅ 运行基础推理
- ✅ 生成提交文件
- ✅ 了解项目结构

继续探索更高级的功能，或开始训练自己的模型！

---

**需要帮助？** 查看 [FAQ](FAQ.md) 或在 [Issues](../../issues) 中提问。

