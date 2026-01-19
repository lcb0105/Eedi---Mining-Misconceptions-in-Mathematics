# 数据格式说明

## 📁 数据文件结构

```
data/
├── train.csv                    # 训练数据
├── test.csv                     # 测试数据
├── misconception_mapping.csv   # 误解概念映射
├── doc.jsonl                    # 文档数据（生成）
└── *_mining_res.csv            # 挖掘结果（生成）
```

## 📊 原始数据格式

### 1. train.csv

训练数据包含数学问题及其相关信息。

| 列名 | 类型 | 说明 | 示例 |
|------|------|------|------|
| QuestionId | int | 问题唯一ID | 1 |
| ConstructId | int | 知识点ID | 123 |
| ConstructName | str | 知识点名称 | "Multiplication" |
| SubjectId | int | 科目ID | 5 |
| SubjectName | str | 科目名称 | "Algebra" |
| QuestionText | str | 问题文本 | "What is 2+2?" |
| CorrectAnswer | str | 正确答案选项 | "C" |
| AnswerAText | str | 选项A的文本 | "3" |
| AnswerBText | str | 选项B的文本 | "5" |
| AnswerCText | str | 选项C的文本 | "4" |
| AnswerDText | str | 选项D的文本 | "6" |
| MisconceptionAId | float | 选项A的误解ID | 123.0 or NaN |
| MisconceptionBId | float | 选项B的误解ID | 456.0 or NaN |
| MisconceptionCId | float | 选项C的误解ID | NaN (正确答案) |
| MisconceptionDId | float | 选项D的误解ID | 789.0 or NaN |

**数据统计**:
- 训练样本数: ~4,000+
- 问题数: ~1,500+
- 每个问题3个错误选项
- 有效误解标注: ~3,500+

**示例**:
```csv
QuestionId,ConstructName,SubjectName,QuestionText,CorrectAnswer,AnswerAText,AnswerBText,AnswerCText,AnswerDText,MisconceptionAId,MisconceptionBId,MisconceptionDId
1,"Adding fractions","Fractions","What is 1/2 + 1/3?","C","2/5","1/5","5/6","2/3",123,456,789
```

### 2. test.csv

测试数据格式与train.csv相同，但不包含MisconceptionId列。

| 列名 | 类型 | 说明 |
|------|------|------|
| QuestionId | int | 问题唯一ID |
| ... | ... | (同train.csv) |
| AnswerDText | str | 选项D的文本 |

### 3. misconception_mapping.csv

误解概念的映射表。

| 列名 | 类型 | 说明 | 示例 |
|------|------|------|------|
| MisconceptionId | int | 误解概念ID | 123 |
| MisconceptionName | str | 误解概念描述 | "Thinks addition is commutative" |

**数据统计**:
- 误解概念总数: 2,500+
- 平均长度: 50-100字符

**示例**:
```csv
MisconceptionId,MisconceptionName
123,"Believes addition is not commutative"
456,"Adds instead of subtracts when calculating the difference"
789,"Does not account for the zero when multiplying"
```

## 🔄 处理后的数据格式

### 1. doc.jsonl

文档语料库，用于训练和检索。

```json
{
  "2453": "Does not realize we can write a division as a fraction"
}
```

**生成方式**:
```python
misconception_mapping = pd.read_csv('misconception_mapping.csv')
doc_dict = {
    str(row['MisconceptionId']): row['MisconceptionName']
    for _, row in misconception_mapping.iterrows()
}
```

### 2. 训练数据 JSONL

用于向量模型训练的数据格式。

```json
{
  "query": "Instruct: Given a math question...\nQuery: ###question###:...",
  "pos": [2453],
  "neg": [1234, 5678, 9012, ...]
}
```

**字段说明**:
- `query`: 格式化后的查询文本
- `pos`: 正样本ID列表（通常长度为1）
- `neg`: 负样本ID列表（通常包含7-100个困难负样本）

**完整示例**:
```json
{
  "query": "Instruct: Given a math question and a misconcepte incorrect answer, please retrieve the most accurate reason for the misconception.\nQuery: ###question###:Algebra-Adding fractions-What is 1/2 + 1/3?\n###Correct Answer###:5/6\n###Misconcepte Incorrect answer###:2/5",
  "pos": [123],
  "neg": [456, 789, 234, 567, 890, 345, 678]
}
```

### 3. Mining结果 CSV

困难负样本挖掘的结果。

| 列名 | 类型 | 说明 |
|------|------|------|
| QuestionId | int | 问题ID |
| query_text | str | 格式化的查询文本 |
| answer_id | int | 正确的误解概念ID |
| new_had_recall_pids | list | 检索到的困难负样本列表 |
| preds | list | Top-25预测 |
| fold | int | 交叉验证折数 |

**示例**:
```csv
QuestionId,query_text,answer_id,new_had_recall_pids,preds,fold
1,"Instruct: ...",123,"[456, 789, 234, ...]","[123, 456, 789, ...]",0
```

## 📝 Prompt模板

### 训练阶段

```python
task_description = 'Given a math question and a misconcepte incorrect answer, please retrieve the most accurate reason for the misconception.'

query_text = f"""###question###:{SubjectName}-{ConstructName}-{QuestionText}
###Correct Answer###:{CorrectAnswerText}
###Misconcepte Incorrect answer###:{WrongAnswerText}"""

final_query = f"Instruct: {task_description}\nQuery: {query_text}"
```

### 推理阶段 - Rerank

```python
prompt = f"""Here is a question about {ConstructName}({SubjectName}).
Question: {QuestionText}
Correct Answer: {CorrectAnswerText}
Incorrect Answer: {WrongAnswerText}

You are a Mathematics teacher. Your task is to reason and identify 
the misconception behind the Incorrect Answer with the Question.
Pick the correct misconception number from the below:

{Retrieval_Results}
"""
```

### 推理阶段 - Generate

```python
prompt = f"""Here is a question about {ConstructName}({SubjectName}).
Question: {QuestionText}
Correct Answer: {CorrectAnswerText}
Incorrect Answer: {WrongAnswerText}

You are a Mathematics teacher. Your task is to reason and identify 
the misconception behind the Incorrect Answer with the Question.
Answer concisely what misconception it is to lead to getting the 
incorrect answer.

There are some relative and possible misconceptions below:
{Retrieval_Results}
"""
```

## 🎯 提交格式

### submission.csv

| 列名 | 类型 | 说明 | 示例 |
|------|------|------|------|
| QuestionId_Answer | str | 问题ID_答案选项 | "1_A" |
| MisconceptionId | str | 预测的误解ID（空格分隔） | "123 456 789 ..." |

**要求**:
- 每行对应一个 QuestionId_Answer 组合
- MisconceptionId: 25个预测结果，空格分隔
- 顺序重要（用于计算MAP@25）

**示例**:
```csv
QuestionId_Answer,MisconceptionId
1_A,123 456 789 234 567 890 345 678 901 234 567 890 123 456 789 234 567 890 345 678 901 234 567 890 345
1_B,456 123 789 234 567 890 345 678 901 234 567 890 123 456 789 234 567 890 345 678 901 234 567 890 345
1_D,789 123 456 234 567 890 345 678 901 234 567 890 123 456 789 234 567 890 345 678 901 234 567 890 345
```

## 🔧 数据处理脚本

### 1. 生成doc.jsonl

```python
import json
import pandas as pd

misconception_mapping = pd.read_csv('misconception_mapping.csv')
doc_dict = {
    str(row['MisconceptionId']): row['MisconceptionName']
    for _, row in misconception_mapping.iterrows()
}

with open('doc.jsonl', 'w') as f:
    json.dump(doc_dict, f)
```

### 2. 准备训练数据

```python
# 见 new_merge.ipynb
```

### 3. 挖掘困难负样本

```python
# 见 new_mining.py
```

## ⚠️ 注意事项

1. **编码问题**: 所有文件使用UTF-8编码
2. **缺失值**: 使用NaN或"nan"字符串表示
3. **ID类型**: MisconceptionId在不同文件中可能是int或str
4. **特殊字符**: QuestionText中包含LaTeX公式，使用\[ \]或\( \)包裹
5. **数据清洗**: 
   - 过滤CorrectAnswer选项（无MisconceptionId）
   - 过滤MisconceptionId为NaN的样本
   - 去除重复样本

## 📊 数据统计

| 项目 | 数量 |
|------|------|
| 训练问题数 | ~1,500 |
| 训练样本数 | ~4,000 |
| 测试样本数 | ~9 |
| 误解概念总数 | 2,500+ |
| 平均每题选项数 | 4 |
| 平均每题有效标注数 | 2.5 |
| 困难负样本数/样本 | 100 |
| 训练用负样本数/样本 | 7 |

## 🔗 相关链接

- [Kaggle竞赛数据页面](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics/data)
- [数据处理示例](../new_merge.ipynb)
- [困难负样本挖掘](../new_mining.py)

