# 项目结构说明

本文档详细说明了项目的目录结构和各文件的用途。

```
Eedi/
│
├── 📄 README.md                     # 项目主文档
├── 📄 LICENSE                       # MIT许可证
├── 📄 CHANGELOG.md                  # 更新日志
├── 📄 CONTRIBUTING.md               # 贡献指南
├── 📄 PROJECT_STRUCTURE.md          # 本文件：项目结构说明
├── 📄 requirements.txt              # Python依赖列表
├── 📄 .gitignore                    # Git忽略配置
│
├── 📂 docs/                         # 文档目录
│   ├── 📄 QUICKSTART.md            # 快速开始指南
│   ├── 📄 SETUP.md                 # 环境配置详细指南
│   ├── 📄 MODEL_DETAILS.md         # 模型架构和训练详情
│   ├── 📄 DATA_FORMAT.md           # 数据格式说明
│   └── 📄 FAQ.md                   # 常见问题解答
│
├── 📂 .github/                      # GitHub配置
│   ├── 📂 ISSUE_TEMPLATE/          # Issue模板
│   │   ├── 📄 bug_report.md        # Bug报告模板
│   │   └── 📄 feature_request.md   # 功能请求模板
│   └── 📄 pull_request_template.md # PR模板
│
├── 📂 scripts/                      # 辅助脚本
│   ├── 📄 quick_test.py            # 环境测试脚本
│   └── 📄 download_models.sh       # 模型下载脚本
│
├── 📓 gpt_data.ipynb               # GPT-4o数据处理Notebook
├── 📓 infer.ipynb                  # 推理流程Notebook
├── 📓 new_merge.ipynb              # 数据合并Notebook
│
├── 🐍 LLM_vector_train.py          # 向量模型训练主程序
├── 📄 LLM_vector_train.sh          # 训练启动脚本
├── 🐍 new_mining.py                # 困难负样本挖掘脚本
│
├── 📂 data/                         # 数据目录 (需要自行下载)
│   ├── 📄 train.csv                # 训练数据 (从Kaggle下载)
│   ├── 📄 test.csv                 # 测试数据 (从Kaggle下载)
│   ├── 📄 misconception_mapping.csv # 误解概念映射 (从Kaggle下载)
│   ├── 📄 doc.jsonl                # 文档语料 (生成)
│   └── 📄 *_mining_res.csv         # 挖掘结果 (生成)
│
├── 📂 models/                       # 模型目录 (需要下载)
│   ├── Qwen2.5-14B-Instruct/       # 基础模型
│   ├── Qwen2.5-32B-Instruct-AWQ/   # 量化模型 (推理)
│   └── Qwen2.5-72B-Instruct-AWQ/   # 量化模型 (推理)
│
└── 📂 output/                       # 输出目录 (训练时生成)
    └── Qwen2.5-14B_qlora/          # LoRA权重
        ├── epoch_0_model/
        ├── epoch_1_model/
        └── ...
```

## 📁 目录详解

### 根目录文件

| 文件 | 用途 | 重要性 |
|------|------|--------|
| `README.md` | 项目主要说明文档，包含快速入门和概览 | ⭐⭐⭐⭐⭐ |
| `requirements.txt` | Python依赖包列表，用于环境配置 | ⭐⭐⭐⭐⭐ |
| `.gitignore` | Git版本控制忽略配置 | ⭐⭐⭐⭐⭐ |
| `LICENSE` | 开源许可证 (MIT) | ⭐⭐⭐⭐ |
| `CHANGELOG.md` | 版本更新记录 | ⭐⭐⭐ |
| `CONTRIBUTING.md` | 贡献指南，说明如何参与项目 | ⭐⭐⭐ |
| `PROJECT_STRUCTURE.md` | 项目结构说明 (本文件) | ⭐⭐⭐ |

### 📂 docs/ - 文档目录

详细的项目文档，帮助用户理解和使用项目。

| 文件 | 内容 | 适合人群 |
|------|------|----------|
| `QUICKSTART.md` | 10分钟快速入门指南 | 新手 ⭐⭐⭐⭐⭐ |
| `SETUP.md` | 详细的环境配置步骤 | 所有人 ⭐⭐⭐⭐⭐ |
| `MODEL_DETAILS.md` | 模型架构、训练细节、性能分析 | 进阶用户 ⭐⭐⭐⭐ |
| `DATA_FORMAT.md` | 数据格式、Prompt模板说明 | 开发者 ⭐⭐⭐⭐ |
| `FAQ.md` | 常见问题解答 (30+问题) | 所有人 ⭐⭐⭐⭐ |

### 📂 .github/ - GitHub配置

GitHub平台相关的配置和模板。

- **ISSUE_TEMPLATE/** - Issue模板，规范化问题报告
  - `bug_report.md` - Bug报告模板
  - `feature_request.md` - 功能请求模板

- `pull_request_template.md` - Pull Request模板，规范化代码贡献

### 📂 scripts/ - 辅助脚本

实用脚本工具，简化常见操作。

| 脚本 | 功能 | 使用场景 |
|------|------|----------|
| `quick_test.py` | 环境测试，验证配置 | 初次配置后 |
| `download_models.sh` | 批量下载模型 | 准备模型时 |

**使用方法**:
```bash
# 测试环境
python scripts/quick_test.py

# 下载模型 (Linux/Mac)
bash scripts/download_models.sh

# 使用镜像加速 (国内用户)
bash scripts/download_models.sh --mirror
```

### 📓 Jupyter Notebooks

交互式的数据处理和推理流程。

| Notebook | 功能 | 阶段 |
|----------|------|------|
| `gpt_data.ipynb` | 使用GPT-4o从图像提取数学问题 | 数据准备 |
| `new_merge.ipynb` | 数据合并和格式转换 | 数据准备 |
| `infer.ipynb` | 完整的推理pipeline (向量检索+LLM) | 推理 ⭐⭐⭐⭐⭐ |

### 🐍 Python脚本

核心训练和数据处理脚本。

| 脚本 | 功能 | 运行方式 |
|------|------|----------|
| `LLM_vector_train.py` | 向量模型训练主程序 | `bash LLM_vector_train.sh` |
| `LLM_vector_train.sh` | 训练启动脚本 (配置参数) | `bash LLM_vector_train.sh` |
| `new_mining.py` | 困难负样本挖掘 | `python new_mining.py` |

### 📂 data/ - 数据目录

存放训练和测试数据 (需要自行下载)。

**从Kaggle下载**:
```bash
kaggle competitions download -c eedi-mining-misconceptions-in-mathematics
unzip eedi-mining-misconceptions-in-mathematics.zip -d data/
```

**数据文件**:
- `train.csv` - 训练数据 (~4000样本)
- `test.csv` - 测试数据 (~9样本)
- `misconception_mapping.csv` - 误解概念映射表 (2500+)

**生成的文件**:
- `doc.jsonl` - 文档语料库
- `*_mining_res.csv` - 困难负样本挖掘结果
- `*.jsonl` - 训练数据JSONL格式

### 📂 models/ - 模型目录

存放预训练模型 (需要下载)。

**推荐模型**:
```
models/
├── Qwen2.5-14B-Instruct/       # 用于训练 (~28GB)
├── Qwen2.5-32B-Instruct-AWQ/   # 用于推理 (~20GB)
└── Qwen2.5-72B-Instruct-AWQ/   # 用于推理 (~45GB)
```

**下载方式**:
```bash
# 方法1: 使用提供的脚本
bash scripts/download_models.sh

# 方法2: 手动下载
huggingface-cli download Qwen/Qwen2.5-14B-Instruct --local-dir models/Qwen2.5-14B-Instruct
```

### 📂 output/ - 输出目录

训练时自动生成，包含模型checkpoint。

**结构**:
```
output/
└── Qwen2.5-14B_qlora/
    ├── epoch_0_model/
    │   ├── adapter.bin          # LoRA权重 (~200MB)
    │   └── config.json
    ├── epoch_1_model/
    └── ...
```

## 🔄 典型工作流程

### 1️⃣ 环境配置

```bash
# 1. 克隆项目
git clone https://github.com/你的用户名/Eedi.git
cd Eedi

# 2. 安装依赖
pip install -r requirements.txt

# 3. 测试环境
python scripts/quick_test.py
```

### 2️⃣ 数据准备

```bash
# 1. 下载Kaggle数据
kaggle competitions download -c eedi-mining-misconceptions-in-mathematics
unzip eedi-mining-misconceptions-in-mathematics.zip -d data/

# 2. (可选) 使用GPT-4o处理图像数据
jupyter notebook gpt_data.ipynb

# 3. 挖掘困难负样本
python new_mining.py

# 4. 合并数据
jupyter notebook new_merge.ipynb
```

### 3️⃣ 模型训练

```bash
# 1. 下载基础模型
bash scripts/download_models.sh

# 2. 配置训练参数 (编辑 LLM_vector_train.sh)
vim LLM_vector_train.sh

# 3. 开始训练
bash LLM_vector_train.sh
```

### 4️⃣ 模型推理

```bash
# 打开推理notebook
jupyter notebook infer.ipynb

# 按顺序运行所有cell
# 生成 submission.csv
```

### 5️⃣ 提交结果

```bash
# 在Kaggle上提交
# submission.csv
```

## 📊 文件大小参考

| 类型 | 大小 | 说明 |
|------|------|------|
| 训练数据 | ~10MB | CSV文件 |
| 基础模型 | ~28GB | Qwen2.5-14B |
| 量化模型 | ~20-45GB | AWQ量化 |
| LoRA权重 | ~200MB | 每个checkpoint |
| 推理结果 | ~100KB | submission.csv |

## 🔗 相关链接

- [Kaggle竞赛页面](https://www.kaggle.com/competitions/eedi-mining-misconceptions-in-mathematics)
- [Qwen2.5模型](https://huggingface.co/Qwen)
- [项目GitHub仓库](https://github.com/你的用户名/Eedi)

## 💡 提示

1. **磁盘空间**: 确保至少有100GB可用空间
2. **GPU显存**: 训练需要3×24GB+，推理需要2×40GB+
3. **网络**: 下载模型需要良好的网络连接，国内用户建议使用镜像
4. **版本控制**: 建议将大文件 (模型、数据) 排除在Git之外

---

**需要帮助？** 查看 [FAQ](docs/FAQ.md) 或提交 [Issue](../../issues)

