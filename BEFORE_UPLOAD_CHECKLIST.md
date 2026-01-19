# 上传GitHub前检查清单 📋

在将项目上传到GitHub之前，请仔细检查以下各项。

## 🔒 安全检查

### ⚠️ 必须检查 - API密钥和敏感信息

- [ ] 检查 `gpt_data.ipynb` 中的OpenAI API密钥
  ```python
  # 不要直接写API密钥！
  # ❌ 错误示例：
  client = OpenAI(api_key='sk-xxxxxxxxxxxxxxxx')
  
  # ✅ 正确示例：
  import os
  client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
  ```

- [ ] 检查 `infer.ipynb` 中是否有硬编码的路径或密钥

- [ ] 检查所有.ipynb文件的输出单元格，清除敏感信息

- [ ] 确认 `kaggle.json` 不在项目中 (已在.gitignore中)

### 🔍 搜索敏感信息

运行以下命令检查：
```bash
# 搜索可能的API密钥
grep -r "api_key\s*=\s*['\"]" *.ipynb *.py

# 搜索token
grep -r "token\s*=\s*['\"]" *.ipynb *.py

# 搜索password
grep -r "password" *.ipynb *.py
```

## 📂 文件检查

### 确认必要文件存在

- [ ] README.md - 项目说明
- [ ] LICENSE - 许可证文件
- [ ] requirements.txt - 依赖清单
- [ ] .gitignore - Git忽略配置
- [ ] CONTRIBUTING.md - 贡献指南
- [ ] docs/ 目录及其中的所有文档

### 确认大文件已忽略

检查 `.gitignore` 是否包含：

- [ ] `*.pth` - PyTorch模型文件
- [ ] `*.bin` - 二进制文件
- [ ] `*.safetensors` - 模型权重
- [ ] `data/` - 数据目录
- [ ] `models/` - 模型目录
- [ ] `output/` - 输出目录

运行检查：
```bash
# 查看将要提交的文件大小
git ls-files -z | xargs -0 du -h | sort -h

# 如果有大文件（>50MB），确认它们在.gitignore中
```

## ✏️ 内容更新

### README.md

- [ ] 替换"你的用户名"为实际的GitHub用户名
- [ ] 检查所有链接是否正确
- [ ] 更新截图（如果有）
- [ ] 确认联系方式

### 代码文件

- [ ] 清理 `gpt_data.ipynb` 的输出单元格
  ```bash
  # 使用nbconvert清理输出
  jupyter nbconvert --clear-output --inplace gpt_data.ipynb
  jupyter nbconvert --clear-output --inplace infer.ipynb
  jupyter nbconvert --clear-output --inplace new_merge.ipynb
  ```

- [ ] 移除调试代码和注释掉的代码
- [ ] 检查代码注释是否充分
- [ ] 统一代码风格

### 配置文件

- [ ] `LLM_vector_train.sh` 中的路径改为相对路径
  ```bash
  # ❌ 避免硬编码绝对路径
  MODEL_PATH=/home/user/models/xxx
  
  # ✅ 使用相对路径
  MODEL_PATH=./models/xxx
  ```

- [ ] 检查 `requirements.txt` 版本号是否合适

## 🧪 功能测试

### 基础测试

- [ ] 运行环境测试脚本
  ```bash
  python scripts/quick_test.py
  ```

- [ ] 确认主要依赖可以导入
  ```python
  import torch
  import transformers
  import peft
  import deepspeed
  ```

### 文档测试

- [ ] 所有Markdown文件可以正常渲染
- [ ] 代码块语法高亮正确
- [ ] 链接没有404错误
- [ ] 中文显示正常

## 📝 Git操作

### 初始化仓库

```bash
# 1. 初始化Git (如果还没有)
git init

# 2. 添加所有文件
git add .

# 3. 检查状态
git status

# 4. 确认没有大文件被添加
git ls-files --stage | awk '$4 > 50000000 {print $4, $2}'
```

### 创建.gitattributes (可选)

创建 `.gitattributes` 文件来处理Jupyter Notebook：

```bash
# .gitattributes
*.ipynb filter=nbstripout
*.ipynb diff=jupyternotebook
*.ipynb merge=jupyternotebook
```

安装nbstripout:
```bash
pip install nbstripout
nbstripout --install
```

### 提交变更

```bash
# 创建首次提交
git commit -m "Initial commit: Complete Kaggle Eedi project structure

- Add comprehensive documentation in Chinese
- Add training and inference pipelines
- Add utility scripts for setup and testing
- Configure proper .gitignore for large files
"

# 检查提交历史
git log --oneline
```

## 🌐 GitHub设置

### 创建GitHub仓库

1. 访问 https://github.com/new
2. 填写仓库信息：
   - Repository name: `Eedi` 或 `Eedi-Mining-Misconceptions`
   - Description: "Kaggle竞赛：使用LLM进行数学误解概念识别"
   - Public / Private: 根据需求选择
   - ⚠️ **不要**勾选 "Initialize with README" (我们已经有了)

### 推送到GitHub

```bash
# 添加远程仓库
git remote add origin https://github.com/你的用户名/Eedi.git

# 推送到main分支
git branch -M main
git push -u origin main
```

### 配置仓库设置

上传后在GitHub上配置：

- [ ] 设置仓库描述
- [ ] 添加Topics标签: `kaggle`, `llm`, `machine-learning`, `pytorch`, `qwen`
- [ ] 启用Issues
- [ ] 启用Discussions (可选)
- [ ] 设置默认分支为 `main`

## 🎨 可选优化

### 添加徽章到README

在README.md顶部添加：

```markdown
# Eedi - 数学误解概念挖掘

![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Kaggle](https://img.shields.io/badge/Kaggle-Competition-20BEFF.svg)
```

### 创建GitHub Actions (可选)

创建 `.github/workflows/lint.yml` 进行代码检查：

```yaml
name: Lint
on: [push, pull_request]
jobs:
  lint:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      - uses: actions/setup-python@v2
        with:
          python-version: '3.10'
      - run: pip install flake8
      - run: flake8 *.py
```

### 添加CITATION.cff (可选)

如果希望他人引用你的项目：

```yaml
# CITATION.cff
cff-version: 1.2.0
title: "Eedi - Mining Misconceptions in Mathematics"
message: "If you use this software, please cite it using these metadata."
type: software
authors:
  - family-names: "你的姓"
    given-names: "你的名"
license: MIT
repository-code: "https://github.com/你的用户名/Eedi"
```

## ✅ 最终检查清单

上传前最后确认：

- [ ] ✅ 所有API密钥和敏感信息已移除
- [ ] ✅ 大文件已在.gitignore中忽略
- [ ] ✅ README中的链接已更新
- [ ] ✅ Jupyter Notebook输出已清理
- [ ] ✅ 代码可以正常运行
- [ ] ✅ 文档没有错别字
- [ ] ✅ Git提交信息清晰
- [ ] ✅ LICENSE文件存在
- [ ] ✅ requirements.txt完整

## 🚀 准备就绪！

当以上所有项都已检查完毕，你就可以放心地上传到GitHub了！

```bash
# 最后一次检查
git status
git log --oneline -5

# 推送到GitHub
git push -u origin main
```

## 📮 上传后

上传完成后：

1. ✅ 访问仓库URL确认所有文件都已上传
2. ✅ 检查README在GitHub上的显示效果
3. ✅ 测试文档中的链接
4. ✅ 在"About"部分添加描述和标签
5. ✅ (可选) 分享到Kaggle Discussion
6. ✅ (可选) 发布第一个Release (v1.0.0)

## 🆘 遇到问题？

### 推送失败

```bash
# 如果遇到 "rejected" 错误
git pull origin main --rebase
git push origin main
```

### 文件太大

```bash
# 如果不小心添加了大文件
git rm --cached 大文件路径
git commit --amend
```

### 撤销提交

```bash
# 撤销最后一次提交（保留更改）
git reset --soft HEAD~1

# 撤销最后一次提交（丢弃更改）
git reset --hard HEAD~1
```

---

**祝你上传顺利！** 🎉

如有问题，请参考：
- [Git文档](https://git-scm.com/doc)
- [GitHub文档](https://docs.github.com/)
- [项目FAQ](docs/FAQ.md)

