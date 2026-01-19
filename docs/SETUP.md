# 环境配置指南

## 🖥️ 系统要求

### 最低配置

- **操作系统**: Linux (Ubuntu 20.04+) / Windows 10+ (WSL2)
- **Python**: 3.10+
- **CUDA**: 11.8+
- **GPU**: 24GB+ VRAM (训练) / 16GB+ VRAM (推理)
- **内存**: 32GB+ RAM
- **存储**: 100GB+ 可用空间

### 推荐配置

- **操作系统**: Ubuntu 22.04 LTS
- **Python**: 3.10
- **CUDA**: 12.1
- **GPU**: 
  - 训练: 3×A100 40GB or 3×H100 80GB
  - 推理: 2×A100 80GB
- **内存**: 128GB+ RAM
- **存储**: 500GB+ SSD

## 📦 环境安装

### 方法1: Conda环境（推荐）

```bash
# 1. 创建conda环境
conda create -n eedi python=3.10 -y
conda activate eedi

# 2. 安装PyTorch (CUDA 11.8)
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia

# 或安装PyTorch (CUDA 12.1)
# conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia

# 3. 安装其他依赖
pip install -r requirements.txt

# 4. 安装DeepSpeed
pip install deepspeed
```

### 方法2: Docker容器

```bash
# 1. 拉取基础镜像
docker pull nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04

# 2. 构建镜像
docker build -t eedi:latest .

# 3. 运行容器
docker run --gpus all -it \
  -v $(pwd):/workspace \
  -p 8888:8888 \
  eedi:latest
```

**Dockerfile示例**:
```dockerfile
FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04

# 安装Python和依赖
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    git \
    wget

# 安装Python包
COPY requirements.txt /tmp/
RUN pip3 install --no-cache-dir -r /tmp/requirements.txt

# 设置工作目录
WORKDIR /workspace

# 启动Jupyter
CMD ["jupyter", "notebook", "--ip=0.0.0.0", "--allow-root", "--no-browser"]
```

### 方法3: Kaggle环境

```python
# 在Kaggle Notebook中
!pip install transformers peft accelerate bitsandbytes -U
!pip install sentence-transformers vllm deepspeed
```

## 🔧 配置验证

### 1. 检查GPU

```bash
# 检查CUDA
nvidia-smi

# 检查PyTorch
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU count: {torch.cuda.device_count()}')"
```

**预期输出**:
```
CUDA available: True
GPU count: 3
```

### 2. 检查依赖版本

```bash
python -c "import transformers; print(f'transformers: {transformers.__version__}')"
python -c "import torch; print(f'torch: {torch.__version__}')"
python -c "import deepspeed; print(f'deepspeed: {deepspeed.__version__}')"
```

### 3. 测试模型加载

```python
from transformers import AutoTokenizer, AutoModel

model_name = "Qwen/Qwen2.5-7B"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
print(f"✓ Tokenizer loaded: {model_name}")

# 如果需要测试模型加载（需要大量显存）
# model = AutoModel.from_pretrained(model_name, trust_remote_code=True, device_map="auto")
# print(f"✓ Model loaded: {model_name}")
```

## 📁 数据准备

### 1. 下载Kaggle数据

```bash
# 安装Kaggle API
pip install kaggle

# 配置API密钥
mkdir -p ~/.kaggle
cp kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json

# 下载数据
kaggle competitions download -c eedi-mining-misconceptions-in-mathematics

# 解压
unzip eedi-mining-misconceptions-in-mathematics.zip -d data/
```

### 2. 组织数据目录

```bash
mkdir -p data
cd data

# 确保有以下文件
ls -lh
# train.csv
# test.csv
# misconception_mapping.csv
```

### 3. 预处理数据

```bash
# 运行数据挖掘脚本
python new_mining.py

# 运行数据合并脚本
jupyter nbconvert --execute new_merge.ipynb
```

## 🤗 模型下载

### 1. HuggingFace模型

```bash
# 方法1: 自动下载（训练/推理时）
# 模型会自动从HuggingFace下载到 ~/.cache/huggingface/

# 方法2: 手动下载
pip install huggingface_hub
huggingface-cli download Qwen/Qwen2.5-14B-Instruct --local-dir ./models/Qwen2.5-14B-Instruct

# 方法3: 使用镜像（国内用户）
export HF_ENDPOINT=https://hf-mirror.com
huggingface-cli download Qwen/Qwen2.5-14B-Instruct --local-dir ./models/Qwen2.5-14B-Instruct
```

### 2. 量化模型

```bash
# AWQ量化模型
huggingface-cli download TheBloke/Qwen2.5-72B-Instruct-AWQ --local-dir ./models/Qwen2.5-72B-AWQ
```

## ⚙️ 配置文件

### 1. 修改训练脚本

编辑 `LLM_vector_train.sh`:

```bash
# 设置数据路径
DATA_NAME="你的训练数据文件名"
DOC_NAME="doc"

# 设置模型路径
MODEL_PATH="./models/Qwen2.5-14B-Instruct"  # 或使用HF路径

# 设置输出路径
OUTPUT="./output/${MODEL_USE}_qlora"

# 设置GPU
# 单GPU: --include localhost:0
# 多GPU: --include localhost:0,1,2
```

### 2. 配置推理参数

编辑 `infer.ipynb`:

```python
# 模型路径
model_path = "/path/to/your/model"
lora_path = "/path/to/your/lora/adapter.bin"

# 推理设备
device = 'cuda:0'  # 或 'auto'

# batch size
batch_size = 8
```

## 🐛 常见问题

### Q1: CUDA out of memory

**解决方案**:
```bash
# 1. 减小batch size
per_device_train_batch_size=4

# 2. 使用gradient checkpointing
--gradient_checkpointing

# 3. 使用ZeRO-3
--zero_stage 3

# 4. 使用8-bit量化
# 在模型加载时使用 load_in_8bit=True
```

### Q2: HuggingFace下载慢

**解决方案**:
```bash
# 使用镜像
export HF_ENDPOINT=https://hf-mirror.com

# 或使用代理
export HTTP_PROXY=http://your-proxy:port
export HTTPS_PROXY=http://your-proxy:port
```

### Q3: DeepSpeed初始化失败

**解决方案**:
```bash
# 检查CUDA版本
nvcc --version

# 重新安装DeepSpeed
pip uninstall deepspeed -y
DS_BUILD_OPS=1 pip install deepspeed --global-option="build_ext" --global-option="-j8"
```

### Q4: transformers版本冲突

**解决方案**:
```bash
# 创建新的干净环境
conda create -n eedi-clean python=3.10 -y
conda activate eedi-clean

# 严格按顺序安装
pip install torch==2.0.0
pip install transformers==4.44.0
pip install -r requirements.txt
```

### Q5: vLLM安装失败

**解决方案**:
```bash
# 确保CUDA版本兼容
# vLLM需要CUDA 11.8+

# 从源码安装
git clone https://github.com/vllm-project/vllm.git
cd vllm
pip install -e .
```

## 📊 性能优化

### 1. 训练优化

```bash
# 使用混合精度
--fp16 True

# 使用Flash Attention 2
pip install flash-attn --no-build-isolation

# 增加数据加载workers
--num_workers 4
```

### 2. 推理优化

```python
# 使用量化
model = AutoModel.from_pretrained(
    model_path,
    load_in_4bit=True,
    device_map="auto"
)

# 使用vLLM加速
import vllm
llm = vllm.LLM(
    model_path,
    tensor_parallel_size=2,
    gpu_memory_utilization=0.9
)
```

## 🧪 测试安装

运行测试脚本验证环境:

```bash
python -c "
import torch
import transformers
import deepspeed
import peft
import vllm

print('✓ All packages imported successfully!')
print(f'PyTorch: {torch.__version__}')
print(f'Transformers: {transformers.__version__}')
print(f'DeepSpeed: {deepspeed.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
print(f'GPU count: {torch.cuda.device_count()}')
"
```

## 🔗 相关资源

- [PyTorch安装指南](https://pytorch.org/get-started/locally/)
- [DeepSpeed文档](https://www.deepspeed.ai/getting-started/)
- [HuggingFace文档](https://huggingface.co/docs)
- [vLLM文档](https://docs.vllm.ai/)

---

如遇其他问题，请在GitHub Issues中提问。

