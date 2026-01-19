#!/bin/bash
# 模型下载脚本

set -e

echo "🚀 Eedi项目模型下载脚本"
echo "================================"

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# 检查huggingface-cli
if ! command -v huggingface-cli &> /dev/null; then
    echo -e "${YELLOW}⚠️  huggingface-cli未安装，正在安装...${NC}"
    pip install huggingface_hub
fi

# 模型保存目录
MODEL_DIR="./models"
mkdir -p "$MODEL_DIR"

# 是否使用镜像
USE_MIRROR=false
if [[ "$1" == "--mirror" ]]; then
    USE_MIRROR=true
    export HF_ENDPOINT=https://hf-mirror.com
    echo -e "${GREEN}✓ 使用HuggingFace镜像加速${NC}"
fi

# 下载函数
download_model() {
    local model_name=$1
    local local_dir=$2
    
    echo ""
    echo "📦 下载模型: $model_name"
    echo "   保存到: $local_dir"
    
    if [ -d "$local_dir" ] && [ "$(ls -A $local_dir)" ]; then
        echo -e "${YELLOW}⚠️  目录已存在且非空，跳过下载${NC}"
        return
    fi
    
    huggingface-cli download "$model_name" --local-dir "$local_dir"
    
    if [ $? -eq 0 ]; then
        echo -e "${GREEN}✓ 下载完成: $model_name${NC}"
    else
        echo -e "${RED}✗ 下载失败: $model_name${NC}"
        return 1
    fi
}

# 显示菜单
echo ""
echo "请选择要下载的模型:"
echo "  1) Qwen2.5-7B (用于测试)"
echo "  2) Qwen2.5-14B (用于训练)"
echo "  3) Qwen2.5-32B-AWQ (用于推理)"
echo "  4) Qwen2.5-72B-AWQ (用于推理)"
echo "  5) BGE-Large-EN (备用检索模型)"
echo "  6) 全部下载"
echo "  0) 退出"
echo ""

read -p "请输入选项 [0-6]: " choice

case $choice in
    1)
        download_model "Qwen/Qwen2.5-7B" "$MODEL_DIR/Qwen2.5-7B"
        ;;
    2)
        download_model "Qwen/Qwen2.5-14B-Instruct" "$MODEL_DIR/Qwen2.5-14B-Instruct"
        ;;
    3)
        download_model "Qwen/Qwen2.5-32B-Instruct-AWQ" "$MODEL_DIR/Qwen2.5-32B-Instruct-AWQ"
        ;;
    4)
        download_model "Qwen/Qwen2.5-72B-Instruct-AWQ" "$MODEL_DIR/Qwen2.5-72B-Instruct-AWQ"
        ;;
    5)
        download_model "BAAI/bge-large-en-v1.5" "$MODEL_DIR/bge-large-en-v1.5"
        ;;
    6)
        echo -e "${YELLOW}⚠️  下载所有模型需要大量时间和磁盘空间 (>200GB)${NC}"
        read -p "确认继续？[y/N]: " confirm
        if [[ "$confirm" == "y" || "$confirm" == "Y" ]]; then
            download_model "Qwen/Qwen2.5-7B" "$MODEL_DIR/Qwen2.5-7B"
            download_model "Qwen/Qwen2.5-14B-Instruct" "$MODEL_DIR/Qwen2.5-14B-Instruct"
            download_model "Qwen/Qwen2.5-32B-Instruct-AWQ" "$MODEL_DIR/Qwen2.5-32B-Instruct-AWQ"
            download_model "Qwen/Qwen2.5-72B-Instruct-AWQ" "$MODEL_DIR/Qwen2.5-72B-Instruct-AWQ"
            download_model "BAAI/bge-large-en-v1.5" "$MODEL_DIR/bge-large-en-v1.5"
        else
            echo "已取消"
        fi
        ;;
    0)
        echo "退出"
        exit 0
        ;;
    *)
        echo -e "${RED}无效选项${NC}"
        exit 1
        ;;
esac

echo ""
echo "================================"
echo -e "${GREEN}✅ 模型下载完成！${NC}"
echo ""
echo "模型位置: $MODEL_DIR"
echo "磁盘使用: $(du -sh $MODEL_DIR 2>/dev/null || echo 'N/A')"
echo ""
echo "下一步:"
echo "  - 查看模型: ls -lh $MODEL_DIR"
echo "  - 开始训练: bash LLM_vector_train.sh"
echo "  - 运行推理: jupyter notebook infer.ipynb"

