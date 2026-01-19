#!/usr/bin/env python3
"""
快速测试脚本 - 验证环境配置是否正确
"""

import sys

def test_imports():
    """测试必要的库是否可以导入"""
    print("🔍 测试包导入...")
    
    packages = [
        ('torch', 'PyTorch'),
        ('transformers', 'Transformers'),
        ('peft', 'PEFT'),
        ('deepspeed', 'DeepSpeed'),
        ('pandas', 'Pandas'),
        ('numpy', 'NumPy'),
        ('sklearn', 'Scikit-learn'),
    ]
    
    failed = []
    for package, name in packages:
        try:
            __import__(package)
            print(f"  ✅ {name}")
        except ImportError:
            print(f"  ❌ {name} - 未安装")
            failed.append(name)
    
    if failed:
        print(f"\n❌ 以下包未安装: {', '.join(failed)}")
        print("请运行: pip install -r requirements.txt")
        return False
    
    print("\n✅ 所有必要的包都已安装!")
    return True

def test_torch():
    """测试PyTorch和CUDA"""
    print("\n🔍 测试PyTorch和CUDA...")
    
    import torch
    print(f"  PyTorch版本: {torch.__version__}")
    print(f"  CUDA可用: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"  GPU数量: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"    GPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"      显存: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.1f} GB")
        print("\n✅ CUDA配置正确!")
        return True
    else:
        print("\n⚠️  CUDA不可用，将使用CPU (训练会非常慢)")
        return False

def test_transformers():
    """测试Transformers"""
    print("\n🔍 测试Transformers...")
    
    try:
        from transformers import AutoTokenizer
        # 使用一个小模型测试
        tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        test_text = "Hello, world!"
        tokens = tokenizer(test_text)
        print(f"  测试tokenization: '{test_text}'")
        print(f"  Token IDs: {tokens['input_ids'][:5]}...")
        print("\n✅ Transformers工作正常!")
        return True
    except Exception as e:
        print(f"\n❌ Transformers测试失败: {e}")
        return False

def test_data():
    """测试数据文件"""
    print("\n🔍 检查数据文件...")
    
    import os
    
    data_files = [
        'data/train.csv',
        'data/test.csv',
        'data/misconception_mapping.csv',
    ]
    
    missing = []
    for file in data_files:
        if os.path.exists(file):
            size = os.path.getsize(file) / 1024  # KB
            print(f"  ✅ {file} ({size:.1f} KB)")
        else:
            print(f"  ❌ {file} - 不存在")
            missing.append(file)
    
    if missing:
        print("\n⚠️  部分数据文件缺失")
        print("请从Kaggle下载数据:")
        print("  kaggle competitions download -c eedi-mining-misconceptions-in-mathematics")
        return False
    
    print("\n✅ 所有数据文件都存在!")
    return True

def test_simple_inference():
    """测试简单的推理流程"""
    print("\n🔍 测试简单推理...")
    
    try:
        import torch
        import pandas as pd
        from transformers import AutoTokenizer, AutoModel
        
        # 测试数据
        test_query = "What is 2+2?"
        test_doc = "Confusion about addition"
        
        print("  加载小型模型 (sentence-transformers/all-MiniLM-L6-v2)...")
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        
        print("  编码测试...")
        query_emb = model.encode(test_query)
        doc_emb = model.encode(test_doc)
        
        # 计算相似度
        import numpy as np
        similarity = np.dot(query_emb, doc_emb) / (np.linalg.norm(query_emb) * np.linalg.norm(doc_emb))
        print(f"  相似度: {similarity:.4f}")
        
        print("\n✅ 推理测试通过!")
        return True
        
    except Exception as e:
        print(f"\n❌ 推理测试失败: {e}")
        return False

def main():
    """运行所有测试"""
    print("="*60)
    print("🚀 Eedi项目环境测试")
    print("="*60)
    
    results = []
    
    # 运行测试
    results.append(("包导入", test_imports()))
    results.append(("PyTorch/CUDA", test_torch()))
    results.append(("Transformers", test_transformers()))
    results.append(("数据文件", test_data()))
    results.append(("简单推理", test_simple_inference()))
    
    # 汇总结果
    print("\n" + "="*60)
    print("📊 测试结果汇总")
    print("="*60)
    
    for name, result in results:
        status = "✅ 通过" if result else "❌ 失败"
        print(f"  {name}: {status}")
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    print(f"\n总计: {passed}/{total} 测试通过")
    
    if passed == total:
        print("\n🎉 恭喜！环境配置完全正确，可以开始使用了！")
        print("\n下一步:")
        print("  1. 查看快速开始: docs/QUICKSTART.md")
        print("  2. 运行推理: jupyter notebook infer.ipynb")
        print("  3. 训练模型: bash LLM_vector_train.sh")
        return 0
    else:
        print("\n⚠️  部分测试失败，请根据上述信息修复问题")
        print("需要帮助？查看: docs/SETUP.md")
        return 1

if __name__ == "__main__":
    sys.exit(main())

