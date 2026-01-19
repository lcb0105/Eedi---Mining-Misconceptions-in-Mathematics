# 贡献指南

感谢你对Eedi项目的关注！我们欢迎任何形式的贡献。

## 🤝 如何贡献

### 报告问题

如果你发现了bug或有功能建议，请：

1. 检查 [Issues](../../issues) 页面，确认问题尚未被报告
2. 创建新的Issue，包含：
   - 清晰的标题和描述
   - 重现步骤（如果是bug）
   - 期望行为和实际行为
   - 环境信息（Python版本、GPU型号等）

### 提交代码

1. **Fork项目**
   ```bash
   # Fork到你的GitHub账号
   # 然后克隆到本地
   git clone https://github.com/你的用户名/Eedi.git
   cd Eedi
   ```

2. **创建分支**
   ```bash
   git checkout -b feature/your-feature-name
   # 或
   git checkout -b fix/your-bug-fix
   ```

3. **进行修改**
   - 保持代码风格一致
   - 添加必要的注释
   - 更新相关文档

4. **测试你的更改**
   ```bash
   # 确保代码能够正常运行
   python -c "import your_module"
   ```

5. **提交更改**
   ```bash
   git add .
   git commit -m "描述你的更改"
   ```

6. **推送到GitHub**
   ```bash
   git push origin feature/your-feature-name
   ```

7. **创建Pull Request**
   - 在GitHub上创建PR
   - 详细描述你的更改
   - 链接相关的Issue

## 📝 代码规范

### Python代码风格

- 遵循 PEP 8 规范
- 使用有意义的变量名
- 函数和类添加文档字符串
- 保持函数简洁，单一职责

示例：
```python
def calculate_map_at_k(predictions: list, ground_truth: list, k: int = 25) -> float:
    """
    计算MAP@K指标
    
    Args:
        predictions: 预测结果列表
        ground_truth: 真实标签列表
        k: 截断位置
        
    Returns:
        float: MAP@K分数
    """
    # 实现代码...
    pass
```

### Notebook规范

- 在顶部添加说明性Markdown单元格
- 每个代码块前添加注释说明用途
- 清理不必要的输出
- 保持执行顺序正确

### 提交信息规范

使用清晰的提交信息：
- `feat: 添加新功能`
- `fix: 修复bug`
- `docs: 更新文档`
- `refactor: 重构代码`
- `perf: 性能优化`
- `test: 添加测试`

## 🧪 测试

在提交PR之前，请确保：
- [ ] 代码能够正常运行
- [ ] 没有引入新的警告或错误
- [ ] 更新了相关文档
- [ ] 添加了必要的注释

## 📚 文档

如果你的更改涉及到：
- 新功能：请在README.md中添加使用说明
- API变更：请更新相关文档
- 配置变更：请更新配置说明

## 🎯 优先级

我们特别欢迎以下方面的贡献：

1. **性能优化**
   - 推理速度提升
   - 显存优化
   - 训练效率改进

2. **代码质量**
   - 重构混乱的代码
   - 添加错误处理
   - 改进日志记录

3. **文档完善**
   - 添加使用示例
   - 改进中英文文档
   - 添加FAQ

4. **新功能**
   - 支持新的模型
   - 添加新的评估指标
   - 改进数据处理流程

## ❓ 问题咨询

如果你有任何问题：
- 优先查看 [README.md](README.md) 和现有Issues
- 在Issues中提问
- 参与Discussions讨论

## 📜 许可证

提交代码即表示你同意将贡献的代码以MIT许可证发布。

---

再次感谢你的贡献！🎉

