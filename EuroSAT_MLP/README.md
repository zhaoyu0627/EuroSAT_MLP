# EuroSAT MLP 三层神经网络分类器

纯 NumPy/CuPy 实现的三层 MLP（无深度学习框架），用于 EuroSAT RGB 十分类任务。

## 1. 环境依赖

- Python 3.14
- numpy
- pillow
- matplotlib
- scikit-learn
- cupy-cuda12x

直接安装核心依赖：

```powershell
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn numpy pillow matplotlib scikit-learn cupy-cuda12x
```

## 2. 训练与测试运行

推荐使用脚本（自动处理中文路径下 NVRTC 兼容问题）：

```powershell
powershell -ExecutionPolicy Bypass -File run_gpu.ps1 -RunMain
```

脚本会自动完成：

- `subst X:` 映射英文路径
- 激活 `.venv`
- 注入 CUDA 运行时 PATH
- 运行 CuPy/GPU 自检
- 执行 `main.py`（包含网格搜索 + 最终训练 + 测试）

## 3. 结果输出

- `checkpoints/best_grid_model.pkl`：网格搜索最优模型
- `checkpoints/best_model.pkl`：最终训练最优模型
- `results/curves.png`：训练/验证 Loss 曲线 + 训练/验证 Accuracy 曲线
- `results/weights.png`：第一层权重可视化
- `results/cm.png`：测试集混淆矩阵
- `results/error_cases.png`：错例图像可视化
- `results/error_cases.csv`：错例清单（索引、真实标签、预测标签）
- `results/search_results.csv`：全部网格搜索组合结果
