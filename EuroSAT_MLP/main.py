import os
os.makedirs("checkpoints", exist_ok=True)
os.makedirs("results", exist_ok=True)
import numpy as np

from data import EuroSATData
from model import MLP
from train import train
from test import test
# 导入网格搜索
from grid_search import grid_search
from utils import set_gpu_device, to_device

if __name__ == "__main__":
    set_gpu_device(0)

    img_size = 64
    data = EuroSATData(data_dir="EuroSAT_RGB", img_size=img_size)
    x_train, y_train, x_val, y_val, x_test, y_test = data.get_split()

    x_train = to_device(x_train)
    y_train = to_device(y_train.astype(np.int64))
    x_val = to_device(x_val)
    y_val = to_device(y_val.astype(np.int64))
    x_test = to_device(x_test)
    y_test = to_device(y_test.astype(np.int64))

    input_dim = x_train.shape[1]
    num_classes = data.num_classes

    # ================== 直接运行网格搜索 ==================
    print("开始超参数网格搜索...")
    best_cfg, best_acc = grid_search(x_train, y_train, x_val, y_val, input_dim, num_classes)

    # ================== 用最佳参数训练最终模型 ==================
    print("\n使用最佳参数训练最终模型...")
    model = MLP(
        input_dim=input_dim,
        hidden_dim=best_cfg["hidden_dim"],
        num_classes=num_classes,
        activation=best_cfg["activation"]
    )

    train(
        model, x_train, y_train, x_val, y_val,
        lr=best_cfg["lr"],
        reg_lambda=best_cfg["reg_lambda"],
        epochs=50,
        batch_size=128
    )

    # ================== 测试 ==================
    test(model, x_test, y_test, data.classes)