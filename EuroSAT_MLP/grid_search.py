import numpy as np
import os
from data import EuroSATData
from model import MLP
from utils import save_model, cross_entropy_loss, accuracy, SGD, save_search_results, progress_iter, xp

def grid_search(x_train, y_train, x_val, y_val, input_dim, num_classes):
    # 网格搜索参数空间（可自己改）
    lr_list = [1e-4, 5e-4, 1e-3, 5e-3]
    hidden_dim_list = [128, 256, 512]
    reg_lambda_list = [1e-5, 1e-4, 1e-3]
    activation_list = ["relu", "sigmoid", "tanh"]
    epochs = 30
    batch_size = 128

    best_overall_acc = 0
    best_params = None
    best_config = None
    search_rows = []

    # 遍历所有组合
    configs = [
        (lr, hidden_dim, reg_lambda, act)
        for lr in lr_list
        for hidden_dim in hidden_dim_list
        for reg_lambda in reg_lambda_list
        for act in activation_list
    ]

    for lr, hidden_dim, reg_lambda, act in progress_iter(configs, total=len(configs), desc="Grid Search"):
                    print(f"\n==================== Testing config ====================")
                    print(f"lr={lr}, hidden={hidden_dim}, reg={reg_lambda}, act={act}")

                    # 初始化模型
                    model = MLP(input_dim, hidden_dim, num_classes, act)
                    opt = SGD(lr, decay_rate=0.95, decay_step=10)
                    best_val_acc = 0

                    for epoch in range(epochs):
                        # 打乱数据
                        idx = xp.random.permutation(x_train.shape[0])
                        x_train_shuffle = x_train[idx]
                        y_train_shuffle = y_train[idx]

                        total_loss = 0
                        total_acc = 0
                        batches = x_train.shape[0] // batch_size

                        for i in range(batches):
                            x = x_train_shuffle[i*batch_size : (i+1)*batch_size]
                            y = y_train_shuffle[i*batch_size : (i+1)*batch_size]
                            pred = model.forward(x)
                            loss = cross_entropy_loss(pred, y, reg_lambda, model.params)
                            acc = accuracy(pred, y)
                            grads = model.backward(pred, y, reg_lambda)
                            opt.step(model.params, grads, epoch)
                            total_loss += loss
                            total_acc += acc

                        train_loss = total_loss / batches
                        train_acc = total_acc / batches

                        # 验证
                        val_pred = model.forward(x_val)
                        val_loss = cross_entropy_loss(val_pred, y_val, reg_lambda, model.params)
                        val_acc = accuracy(val_pred, y_val)

                        # 保存当前组合最优
                        if val_acc > best_val_acc:
                            best_val_acc = val_acc

                    # 记录全局最优
                    if best_val_acc > best_overall_acc:
                        best_overall_acc = best_val_acc
                        best_params = model.params
                        best_config = {
                            "lr": lr,
                            "hidden_dim": hidden_dim,
                            "reg_lambda": reg_lambda,
                            "activation": act
                        }
                        # 保存全局最优模型
                        save_model(best_params, path="checkpoints/best_grid_model.pkl")

                    print(f"当前组合最佳 val_acc: {best_val_acc:.4f}")
                    print(f"全局最佳 val_acc: {best_overall_acc:.4f}")
                    print(f"最佳配置: {best_config}")
                    search_rows.append({
                        "lr": lr,
                        "hidden_dim": hidden_dim,
                        "reg_lambda": reg_lambda,
                        "activation": act,
                        "best_val_acc": float(best_val_acc),
                    })

    # 最终输出
    save_search_results(search_rows)
    print("\n==================== Grid Search Final Result ====================")
    print(f"最佳验证精度: {best_overall_acc:.4f}")
    print(f"最佳超参数: {best_config}")
    print("最优权重已保存到 checkpoints/best_grid_model.pkl")
    print("所有超参数组合结果已保存到 results/search_results.csv")

    return best_config, best_overall_acc