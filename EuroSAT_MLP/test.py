from utils import (
    load_model,
    accuracy,
    confusion_matrix,
    plot_weights,
    plot_confusion_matrix,
    save_error_cases,
    save_error_cases_csv,
    xp,
    to_cpu,
)

def test(model, x_test, y_test, classes, model_path="checkpoints/best_model.pkl"):
    model.params = load_model(model_path)
    pred = model.forward(x_test)
    acc = accuracy(pred, y_test)
    print(f"Test accuracy: {acc:.4f}")

    y_pred = xp.argmax(pred, axis=1)
    y_test_cpu = to_cpu(y_test)
    y_pred_cpu = to_cpu(y_pred)
    cm = confusion_matrix(y_test_cpu, y_pred_cpu, len(classes))
    print("Confusion Matrix (rows=true, cols=pred):")
    header = " " * 16 + " ".join([f"{c[:12]:>12}" for c in classes])
    print(header)
    for i, row in enumerate(cm):
        print(f"{classes[i][:14]:>14}  " + " ".join([f"{v:12d}" for v in row]))

    plot_confusion_matrix(cm, classes)
    plot_weights(model.params['W1'])

    # 错例分析
    error_idx = (y_pred_cpu != y_test_cpu).nonzero()[0]
    print(f"错误样本数: {len(error_idx)}")
    if len(error_idx) > 0:
        print("前5个错误样本真实标签：", [classes[i] for i in y_test_cpu[error_idx[:5]]])
        print("前5个错误样本预测标签：", [classes[i] for i in y_pred_cpu[error_idx[:5]]])
        save_error_cases(x_test, y_test_cpu, y_pred_cpu, classes)
        save_error_cases_csv(y_test_cpu, y_pred_cpu, classes)
        print("错例可视化已保存: results/error_cases.png")
        print("错例清单已保存: results/error_cases.csv")