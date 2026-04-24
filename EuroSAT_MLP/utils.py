
import numpy as np
import matplotlib.pyplot as plt
import pickle
import csv
import sys
import os

try:
    import cupy as cp
except Exception as e:
    raise RuntimeError(
        "未检测到可用的 CuPy/CUDA 环境。当前项目要求使用 GPU，不能回退到 CPU。\n"
        "请先安装 NVIDIA CUDA Toolkit 12.x，并重新安装匹配的 cupy-cuda12x。"
    ) from e

xp = cp
print("Using GPU mode (CuPy)")


def set_gpu_device(device_id=0):
    cp.cuda.Device(device_id).use()
    print(f"✓ GPU device {device_id}: {cp.cuda.runtime.getDeviceProperties(device_id)['name'].decode()}")

def to_device(x):
    return cp.asarray(x)


def to_cpu(x):
    if isinstance(x, cp.ndarray):
        return cp.asnumpy(x)
    return x

# 激活函数
class ReLU:
    def forward(self, x):
        self.x = x
        return xp.maximum(0, x)
    def backward(self, grad):
        return grad * (self.x > 0).astype(xp.float32)

class Sigmoid:
    def forward(self, x):
        self.out = 1 / (1 + xp.exp(-x))
        return self.out
    def backward(self, grad):
        return grad * self.out * (1 - self.out)

class Tanh:
    def forward(self, x):
        self.out = xp.tanh(x)
        return self.out
    def backward(self, grad):
        return grad * (1 - self.out**2)

def progress_iter(iterable, total=None, desc="Progress", width=30):
    if total is None:
        try:
            total = len(iterable)
        except TypeError:
            total = None

    if total is None or total <= 0:
        for item in iterable:
            yield item
        return

    step = max(1, total // 100)
    for idx, item in enumerate(iterable, start=1):
        if idx == 1 or idx % step == 0 or idx == total:
            ratio = idx / total
            filled = int(width * ratio)
            bar = "#" * filled + "-" * (width - filled)
            sys.stdout.write(f"\r{desc} [{bar}] {idx}/{total} ({ratio*100:5.1f}%)")
            sys.stdout.flush()
            if idx == total:
                sys.stdout.write("\n")
        yield item

def softmax(x):
    ex = xp.exp(x - xp.max(x, axis=1, keepdims=True))
    return ex / xp.sum(ex, axis=1, keepdims=True)

# 损失函数
def cross_entropy_loss(pred, label, reg_lambda, params):
    n = pred.shape[0]
    log_likelihood = -xp.log(pred[xp.arange(n), label] + 1e-8)
    loss = xp.sum(log_likelihood) / n
    reg = 0.0
    for w in [params['W1'], params['W2'], params['W3']]:
        reg += xp.sum(w**2)
    loss += 0.5 * reg_lambda * reg / n
    return float(to_cpu(loss))

# SGD + 学习率衰减
class SGD:
    def __init__(self, lr, decay_rate=0.95, decay_step=10):
        self.lr = lr
        self.decay_rate = decay_rate
        self.decay_step = decay_step
    def step(self, params, grads, epoch):
        if epoch % self.decay_step == 0 and epoch > 0:
            self.lr *= self.decay_rate
        for k in params:
            params[k] -= self.lr * grads[k]

# 指标
def accuracy(pred, label):
    pred_label = xp.argmax(pred, axis=1)
    return float(to_cpu(xp.mean(pred_label == label)))

def confusion_matrix(y_true, y_pred, num_classes):
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm

# 保存/加载模型
def save_model(params, path="checkpoints/best_model.pkl"):
    cpu_params = {k: to_cpu(v) for k, v in params.items()}
    with open(path, 'wb') as f:
        pickle.dump(cpu_params, f)

def load_model(path="checkpoints/best_model.pkl"):
    with open(path, 'rb') as f:
        cpu_params = pickle.load(f)
    return {k: to_device(v) for k, v in cpu_params.items()}

# 可视化
def plot_curves(train_loss, val_loss, train_acc, val_acc):
    plt.figure(figsize=(12,4))
    plt.subplot(1,2,1)
    plt.plot(train_loss, label='train loss')
    plt.plot(val_loss, label='val loss')
    plt.legend()
    plt.subplot(1,2,2)
    plt.plot(train_acc, label='train acc')
    plt.plot(val_acc, label='val acc')
    plt.legend()
    plt.savefig("results/curves.png")
    plt.close()

def plot_weights(W, img_size=64, channel=3):
    W = to_cpu(W)
    num_hidden = W.shape[1]
    dim = img_size * img_size * channel
    W = W[:dim, :].T
    W = W.reshape(num_hidden, img_size, img_size, channel)
    plt.figure(figsize=(10,10))
    for i in range(min(25, num_hidden)):
        plt.subplot(5,5,i+1)
        img = (W[i] - W[i].min()) / (W[i].max() - W[i].min() + 1e-8)
        plt.imshow(img)
        plt.axis('off')
    plt.savefig("results/weights.png")
    plt.close()

def plot_confusion_matrix(cm, classes):
    plt.figure(figsize=(10,10))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.colorbar()
    plt.xticks(range(len(classes)), classes, rotation=90)
    plt.yticks(range(len(classes)), classes)
    plt.savefig("results/cm.png")
    plt.close()

def save_search_results(rows, path="results/search_results.csv"):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["lr", "hidden_dim", "reg_lambda", "activation", "best_val_acc"],
        )
        writer.writeheader()
        writer.writerows(rows)


def save_error_cases(x_flat, y_true, y_pred, classes, path="results/error_cases.png", max_cases=12):
    y_true = to_cpu(y_true)
    y_pred = to_cpu(y_pred)
    x_flat = to_cpu(x_flat)

    error_idx = np.where(y_true != y_pred)[0]
    if len(error_idx) == 0:
        print("未发现错例，跳过 error_cases 可视化。")
        return

    k = min(max_cases, len(error_idx))
    chosen = error_idx[:k]
    dim = x_flat.shape[1]
    img_size = int(np.sqrt(dim / 3))
    if img_size * img_size * 3 != dim:
        raise ValueError(f"无法从展平特征维度恢复图像尺寸: dim={dim}")

    cols = 4
    rows = int(np.ceil(k / cols))
    plt.figure(figsize=(4 * cols, 3.4 * rows))
    for i, idx in enumerate(chosen):
        plt.subplot(rows, cols, i + 1)
        img = x_flat[idx].reshape(img_size, img_size, 3)
        img = np.clip(img, 0.0, 1.0)
        plt.imshow(img)
        t = classes[int(y_true[idx])]
        p = classes[int(y_pred[idx])]
        plt.title(f"T:{t}\nP:{p}", fontsize=9)
        plt.axis('off')
    plt.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, dpi=180)
    plt.close()


def save_error_cases_csv(y_true, y_pred, classes, path="results/error_cases.csv"):
    y_true = to_cpu(y_true)
    y_pred = to_cpu(y_pred)
    error_idx = np.where(y_true != y_pred)[0]

    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["index", "true_label", "pred_label"],
        )
        writer.writeheader()
        for idx in error_idx:
            writer.writerow(
                {
                    "index": int(idx),
                    "true_label": classes[int(y_true[idx])],
                    "pred_label": classes[int(y_pred[idx])],
                }
            )