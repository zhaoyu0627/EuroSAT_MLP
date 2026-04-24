from utils import ReLU, Sigmoid, Tanh, softmax, xp

class MLP:
    def __init__(self, input_dim, hidden_dim, num_classes, activation="relu"):
        # 初始化参数
        self.params = {}
        self.params['W1'] = xp.random.randn(input_dim, hidden_dim) * xp.sqrt(2.0/input_dim)
        self.params['b1'] = xp.zeros((1, hidden_dim), dtype=xp.float32)
        self.params['W2'] = xp.random.randn(hidden_dim, hidden_dim) * xp.sqrt(2.0/hidden_dim)
        self.params['b2'] = xp.zeros((1, hidden_dim), dtype=xp.float32)
        self.params['W3'] = xp.random.randn(hidden_dim, num_classes) * xp.sqrt(2.0/hidden_dim)
        self.params['b3'] = xp.zeros((1, num_classes), dtype=xp.float32)

        # 激活
        if activation == "relu":
            self.act1 = ReLU()
            self.act2 = ReLU()
        elif activation == "sigmoid":
            self.act1 = Sigmoid()
            self.act2 = Sigmoid()
        elif activation == "tanh":
            self.act1 = Tanh()
            self.act2 = Tanh()
        else:
            raise ValueError(f"不支持的激活函数: {activation}，可选: relu/sigmoid/tanh")

    def forward(self, x):
        W1, b1 = self.params['W1'], self.params['b1']
        W2, b2 = self.params['W2'], self.params['b2']
        W3, b3 = self.params['W3'], self.params['b3']

        self.x = x
        self.z1 = x @ W1 + b1
        self.h1 = self.act1.forward(self.z1)
        self.z2 = self.h1 @ W2 + b2
        self.h2 = self.act2.forward(self.z2)
        self.z3 = self.h2 @ W3 + b3
        self.out = softmax(self.z3)
        return self.out

    def backward(self, pred, label, reg_lambda):
        grads = {}
        n = pred.shape[0]
        W1, W2, W3 = self.params['W1'], self.params['W2'], self.params['W3']

        # 输出层梯度
        delta3 = pred.copy()
        delta3[xp.arange(n), label] -= 1
        delta3 /= n

        grads['W3'] = self.h2.T @ delta3 + reg_lambda * W3 / n
        grads['b3'] = xp.sum(delta3, axis=0, keepdims=True)

        # 第二层
        delta2 = delta3 @ W3.T * self.act2.backward(xp.ones_like(self.z2))
        grads['W2'] = self.h1.T @ delta2 + reg_lambda * W2 / n
        grads['b2'] = xp.sum(delta2, axis=0, keepdims=True)

        # 第一层
        delta1 = delta2 @ W2.T * self.act1.backward(xp.ones_like(self.z1))
        grads['W1'] = self.x.T @ delta1 + reg_lambda * W1 / n
        grads['b1'] = xp.sum(delta1, axis=0, keepdims=True)

        return grads