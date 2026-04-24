from utils import cross_entropy_loss, accuracy, save_model, plot_curves, progress_iter, xp

def train(model, x_train, y_train, x_val, y_val,
          lr=1e-3, reg_lambda=1e-4, epochs=50, batch_size=128,
          decay_rate=0.95, decay_step=10):

    from utils import SGD
    opt = SGD(lr, decay_rate, decay_step)
    best_acc = 0
    train_loss_hist, val_loss_hist = [], []
    train_acc_hist, val_acc_hist = [], []

    num_train = x_train.shape[0]

    for epoch in range(epochs):
        # shuffle
        idx = xp.random.permutation(num_train)
        x_train = x_train[idx]
        y_train = y_train[idx]

        loss_total = 0.0
        acc_total = 0.0
        batches = num_train // batch_size

        for i in progress_iter(range(batches), total=batches, desc=f"Epoch {epoch+1}/{epochs}"):
            x = x_train[i*batch_size : (i+1)*batch_size]
            y = y_train[i*batch_size : (i+1)*batch_size]
            pred = model.forward(x)
            loss = cross_entropy_loss(pred, y, reg_lambda, model.params)
            acc = accuracy(pred, y)
            grads = model.backward(pred, y, reg_lambda)
            opt.step(model.params, grads, epoch)
            loss_total += loss
            acc_total += acc

        train_loss = loss_total / batches
        train_acc = acc_total / batches
        val_pred = model.forward(x_val)
        val_loss = cross_entropy_loss(val_pred, y_val, reg_lambda, model.params)
        val_acc = accuracy(val_pred, y_val)

        train_loss_hist.append(train_loss)
        val_loss_hist.append(val_loss)
        train_acc_hist.append(train_acc)
        val_acc_hist.append(val_acc)

        print(f"Epoch {epoch:2d} | lr={opt.lr:.5f} | train_loss={train_loss:.4f} train_acc={train_acc:.4f} | val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            save_model(model.params)
            print("→ Best model saved!")

    plot_curves(train_loss_hist, val_loss_hist, train_acc_hist, val_acc_hist)
    print(f"Best val acc: {best_acc:.4f}")