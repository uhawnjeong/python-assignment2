import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

iris = load_iris()
X_raw = iris.data
y_raw = iris.target

idx_class0 = np.where(y_raw == 0)[0][:25]
idx_class1 = np.where(y_raw == 1)[0][:25]
selected_idx = np.concatenate([idx_class0, idx_class1])

x = X_raw[selected_idx, :2].T
y = y_raw[selected_idx].astype(float)

idx0 = np.where(y == 0)[0]
idx1 = np.where(y == 1)[0]

b = 0.0
w = np.ones((2, 1))

x_min, x_max = x[0].min() - 0.5, x[0].max() + 0.5
y_min, y_max = x[1].min() - 0.5, x[1].max() + 0.5
xin = np.linspace(x_min, x_max, 100)

plt.figure(figsize=(7, 5))
plt.plot(x[0, idx0], x[1, idx0], 'ro', linewidth=2, label='Setosa (0)')
plt.plot(x[0, idx1], x[1, idx1], 'bx', linewidth=2, label='Versicolor (1)')
yout_init = -(w[0, 0] / w[1, 0]) * xin - (b / w[1, 0])
plt.plot(xin, yout_init, 'g--', label='Initial Boundary')
plt.xlim([x_min, x_max])
plt.ylim([y_min, y_max])
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Sepal Width (cm)')
plt.title('Initial Decision Boundary (N=50)')
plt.legend()
plt.grid(True)
plt.show()

epoch = 30000
alpha = 0.1
MSE = np.zeros(epoch)
N = x.shape[1]

for i in range(epoch):
    u_w = np.zeros_like(w)
    u_b = 0.0
    Err = np.zeros(N)
    Yest = np.zeros(N)

    for kk in range(N):
        x_kk = x[:, kk:kk+1]
        lr = np.dot(w.T, x_kk)[0, 0] + b
        Yest[kk] = 1.0 / (1.0 + np.exp(-lr))
        Err[kk] = Yest[kk] - y[kk]

        u_w += Err[kk] * x_kk
        u_b += Err[kk]

    u_w /= N
    u_b /= N

    w = w - alpha * u_w
    b = b - alpha * u_b

    MSE[i] = np.mean(Err ** 2)

    if (i + 1) % 5000 == 0 or i == 0:
        predictions = (Yest >= 0.5).astype(float)
        accuracy = np.mean(predictions == y) * 100
        print(f"Epochs: {i+1:5d} | MSE: {MSE[i]:.6f} | Accuracy: {accuracy:.2f}%")

plt.figure(figsize=(7, 5))
plt.plot(MSE, linewidth=1.5)
plt.xlabel('Epochs')
plt.ylabel('Mean Square Error (MSE)')
plt.title('Training MSE Curve')
plt.grid(True)
plt.show()

print(f"\nMSE at epoch 5000: {MSE[4999]:.6f}")
print(f"Final Weights: w1 = {w[0, 0]:.4f}, w2 = {w[1, 0]:.4f}, b = {b:.4f}")

plt.figure(figsize=(7, 5))
plt.plot(x[0, idx0], x[1, idx0], 'ro', linewidth=2, label='Setosa (0)')
plt.plot(x[0, idx1], x[1, idx1], 'bx', linewidth=2, label='Versicolor (1)')
yout_final = -(w[0, 0] / w[1, 0]) * xin - (b / w[1, 0])
plt.plot(xin, yout_final, 'k-', linewidth=2, label='Trained Boundary')
plt.xlim([x_min, x_max])
plt.ylim([y_min, y_max])
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Sepal Width (cm)')
plt.title('Final Decision Boundary after Training (N=50)')
plt.legend()
plt.grid(True)
plt.show()