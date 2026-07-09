"""
RECONOCIMIENTO DE DIGITOS (MNIST)
====================================
Red neuronal que reconoce numeros del 0 al 9 escritos a mano.

Adaptamos nuestra red del paso 6 para:
  - 784 entradas (imagen 28x28 pixeles aplanada)
  - 10 salidas (una por cada digito: 0,1,2,...,9)
  - Activacion SOFTMAX en la salida (probabilidades)
"""

import numpy as np
import matplotlib.pyplot as plt


class RedNeuronal:

    def __init__(self, capas):
        self.capas = capas
        self.pesos = []
        self.sesgos = []
        for i in range(len(capas) - 1):
            W = np.random.randn(capas[i], capas[i+1]) * np.sqrt(2.0 / capas[i])
            b = np.zeros((1, capas[i+1]))
            self.pesos.append(W)
            self.sesgos.append(b)

    def relu(self, z):
        return np.maximum(0, z)

    def relu_derivada(self, a):
        return (a > 0).astype(float)

    def softmax(self, z):
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def forward(self, X):
        self.cache = {"A0": X}
        A = X
        for i in range(len(self.pesos)):
            Z = A @ self.pesos[i] + self.sesgos[i]
            self.cache[f"Z{i+1}"] = Z
            # Softmax solo en la ultima capa
            if i == len(self.pesos) - 1:
                A = self.softmax(Z)
            else:
                A = self.relu(Z)
            self.cache[f"A{i+1}"] = A
        return A

    def backward(self, Y):
        m = Y.shape[0]
        gradientes = {}
        A_final = self.cache[f"A{len(self.capas)-1}"]
        delta = A_final - Y  # Softmax + cross-entropy -> delta simple

        for i in range(len(self.pesos) - 1, -1, -1):
            A_anterior = self.cache[f"A{i}"]
            gradientes[f"dW{i}"] = A_anterior.T @ delta / m
            gradientes[f"db{i}"] = np.mean(delta, axis=0, keepdims=True)
            if i > 0:
                delta = (delta @ self.pesos[i].T) * self.relu_derivada(self.cache[f"A{i}"])
        return gradientes

    def actualizar(self, gradientes, lr):
        for i in range(len(self.pesos)):
            self.pesos[i] -= lr * gradientes[f"dW{i}"]
            self.sesgos[i] -= lr * gradientes[f"db{i}"]

    def fit(self, X, Y, epochs=20, lr=0.5, batch_size=128):
        """Entrenar con mini-batch gradient descent"""
        self.historial_loss = []
        self.historial_acc = []
        m = X.shape[0]

        for epoch in range(epochs):
            # Mezclar datos en cada epoch
            idx = np.random.permutation(m)
            X_shuffled = X[idx]
            Y_shuffled = Y[idx]

            epoch_loss = 0
            num_batches = 0

            for start in range(0, m, batch_size):
                end = start + batch_size
                X_batch = X_shuffled[start:end]
                Y_batch = Y_shuffled[start:end]

                A = self.forward(X_batch)

                # Cross-entropy loss
                epsilon = 1e-15
                loss = -np.mean(np.sum(Y_batch * np.log(np.clip(A, epsilon, 1-epsilon)), axis=1))
                epoch_loss += loss
                num_batches += 1

                grads = self.backward(Y_batch)
                self.actualizar(grads, lr)

            avg_loss = epoch_loss / num_batches
            self.historial_loss.append(avg_loss)

            # Accuracy en todo el set de entrenamiento (por batches para no quedarnos sin memoria)
            correct = 0
            for start in range(0, m, batch_size):
                end = min(start + batch_size, m)
                preds = np.argmax(self.forward(X_shuffled[start:end]), axis=1)
                targets = np.argmax(Y_shuffled[start:end], axis=1)
                correct += np.sum(preds == targets)
            acc = correct / m * 100
            self.historial_acc.append(acc)

            print(f"  Epoch {epoch+1:2d}/{epochs} | Loss: {avg_loss:.4f} | Accuracy: {acc:.1f}%")

    def predecir(self, X):
        probs = self.forward(X)
        return np.argmax(probs, axis=1)

    def predecir_probabilidades(self, X):
        return self.forward(X)


# ============================================================
# CARGAR DATOS MNIST
# ============================================================
print("=" * 55)
print(" CARGANDO DATOS MNIST (numeros escritos a mano)")
print("=" * 55)

from sklearn.datasets import fetch_openml
mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='auto')

X_all = mnist.data.astype(np.float64) / 255.0  # Normalizar 0-1
Y_all = mnist.target.astype(int)

# One-hot encoding: digito 3 -> [0,0,0,1,0,0,0,0,0,0]
num_clases = 10
Y_onehot = np.zeros((len(Y_all), num_clases))
for i, y in enumerate(Y_all):
    Y_onehot[i, y] = 1

# Dividir en entrenamiento y test
X_train, X_test = X_all[:60000], X_all[60000:]
Y_train, Y_test = Y_onehot[:60000], Y_onehot[60000:]
Y_test_classes = Y_all[60000:]

print(f"  Datos de entrenamiento: {X_train.shape[0]} imagenes")
print(f"  Datos de test: {X_test.shape[0]} imagenes")
print(f"  Tamano de cada imagen: 28x28 = {X_train.shape[1]} pixeles")
print(f"  Clases: digitos del 0 al 9\n")

# Mostrar ejemplos
print("Ejemplos de digitos:")
fig, axes = plt.subplots(2, 5, figsize=(12, 5))
fig.patch.set_facecolor("#fafafa")
fig.suptitle("Ejemplos de digitos del dataset MNIST", fontsize=14, fontweight="bold")
for i, ax in enumerate(axes.flatten()):
    idx = np.random.randint(len(X_train))
    ax.imshow(X_train[idx].reshape(28, 28), cmap="gray")
    ax.set_title(f"Digito: {np.argmax(Y_train[idx])}", fontsize=11)
    ax.axis("off")
plt.tight_layout()
plt.savefig("C:/Users/kacem/neural_network_project/output/ejemplos_mnist.png", dpi=150, bbox_inches="tight")
plt.show()
print("  Guardado: output/ejemplos_mnist.png")


# ============================================================
# CREAR Y ENTRENAR LA RED
# ============================================================
print("\n" + "=" * 55)
print(" ENTRENANDO LA RED NEURONAL")
print("=" * 55)
print()
print("  Arquitectura: 784 -> 128 -> 64 -> 10")
print("  (pixeles) -> (oculta) -> (oculta) -> (digitos)")
print("  Activacion: ReLU (ocultas) + Softmax (salida)")
print()

red = RedNeuronal([784, 128, 64, 10])

# Resumen
total = sum(w.size + b.size for w, b in zip(red.pesos, red.sesgos))
print(f"  Total parametros: {total:,}")
print(f"  ({784}*128 + 128) + (128*64 + 64) + (64*10 + 10)")
print(f"  = {784*128+128:,} + {128*64+64:,} + {64*10+10:,} = {total:,}\n")

print("Entrenando (esto tarda ~1-2 minutos)...\n")
red.fit(X_train, Y_train, epochs=15, lr=0.3, batch_size=128)


# ============================================================
# EVALUAR
# ============================================================
print("\n" + "=" * 55)
print(" EVALUACION EN DATOS DE TEST")
print("=" * 55)

preds = red.predecir(X_test)
acc = np.mean(preds == Y_test_classes) * 100
print(f"\n  Accuracy en test: {acc:.1f}%")
print(f"  ({int(acc * len(X_test) / 100)}/{len(X_test)} correctamente clasificados)")


# ============================================================
# VISUALIZACIONES
# ============================================================
print("\n" + "=" * 55)
print(" GENERANDO VISUALIZACIONES")
print("=" * 55)

# 1. Curvas de entrenamiento
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.patch.set_facecolor("#fafafa")
axes[0].plot(red.historial_loss, color="#e74c3c", lw=2, marker="o", markersize=3)
axes[0].set_title("Loss durante Entrenamiento", fontweight="bold")
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Cross-Entropy Loss")
axes[0].grid(True, alpha=0.3)
axes[1].plot(red.historial_acc, color="#2ecc71", lw=2, marker="o", markersize=3)
axes[1].set_title("Accuracy durante Entrenamiento", fontweight="bold")
axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy (%)")
axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("C:/Users/kacem/neural_network_project/output/mnist_entrenamiento.png", dpi=150, bbox_inches="tight")
print("  Guardado: output/mnist_entrenamiento.png")
plt.show()

# 2. Predicciones vs reales
fig, axes = plt.subplots(3, 5, figsize=(14, 9))
fig.patch.set_facecolor("#fafafa")
fig.suptitle("Predicciones de la Red Neuronal", fontsize=16, fontweight="bold")
for i, ax in enumerate(axes.flatten()):
    idx = np.random.randint(len(X_test))
    ax.imshow(X_test[idx].reshape(28, 28), cmap="gray")
    probs = red.predecir_probabilidades(X_test[idx:idx+1])[0]
    pred = np.argmax(probs)
    real = Y_test_classes[idx]
    color = "green" if pred == real else "red"
    ax.set_title(f"Real: {real} | Pred: {pred}\nConf: {probs[pred]*100:.0f}%",
                fontsize=10, color=color, fontweight="bold")
    ax.axis("off")
plt.tight_layout()
plt.savefig("C:/Users/kacem/neural_network_project/output/mnist_predicciones.png", dpi=150, bbox_inches="tight")
print("  Guardado: output/mnist_predicciones.png")
plt.show()

# 3. Matriz de confusion
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
cm = confusion_matrix(Y_test_classes, preds)
fig, ax = plt.subplots(figsize=(10, 10))
fig.patch.set_facecolor("#fafafa")
disp = ConfusionMatrixDisplay(cm, display_labels=range(10))
disp.plot(ax=ax, cmap="Blues", values_format="d")
ax.set_title("Matriz de Confusion", fontsize=16, fontweight="bold")
plt.tight_layout()
plt.savefig("C:/Users/kacem/neural_network_project/output/mnist_confusion.png", dpi=150, bbox_inches="tight")
print("  Guardado: output/mnist_confusion.png")
plt.show()

# 4. Ejemplos erroneos
errores = np.where(preds != Y_test_classes)[0]
if len(errores) > 0:
    fig, axes = plt.subplots(2, 5, figsize=(14, 6))
    fig.patch.set_facecolor("#fafafa")
    fig.suptitle("Ejemplos que la red SE equivoco", fontsize=14, fontweight="bold", color="red")
    for i, ax in enumerate(axes.flatten()):
        if i < len(errores):
            idx = errores[i]
            ax.imshow(X_test[idx].reshape(28, 28), cmap="gray")
            probs = red.predecir_probabilidades(X_test[idx:idx+1])[0]
            pred = np.argmax(probs)
            real = Y_test_classes[idx]
            ax.set_title(f"Real: {real} | Pred: {pred}", fontsize=11, color="red")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig("C:/Users/kacem/neural_network_project/output/mnist_errores.png", dpi=150, bbox_inches="tight")
    print("  Guardado: output/mnist_errores.png")
    plt.show()

print("\n¡Listo! Todas las graficas estan en output/")
