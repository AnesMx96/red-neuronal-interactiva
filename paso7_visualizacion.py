"""
PASO 7: VISUALIZACION COMPLETA (para el proyecto)
====================================================
Genera todas las graficas necesarias para presentar
el proyecto de red neuronal.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap

# Reusamos la red del paso 6
import sys
sys.path.insert(0, ".")
from paso6_red_completa import RedNeuronal

import os
os.makedirs("output", exist_ok=True)


def graficar_arquitectura(red):
    """Diagrama visual de la red: neuronas como circulos, conexiones como lineas"""
    fig, ax = plt.subplots(figsize=(12, 7))
    fig.patch.set_facecolor("#fafafa")
    ax.set_facecolor("#fafafa")

    capas = red.capas
    num = len(capas)
    max_n = max(capas)

    # Posiciones X de cada capa
    xs = [i * 4 for i in range(num)]

    # Colores
    colores = {"entrada": "#3498db", "oculta": "#e74c3c", "salida": "#2ecc71"}

    # Dibujar conexiones (lineas entre neuronas)
    for i in range(num - 1):
        n1, n2 = capas[i], capas[i+1]
        for j in range(n1):
            y1 = (j - n1/2 + 0.5) * (6 / max(max_n, 1))
            for k in range(n2):
                y2 = (k - n2/2 + 0.5) * (6 / max(max_n, 1))
                peso = red.pesos[i][j, k]
                color = "#2ecc71" if peso > 0 else "#e74c3c"
                grosor = min(abs(peso) * 2, 3)
                ax.plot([xs[i], xs[i+1]], [y1, y2], color=color,
                        linewidth=grosor, alpha=0.4, zorder=1)

    # Dibujar neuronas
    for i in range(num):
        n = capas[i]
        for j in range(n):
            y = (j - n/2 + 0.5) * (6 / max(max_n, 1))
            if i == 0:
                color = colores["entrada"]
            elif i == num - 1:
                color = colores["salida"]
            else:
                color = colores["oculta"]
            circulo = plt.Circle((xs[i], y), 0.35, color=color, ec="white", lw=2, zorder=5)
            ax.add_patch(circulo)
            ax.text(xs[i], y, f"n{j+1}", ha="center", va="center",
                    fontsize=7, color="white", fontweight="bold", zorder=6)

    # Etiquetas de cada capa
    nombres = ["Entrada"] + [f"Oculta {i}" for i in range(1, num-1)] + ["Salida"]
    for i in range(num):
        ax.text(xs[i], -max_n*0.5 - 1.2, f"{nombres[i]}\n({capas[i]} n.)",
                ha="center", fontsize=10, fontweight="bold",
                color=list(colores.values())[min(i, 2)])

    # Leyenda
    legend = [
        mpatches.Patch(color=colores["entrada"], label="Entrada"),
        mpatches.Patch(color=colores["oculta"], label="Oculta"),
        mpatches.Patch(color=colores["salida"], label="Salida"),
        plt.Line2D([0],[0], color="#2ecc71", lw=2, label="Peso +"),
        plt.Line2D([0],[0], color="#e74c3c", lw=2, label="Peso -"),
    ]
    ax.legend(handles=legend, loc="upper right", fontsize=9)

    ax.set_xlim(-2, xs[-1]+2)
    ax.set_ylim(-max_n*0.5-3, max_n*0.5+3)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Arquitectura de la Red Neuronal", fontsize=16, fontweight="bold")
    plt.savefig("output/1_arquitectura.png", dpi=150, bbox_inches="tight", facecolor="#fafafa")
    print("  Guardado: output/1_arquitectura.png")
    plt.show()


def graficar_entrenamiento(red):
    """Curvas de loss y accuracy"""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor("#fafafa")

    axes[0].plot(red.historial_loss, color="#e74c3c", lw=2)
    axes[0].set_title("Loss (Error) durante Entrenamiento", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)

    # Accuracy aproximado
    acc = []
    for i, loss in enumerate(red.historial_loss):
        acc.append(max(0, (1 - loss) * 100))
    axes[1].plot(acc, color="#2ecc71", lw=2)
    axes[1].set_title("Accuracy durante Entrenamiento", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("output/2_entrenamiento.png", dpi=150, bbox_inches="tight", facecolor="#fafafa")
    print("  Guardado: output/2_entrenamiento.png")
    plt.show()


def graficar_frontera(red, X, Y):
    """Como la red divide el espacio de decision"""
    fig, ax = plt.subplots(figsize=(8, 8))
    fig.patch.set_facecolor("#fafafa")
    ax.set_facecolor("#fafafa")

    xx, yy = np.meshgrid(np.linspace(-0.5, 1.5, 200), np.linspace(-0.5, 1.5, 200))
    grid = np.c_[xx.ravel(), yy.ravel()]
    Z = red.forward(grid).reshape(xx.shape)

    ax.contourf(xx, yy, Z, levels=50, cmap="RdYlGn", alpha=0.6)
    ax.contour(xx, yy, Z, levels=[0.5], colors="black", linewidths=2)

    Y_flat = Y.flatten()
    for i in range(len(X)):
        color = "#2ecc71" if Y_flat[i] == 1 else "#3498db"
        marker = "o" if Y_flat[i] == 1 else "s"
        ax.scatter(X[i,0], X[i,1], c=color, marker=marker, s=200,
                   edgecolors="black", linewidths=2, zorder=5)
        ax.annotate(f"  {int(Y_flat[i])}", (X[i,0], X[i,1]),
                   fontsize=14, fontweight="bold", va="center")

    ax.set_title("Frontera de Decision (XOR)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")

    legend = [
        plt.Line2D([0],[0], marker="o", color="w", markerfacecolor="#2ecc71",
                   markersize=12, markeredgecolor="black", label="Clase 1"),
        plt.Line2D([0],[0], marker="s", color="w", markerfacecolor="#3498db",
                   markersize=12, markeredgecolor="black", label="Clase 0"),
    ]
    ax.legend(handles=legend, fontsize=11, loc="upper left")

    plt.tight_layout()
    plt.savefig("output/3_frontera.png", dpi=150, bbox_inches="tight", facecolor="#fafafa")
    print("  Guardado: output/3_frontera.png")
    plt.show()


def graficar_pesos(red):
    """Mapa de calor de los pesos"""
    num = len(red.pesos)
    fig, axes = plt.subplots(1, num, figsize=(5*num, 5))
    if num == 1: axes = [axes]
    fig.patch.set_facecolor("#fafafa")

    for i, ax in enumerate(axes):
        im = ax.imshow(red.pesos[i], cmap="RdBu_r", aspect="auto")
        ax.set_title(f"Pesos Capa {i+1}\n{red.pesos[i].shape}", fontweight="bold")
        ax.set_xlabel("Neurona destino")
        ax.set_ylabel("Neurona origen")
        plt.colorbar(im, ax=ax, fraction=0.046)

    plt.tight_layout()
    plt.savefig("output/4_pesos.png", dpi=150, bbox_inches="tight", facecolor="#fafafa")
    print("  Guardado: output/4_pesos.png")
    plt.show()


# ============================================================
# EJECUTAR TODO
# ============================================================
print("=" * 50)
print(" GENERANDO VISUALIZACIONES PARA EL PROYECTO")
print("=" * 50)

X = np.array([[0,0], [0,1], [1,0], [1,1]])
Y = np.array([[0],   [1],   [1],   [0]])

red = RedNeuronal([2, 4, 1])
red.fit(X, Y, epochs=5000, lr=5.0)

print("\nGenerando graficas...")
graficar_arquitectura(red)
graficar_entrenamiento(red)
graficar_frontera(red, X, Y)
graficar_pesos(red)

print("\n¡Listo! Todas las imagenes estan en la carpeta output/")
print("Puedes abrirlas con doble clic para tu presentacion.")
