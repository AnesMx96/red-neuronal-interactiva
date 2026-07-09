# Red Neuronal Interactiva - Reconocimiento de Digitos

**Autor:** Anes Morjane  
**Version:** 4.3

Red neuronal construida desde cero (sin TensorFlow ni PyTorch) que reconoce digitos escritos a mano con una interfaz grafica interactiva que muestra todos los pasos matematicos.

## Caracteristicas

- **Entrenada desde cero** con NumPy puro
- **Interfaz grafica interactiva** con tkinter
- **Visualizacion paso a paso** de todas las operaciones matematicas
- **Accuracy ~98%** en el dataset MNIST
- Arquitectura: 784 → 256 → 128 → 10 neuronas

## Como ejecutar (Windows)

### 1. Instalar Python
Descarga Python 3.10+ desde [python.org](https://python.org) y marca **"Add Python to PATH"**.

### 2. Instalar dependencias
```bash
pip install -r requirements.txt
```

### 3. Ejecutar
```bash
python dibujar_numero.py
```

### Paso rapido (una sola linea)
```bash
pip install numpy matplotlib scikit-learn && python dibujar_numero.py
```

## Uso

1. **Dibuja** un digito (0-9) en el canvas con el mouse
2. Presiona **PREDECIR** para ver que digito detecta la red
3. Presiona **SIGUIENTE** para ver cada paso matematico:
   - Forward propagation (3 capas)
   - Loss (Cross-Entropy)
   - Backward propagation (3 capas)
   - Actualizacion de pesos
   - Descenso de gradiente
4. Presiona **LIMPIAR** para dibujar otro numero

## Que muestra cada paso

| Paso | Descripcion |
|------|-------------|
| Forward | Z = A·W + b → ReLU/Softmax con valores numericos |
| Loss | Loss = -Σ Y·log(P) calculado para cada digito |
| Backward | delta = A - Y y gradientes dW, db |
| Update | W_new = W_old - α·dW con dimensiones de cada capa |
| Gradiente | Curva de loss con punto minimo y direccion de descenso |

## Archivos

| Archivo | Descripcion |
|---------|-------------|
| `dibujar_numero.py` | App principal con GUI interactiva y entrenamiento |
| `reconocer_digitos.py` | Script standalone de entrenamiento MNIST |
| `paso1_neurona.py` a `paso7_visualizacion.py` | Guia paso a paso de construccion de la red |
| `output/` | Graficos generados durante el entrenamiento |

## Requisitos

- Python 3.10+
- numpy
- matplotlib
- scikit-learn

## Licencia

Proyecto educativo de uso libre.
