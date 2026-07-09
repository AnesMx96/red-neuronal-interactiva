"""
PASO 4: Funcion de LOSS (perdida)
===================================
La loss mide QUE TAN MAL esta la red.

Para clasificacion binaria usamos BINARY CROSS-ENTROPY:

  loss = -(y * log(pred) + (1-y) * log(1-pred))

Si y=1 y pred=0.9 -> loss pequena (bien)
Si y=1 y pred=0.1 -> loss grande (mal)
"""

import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

# --- EJEMPLO ---
# Respuestas reales (lo que deberia predecir)
Y_real = np.array([1, 0, 1, 1, 0]).reshape(-1, 1)

# Predicciones de la red (para el ejemplo, simulamos diferentes calidades)
prediciones_buena = np.array([0.95, 0.1, 0.85, 0.9, 0.2]).reshape(-1, 1)
prediciones_mala  = np.array([0.1, 0.8, 0.2, 0.3, 0.7]).reshape(-1, 1)

# --- CROSS ENTROPY LOSS ---
def cross_entropy_loss(Y_real, Y_pred):
    epsilon = 1e-15  # evitar log(0)
    Y_pred = np.clip(Y_pred, epsilon, 1 - epsilon)
    loss = -np.mean(Y_real * np.log(Y_pred) + (1 - Y_real) * np.log(1 - Y_pred))
    return loss

loss_buena = cross_entropy_loss(Y_real, prediciones_buena)
loss_mala = cross_entropy_loss(Y_real, prediciones_mala)

print("=== COMPARACION DE LOSS ===")
print(f"Y_real:          {Y_real.flatten()}")
print(f"Pred buenas:     {prediciones_buena.flatten()}")
print(f"Pred malas:      {prediciones_mala.flatten()}")
print()
print(f"Loss (predicciones BUENAS): {loss_buena:.4f}  <- pequena, la red esta bien")
print(f"Loss (predicciones MALAS):  {loss_mala:.4f}  <- grande, la red esta mal")
print()

# --- MOSTRAR COMO FUNCIONA POR MUESTRA ---
print("=== DETALLE POR MUESTRA (predicciones buenas) ===")
for i in range(len(Y_real)):
    y = Y_real[i, 0]
    p = prediciones_buena[i, 0]
    loss_individual = -(y * np.log(p) + (1-y) * np.log(1-p))
    print(f"  Muestra {i+1}: real={int(y)}, pred={p:.2f}, loss={loss_individual:.4f}")

print()
print("REGLA SIMPLE:")
print("  Si real=1 y pred~1 -> loss~0 (bien!)")
print("  Si real=1 y pred~0 -> loss grande (mal!)")
print("  Si real=0 y pred~0 -> loss~0 (bien!)")
print("  Si real=0 y pred~1 -> loss grande (mal!)")
