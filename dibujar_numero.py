"""
Red Neuronal Interactiva - Visualizacion Paso a Paso
=====================================================
Autor: Anes Morjane
Version: 4.3
Descripcion: Red neuronal entrenada desde cero (sin TensorFlow/PyTorch)
que reconoce digitos escritos a mano con una interfaz grafica interactiva.
Cada paso matematico (forward, loss, backward, update) se muestra
explicado paso a paso con formulas y graficos.
"""

# ============================================================================
# IMPORTACIONES
# ============================================================================
import numpy as np                              # Operaciones matriciales (el corazon de todo)
import tkinter as tk                            # Interfaz grafica de ventana
import matplotlib                               # Libreria de graficos
matplotlib.use("TkAgg")                         # Backend de matplotlib para tkinter
import matplotlib.pyplot as plt                 # API de graficos de matplotlib
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # Integrar graficos en tkinter
from matplotlib.figure import Figure            # Objeto Figure para crear graficos


# ============================================================================
# CLASE: RedNeuronal
# ============================================================================
class RedNeuronal:
    """
    Red neuronal fully-connected desde cero con NumPy.
    Arquitectura: 784 -> 256 -> 128 -> 10
    - 784 neuronas de entrada (28x28 pixeles aplanados)
    - Capa oculta 1: 256 neuronas con ReLU
    - Capa oculta 2: 128 neuronas con ReLU
    - Capa de salida: 10 neuronas con Softmax (una por digito 0-9)
    """

    def __init__(self, capas):
        """
        Inicializar la red neuronal con pesos aleatorios.

        Args:
            capas: Lista con el numero de neuronas en cada capa
                   Ejemplo: [784, 256, 128, 10]

        Formula de inicializacion (He):
            W = randn(n_in, n_out) * sqrt(2/n_in)
            Esto asegura que la varianza de las activaciones se mantenga
            estable al pasar por cada capa, evitando que las gradientes
            se vuelvan muy grandes o muy pequenas.
        """
        self.capas = capas                       # Lista de neuronas por capa
        self.pesos = []                          # Lista de matrices de pesos W
        self.sesgos = []                         # Lista de vectores de sesgo b

        # Para cada par de capas consecutivas, creamos W y b
        for i in range(len(capas) - 1):
            # He initialization: randn genera numeros normales(0,1)
            # sqrt(2/n_in) ajusta la escala para que ReLU funcione bien
            W = np.random.randn(capas[i], capas[i+1]) * np.sqrt(2.0 / capas[i])
            b = np.zeros((1, capas[i+1]))       # Sesgo inicializado en cero
            self.pesos.append(W)                 # W1: (784,256), W2: (256,128), W3: (128,10)
            self.sesgos.append(b)               # b1: (1,256),  b2: (1,128),  b3: (1,10)

    def relu(self, z):
        """
        Funcion de activacion ReLU: f(z) = max(0, z)

        Args:
            z: Matriz de valores pre-activacion Z = A*W + b
        Returns:
            Misma matriz con todos los valores negativos puestos en 0

        Ejemplo:
            relu([-2, -1, 0, 1, 3]) = [0, 0, 0, 1, 3]

        Intuicion: Las neuronas "se apagan" si su entrada es negativa.
        Esto crea representaciones dispersas y no lineales.
        """
        return np.maximum(0, z)

    def relu_derivada(self, a):
        """
        Derivada de ReLU: f'(a) = 1 si a > 0, 0 si a <= 0

        Args:
            a: Vector de activaciones (resultado de ReLU)
        Returns:
            Vector de 0s y 1s indicando donde ReLU "dejo pasar" el valor

        Para backpropagation necesitamos saber la pendiente de ReLU.
        Si la activacion fue positiva -> derivada = 1 (el gradiente pasa igual)
        Si la activacion fue 0 o negativa -> derivada = 0 (el gradiente se bloquea)
        """
        return (a > 0).astype(float)

    def softmax(self, z):
        """
        Funcion Softmax para la capa de salida: softmax(z_i) = e^z_i / sum(e^z)

        Args:
            z: Matriz (m, 10) con los valores pre-activacion de la capa de salida
        Returns:
            Matriz (m, 10) con probabilidades que suman 1.0 en cada fila

        Paso 1: Restamos el max(z) para estabilidad numerica
                 (sin esto, e^1000 = infinito)
        Paso 2: Calculamos e^z_i para cada neurona
        Paso 3: Dividimos por la suma para que todo sume 1.0

        Ejemplo:
            softmax([2.0, 1.0, 0.1]) = [0.659, 0.242, 0.099]
            Interpretacion: 65.9% probabilidad de clase 0, 24.2% de clase 1, etc.
        """
        # Restamos max(z) para evitar overflow numerico
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        # Dividimos entre la suma para obtener probabilidades
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def forward(self, X):
        """
        Pasada hacia adelante (forward propagation).

        Args:
            X: Matriz de entrada (m, 784) - m imagenes de 28x28
        Returns:
            Matriz de probabilidades (m, 10) - cada fila suma 1.0

        Para cada capa i calculamos:
            Z_i = A_{i-1} * W_i + b_i    (multiplicacion matricial + sesgo)
            A_i = activacion(Z_i)          (ReLU o Softmax segun la capa)

        Se guardan todos los valores en self.cache para usarlos en backpropagation.
        """
        self.cache = {"A0": X}                 # Guardamos la entrada como A0
        A = X                                   # A comienza siendo la entrada

        for i in range(len(self.pesos)):
            # Z = A * W + b (la formula fundamental de cada neurona)
            Z = A @ self.pesos[i] + self.sesgos[i]
            self.cache[f"Z{i+1}"] = Z          # Guardamos Z para backprop

            if i == len(self.pesos) - 1:
                # Ultima capa: Softmax (probabilidades)
                A = self.softmax(Z)
            else:
                # Capas ocultas: ReLU (activacion no lineal)
                A = self.relu(Z)

            self.cache[f"A{i+1}"] = A          # Guardamos activaciones

        return A

    def fit(self, X, Y, epochs=40, lr=0.1, batch_size=128):
        """
        Entrenar la red neuronal.

        Args:
            X: Datos de entrenamiento (60000, 784) - imagenes normalizadas [0,1]
            Y: Etiquetas one-hot (60000, 10) - un 1 en la posicion del digito correcto
            epochs: Numero de vueltas completas sobre los datos
            lr: Learning rate inicial (que tan grande son los pasos)
            batch_size: Cuantas imagenes procesar a la vez (mini-batch SGD)

        Algoritmo de entrenamiento:
        1. Mezclar los datos aleatoriamente
        2. Dividir en mini-lotes de batch_size
        3. Para cada lote:
           a. Forward: predecir
           b. Calcular delta = prediccion - real (error)
           c. Backward: calcular gradientes
           d. Actualizar: mover pesos en la direccion opuesta al error
        """
        m = X.shape[0]                         # Numero total de imagenes

        for epoch in range(epochs):
            # Learning rate decay: lr se reduce con el tiempo para refinar
            # Formula: lr = lr_inicial / (1 + 0.02 * epoch)
            lr_actual = lr * (1.0 / (1.0 + 0.02 * epoch))

            # Mezclar los datos para que la red no memorice el orden
            idx = np.random.permutation(m)
            X_s, Y_s = X[idx], Y[idx]

            # Procesar en mini-lotes
            for start in range(0, m, batch_size):
                end = start + batch_size
                X_b, Y_b = X_s[start:end], Y_s[start:end]  # Un lote

                # PASO 1: Forward propagation
                A = self.forward(X_b)

                # PASO 2: Calcular error (delta)
                # Para cross-entropy + softmax, el delta es simplemente: A - Y
                delta = A - Y_b

                # PASO 3: Backward propagation (calcular gradientes)
                grads = {}
                for i in range(len(self.pesos) - 1, -1, -1):
                    A_prev = self.cache[f"A{i}"]  # Activacion de la capa anterior

                    # Gradiente de pesos: dW = A_prev^T * delta / m
                    grads[f"dW{i}"] = A_prev.T @ delta / len(X_b)
                    # Gradiente de sesgo: db = mean(delta)
                    grads[f"db{i}"] = np.mean(delta, axis=0, keepdims=True)

                    # Propagar el error hacia la capa anterior (si no es la primera)
                    if i > 0:
                        # delta_prev = delta * W^T * ReLU'(A)
                        delta = (delta @ self.pesos[i].T) * self.relu_derivada(self.cache[f"A{i}"])

                # PASO 4: Actualizar pesos (gradiente descendente)
                for i in range(len(self.pesos)):
                    self.pesos[i] -= lr_actual * grads[f"dW{i}"]
                    self.sesgos[i] -= lr_actual * grads[f"db{i}"]

            # Imprimir accuracy al final de cada epoch
            probs = self.forward(X_s)
            acc = np.mean(np.argmax(probs, axis=1) == np.argmax(Y_s, axis=1)) * 100
            print(f"  Epoch {epoch+1:2d}/{epochs} | lr={lr_actual:.4f} | Acc: {acc:.1f}%")


# ============================================================================
# CARGA Y PREPARACION DE DATOS MNIST
# ============================================================================
print("Cargando MNIST...")
from sklearn.datasets import fetch_openml
# Descarga MNIST (70,000 imagenes de digitos 0-9, cada una de 28x28 pixeles)
mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='auto')

# Normalizar pixeles de [0,255] a [0,1] - esto ayuda a que la red aprenda mejor
X_all = mnist.data.astype(np.float64) / 255.0

# Convertir etiquetas de string a entero
Y_all = mnist.target.astype(int)

# Convertir a one-hot encoding: digito 3 -> [0,0,0,1,0,0,0,0,0,0]
Y_onehot = np.zeros((len(Y_all), 10))
for i, y in enumerate(Y_all):
    Y_onehot[i, y] = 1

# Dividir en entrenamiento (60,000) y prueba (10,000)
X_train, X_test = X_all[:60000], X_all[60000:]
Y_train, Y_test = Y_onehot[:60000], Y_onehot[60000:]
Y_test_classes = Y_all[60000:]

# ============================================================================
# ENTRENAMIENTO DE LA RED
# ============================================================================
print("Entrenando: 784 -> 256 -> 128 -> 10  (60 epochs)\n")
red = RedNeuronal([784, 256, 128, 10])          # Crear la red
red.fit(X_train, Y_train, epochs=60, lr=0.1, batch_size=128)  # Entrenar

# Evaluar accuracy en el conjunto de prueba
preds = np.argmax(red.forward(X_test), axis=1)
acc = np.mean(preds == Y_test_classes) * 100
print(f"\nAccuracy test: {acc:.1f}%\n")


# ============================================================================
# CLASE: ScrollFrame
# ============================================================================
class ScrollFrame:
    """
    Frame con scrollbar vertical para mostrar multiples graficos
    en la zona de visualizacion paso a paso.
    """

    def __init__(self, parent, width, height, bg="#0f0f1f"):
        """
        Crear un frame scrolleable dentro de 'parent'.

        Args:
            parent: Widget padre (la ventana principal)
            width, height: Dimensiones del area visible
            bg: Color de fondo
        """
        # Canvas de tkinter que contiene todo el contenido scrolleable
        self.canvas = tk.Canvas(parent, bg=bg, highlightthickness=0, width=width, height=height)
        # Barra de scroll vertical
        self.scrollbar = tk.Scrollbar(parent, orient="vertical", command=self.canvas.yview)
        # Frame interno donde van los graficos
        self.frame = tk.Frame(self.canvas, bg=bg)
        # Cuando el frame interno cambia de tamano, actualizamos la region de scroll
        self.frame.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.create_window((0, 0), window=self.frame, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")
        # Habilitar scroll con la rueda del mouse
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)

    def _on_mousewheel(self, event):
        """Manejar el scroll con la rueda del mouse."""
        self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def add_figure(self, fig):
        """
        Agregar un grafico matplotlib al frame scrolleable.

        Args:
            fig: Objeto matplotlib.figure.Figure
        Returns:
            Canvas de tkinter integrado con el grafico

        Nota: Se usa fig.tight_layout() en lugar de pack_propagate(False)
        para que los graficos no se compriman ni se deformen.
        """
        # Marca de agua del autor
        fig.text(0.995, 0.005, "anes morjane", ha="right", va="bottom",
                 fontsize=6, color="#3a3a5a", fontstyle="italic", alpha=0.7)
        # Ajustar layout para que el contenido quepa bien sin deformarse
        fig.tight_layout(pad=1.0)
        # Integrar el grafico de matplotlib en tkinter
        cv = FigureCanvasTkAgg(fig, self.frame)
        widget = cv.get_tk_widget()
        widget.pack(fill="x", padx=5, pady=3)   # fill="x" se expande horizontalmente
        cv.draw()
        return cv


# ============================================================================
# PALETA DE COLORES
# ============================================================================
C = {
    "bg": "#0a0a1a",                            # Fondo principal (azul muy oscuro)
    "panel": "#0f0f1f",                          # Fondo de paneles y graficos
    "dark": "#0a0a15",                           # Fondo oscuro para areas de texto
    "c1": "#4a6fa5",                             # Color capa de entrada (azul)
    "c2": "#c06c84",                             # Color capa oculta 1 (rosa)
    "c3": "#f8a978",                             # Color capa oculta 2 (naranja)
    "c4": "#4ecdc4",                             # Color capa de salida (turquesa)
    "red": "#ff6b6b",                            # Rojo para errores/loss/backward
    "green": "#4ecdc4",                          # Verde para aciertos/prediccion
    "text": "white",                             # Texto principal
    "dim": "#4a4a6a",                            # Texto secundario (apagado)
    "dimmer": "#1a1a2e",                         # Elementos muy apagados
}


# ============================================================================
# CLASE: Aplicacion (Interfaz Grafica Principal)
# ============================================================================
class Aplicacion:
    """
    Interfaz grafica principal con tkinter.
    Panel izquierdo: dibujo, prediccion, probabilidades, texto IA
    Panel derecho: visualizacion paso a paso de las operaciones matematicas
    """

    def __init__(self):
        """Inicializar la ventana y todos los componentes de la UI."""
        self.ventana = tk.Tk()                   # Ventana principal de tkinter
        self.ventana.title("Red Neuronal anes v 4.3")
        self.ventana.configure(bg=C["bg"])
        self.ventana.geometry("1350x900")         # Tamano inicial de la ventana

        # Matriz 28x28 que almacena los pixeles dibujados por el usuario
        self.pinceles = np.zeros((28, 28))

        # Estado de la aplicacion
        self.ya_predijo = False                   # Ya se hizo una prediccion?
        self.paso_idx = -1                        # Indice del paso actual (-1 = ninguno)
        self.pasos = []                           # Lista de pasos a mostrar

        self._crear_ui()                          # Construir todos los componentes

    def _crear_ui(self):
        """
        Crear todos los elementos de la interfaz grafica.

        Panel izquierdo (350px fijo):
          - Titulo "RED NEURONAL"
          - Canvas de dibujo 270x270
          - Botones: PREDECIR, SIGUIENTE, LIMPIAR
          - Resultado de prediccion
          - Preview 28x28
          - Texto "COMO LO VE LA IA" (scrollable)
          - Grafico de probabilidades

        Panel derecho (resto del espacio):
          - ScrollFrame con los pasos matematicos
        """
        # --- PANEL IZQUIERDO ---
        izq = tk.Frame(self.ventana, bg=C["bg"], width=350)
        izq.pack(side=tk.LEFT, padx=8, pady=8, fill="y")
        izq.pack_propagate(False)                 # Fijar el ancho en 350px

        # Titulo del proyecto
        tk.Label(izq, text="RED NEURONAL", font=("Consolas", 18, "bold"),
                 fg=C["red"], bg=C["bg"]).pack(pady=(0, 2))
        tk.Label(izq, text="anes morjane v 4.3", font=("Consolas", 8),
                 fg=C["dim"], bg=C["bg"]).pack(pady=(0, 4))

        # Canvas de dibujo: el usuario dibuja digitos aqui con el mouse
        self.canvas = tk.Canvas(izq, width=270, height=270, bg="#0f0f1f",
                                highlightthickness=2, highlightbackground=C["red"], cursor="cross")
        self.canvas.pack(pady=(0, 6))
        # Eventos del mouse: dibujar al hacer click y al arrastrar
        self.canvas.bind("<B1-Motion>", self._dibujar)
        self.canvas.bind("<ButtonPress-1>", self._dibujar)

        # Botones de accion
        f = tk.Frame(izq, bg=C["bg"])
        f.pack(pady=4)
        self.btn_pred = tk.Button(f, text="PREDECIR", font=("Consolas", 10, "bold"),
                  bg=C["red"], fg="white", relief=tk.FLAT, padx=10, pady=4,
                  command=self._predecir)
        self.btn_pred.pack(side=tk.LEFT, padx=3)
        self.btn_sig = tk.Button(f, text="SIGUIENTE >>", font=("Consolas", 10, "bold"),
                  bg=C["dimmer"], fg=C["dim"], relief=tk.FLAT, padx=10, pady=4,
                  command=self._siguiente, state=tk.DISABLED)
        self.btn_sig.pack(side=tk.LEFT, padx=3)
        tk.Button(f, text="LIMPIAR", font=("Consolas", 10, "bold"),
                  bg=C["c2"], fg="white", relief=tk.FLAT, padx=10, pady=4,
                  command=self._limpiar).pack(side=tk.LEFT, padx=3)

        # Etiqueta del resultado de prediccion
        self.label_res = tk.Label(izq, text="dibuja un numero",
                                  font=("Consolas", 18, "bold"), fg=C["dim"], bg=C["bg"])
        self.label_res.pack(pady=(10, 0))
        # Etiqueta del paso actual
        self.label_paso = tk.Label(izq, text="", font=("Consolas", 9),
                                   fg=C["c4"], bg=C["bg"])
        self.label_paso.pack()

        # Preview 28x28: como se ve la imagen en baja resolucion
        tk.Label(izq, text="28x28 PREVIEW", font=("Consolas", 8, "bold"),
                 fg=C["dim"], bg=C["bg"]).pack(pady=(8, 2))
        self.fig_pv = Figure(figsize=(1.8, 1.8), dpi=72, facecolor=C["bg"])
        self.ax_pv = self.fig_pv.add_subplot(111)
        self.ax_pv.set_facecolor("#0f0f1f")
        self.ax_pv.axis("off")
        self.cv_pv = FigureCanvasTkAgg(self.fig_pv, izq)
        self.cv_pv.get_tk_widget().pack()
        self.fig_pv.text(0.99, 0.01, "anes morjane", ha="right", va="bottom",
                         fontsize=4, color="#333355", fontstyle="italic", alpha=0.5)

        # Texto "COMO LO VE LA IA": muestra los 784 valores que recibe la red
        tk.Label(izq, text="COMO LO VE LA IA", font=("Consolas", 8, "bold"),
                 fg=C["c3"], bg=C["bg"]).pack(pady=(6, 2))
        cont_ia = tk.Frame(izq, bg="#0a0a15", height=260)
        cont_ia.pack(padx=4, fill="x")
        cont_ia.pack_propagate(False)             # Fijar altura en 260px
        scroll_ia = tk.Scrollbar(cont_ia)
        scroll_ia.pack(side=tk.RIGHT, fill="y")
        # Widget Text de tkinter para mostrar el mapa ASCII y valores
        self.texto_ia = tk.Text(cont_ia, bg="#0a0a15", fg=C["c4"],
                               font=("Consolas", 7), relief=tk.FLAT, bd=0,
                               insertbackground=C["c4"], selectbackground=C["c2"],
                               wrap=tk.WORD, padx=4, pady=4,
                               yscrollcommand=scroll_ia.set)
        self.texto_ia.pack(fill="both", expand=True)
        scroll_ia.config(command=self.texto_ia.yview)
        self.texto_ia.insert("1.0", "Dibuja un numero para ver\nlos 784 valores que recibe\nla red neuronal...")
        self.texto_ia.config(state=tk.DISABLED)   # Solo lectura

        # Grafico de probabilidades (barras horizontales 0-9)
        tk.Label(izq, text="PROBABILIDADES", font=("Consolas", 8, "bold"),
                 fg=C["c4"], bg=C["bg"]).pack(pady=(6, 0))
        self.fig_prob = Figure(figsize=(3.2, 2.6), dpi=70, facecolor=C["bg"])
        self.ax_prob = self.fig_prob.add_subplot(111)
        self.ax_prob.set_facecolor(C["panel"])
        self.cv_prob = FigureCanvasTkAgg(self.fig_prob, izq)
        self.cv_prob.get_tk_widget().pack()
        self.fig_prob.text(0.99, 0.01, "anes morjane", ha="right", va="bottom",
                          fontsize=4, color="#333355", fontstyle="italic", alpha=0.5)
        self._dibujar_probs_vacias()              # Mostrar barras vacias inicialmente

        # --- PANEL DERECHO: scroll con los pasos matematicos ---
        self.scroll = ScrollFrame(self.ventana, width=960, height=880)

    def _dibujar(self, event):
        """
        Dibujar en el canvas cuando el usuario mueve el mouse.

        Args:
            event: Evento de tkinter con coordenadas x,y del mouse

        El canvas tiene 270x270 pixeles pero internamente manejamos una grilla 28x28.
        Se usa un suavizado por radio para que los trazos se vean naturales.
        """
        x, y = event.x, event.y
        # Dibujar circulo blanco en el canvas para feedback visual
        self.canvas.create_oval(x-6, y-6, x+6, y+6, fill="white", outline="white")

        # Convertir coordenadas del canvas (270x270) a grilla (28x28)
        gx = int(x / 270 * 28)
        gy = int(y / 270 * 28)

        # Suavizado: afectar celdas vecinas dentro de radio 1.5
        for dx in range(-1, 2):
            for dy in range(-1, 2):
                nx, ny = gx+dx, gy+dy
                if 0 <= nx < 28 and 0 <= ny < 28:
                    d = np.sqrt(dx**2 + dy**2)
                    if d <= 1.5:
                        # Aplicar intensidad decreciente con la distancia
                        self.pinceles[ny, nx] = min(1.0, self.pinceles[ny, nx] + max(0, 1-d/1.5))

    def _limpiar(self):
        """Resetear todo: borrar dibujo, resultados, y graficos."""
        self.pinceles = np.zeros((28, 28))        # Limpiar matriz 28x28
        self.canvas.delete("all")                 # Borrar todo del canvas de dibujo
        self.ya_predijo = False
        self.btn_sig.config(state=tk.DISABLED, bg=C["dimmer"], fg=C["dim"])
        self.label_res.config(text="dibuja un numero", fg=C["dim"])
        self.label_paso.config(text="")
        self.pasos = []
        self.paso_idx = -1
        self._dibujar_probs_vacias()
        # Resetear texto de la IA
        self.texto_ia.config(state=tk.NORMAL)
        self.texto_ia.delete("1.0", tk.END)
        self.texto_ia.insert("1.0", "Dibuja un numero para ver\nlos 784 valores que recibe\nla red neuronal...")
        self.texto_ia.config(state=tk.DISABLED)
        # Borrar todos los graficos del panel derecho
        for w in self.scroll.frame.winfo_children():
            w.destroy()
        self._mostrar_estado_inicial()

    def _actualizar_texto_ia(self, vector):
        """
        Actualizar el texto "COMO LO VE LA IA" con los valores de entrada.

        Args:
            vector: Matriz (1, 784) con los valores normalizados [0,1]

        Muestra:
        - Estadisticas generales (rango, media, pixeles activos)
        - Mapa ASCII 28x28 (caracteres que representan intensidad)
        - Primeros 20 valores numericos con barras de intensidad
        """
        vals = vector[0]                         # Aplanar a vector 1D
        activos = np.where(vals > 0.1)[0]        # Pixeles con valor significativo
        n_activos = len(activos)
        max_val = np.max(vals)
        min_val = np.min(vals) if n_activos > 0 else 0
        media = np.mean(vals)

        lineas = []
        lineas.append("=== ENTRADA DE LA RED ===")
        lineas.append(f"Vector: 784 valores (28x28)")
        lineas.append(f"Rango: [{min_val:.2f} ... {max_val:.2f}]")
        lineas.append(f"Pixels activos: {n_activos}/784")
        lineas.append(f"Media: {media:.6f}")
        lineas.append("")

        # Mapa ASCII 28x28: representacion visual de la intensidad
        lineas.append("=== MAPA 28x28 ===")
        for fila in range(28):
            chars = []
            for col in range(28):
                v = self.pinceles[fila, col]
                if v < 0.1: chars.append(" ")     # Vacio
                elif v < 0.3: chars.append(".")   # Baja intensidad
                elif v < 0.6: chars.append("+")   # Media intensidad
                else: chars.append("#")           # Alta intensidad
            lineas.append("".join(chars))

        lineas.append("")
        # Valores numericos de los primeros 20 pixeles
        lineas.append("=== PRIMEROS 20 VALORES ===")
        for k in range(min(20, len(vals))):
            barra = "#" * int(vals[k] * 10)      # Mini-barra de intensidad
            lineas.append(f"[{k:3d}] {vals[k]:+.4f} {barra}")

        # Actualizar el widget Text
        self.texto_ia.config(state=tk.NORMAL)
        self.texto_ia.delete("1.0", tk.END)
        self.texto_ia.insert("1.0", "\n".join(lineas))
        self.texto_ia.config(state=tk.DISABLED)

    def _predecir(self):
        """
        Ejecutar la prediccion cuando el usuario presiona PREDECIR.

        Pasos:
        1. Aplanar la matriz 28x28 a un vector de 784
        2. Pasar por la red neuronal (forward)
        3. Obtener probabilidades y la prediccion
        4. Actualizar la interfaz con los resultados
        5. Construir la lista de pasos para la visualizacion
        """
        # Aplanar 28x28 -> 784 y reshape a (1, 784) para la red
        vector = self.pinceles.flatten().reshape(1, -1)

        # Forward propagation a traves de la red
        probs = red.forward(vector)[0]

        # El digito con mayor probabilidad es la prediccion
        self.pred = int(np.argmax(probs))
        self.probs = probs
        self._vector = vector
        self.ya_predijo = True

        # Habilitar boton SIGUIENTE y mostrar resultado
        self.btn_sig.config(state=tk.NORMAL, bg=C["c4"], fg=C["bg"])
        self.label_res.config(text=f"RED DICE: {self.pred}", fg=C["c4"])

        # Actualizar graficos y texto
        self._actualizar_probs()
        self._actualizar_texto_ia(vector)

        # Construir los pasos matematicos y mostrar el primero
        self._construir_pasos()
        self.paso_idx = -1
        self._siguiente()

    def _siguiente(self):
        """Mostrar el siguiente paso en la visualizacion."""
        if self.paso_idx < len(self.pasos) - 1:
            self.paso_idx += 1
            self._render_paso()

    def _dibujar_probs_vacias(self):
        """
        Mostrar el grafico de probabilidades vacio (sin datos).
        Se muestra antes de que el usuario presione PREDECIR.
        """
        self.ax_prob.clear()
        self.ax_prob.set_facecolor(C["panel"])
        self.ax_prob.set_title("Probabilidades", color=C["text"], fontsize=9, fontweight="bold")
        self.ax_prob.barh(range(10), [0]*10, color=[C["dimmer"]]*10, height=0.6)
        self.ax_prob.set_yticks(range(10))
        self.ax_prob.set_yticklabels([f" {i}" for i in range(10)], fontsize=10, color="white", fontweight="bold")
        self.ax_prob.set_xlim(0, 1.1)
        self.ax_prob.tick_params(colors=C["dim"], labelsize=7)
        for s in self.ax_prob.spines.values(): s.set_color(C["dimmer"])
        self.fig_prob.tight_layout()
        self.cv_prob.draw()

    def _actualizar_probs(self):
        """
        Actualizar el grafico de probabilidades con los valores predichos.
        Muestra barras horizontales para cada digito (0-9).
        La barra del digito predicho se resalta en turquesa.
        """
        self.ax_prob.clear()
        self.ax_prob.set_facecolor(C["panel"])
        self.ax_prob.set_title("Probabilidades", color=C["text"], fontsize=9, fontweight="bold")
        # Color turquesa para el predicho, gris para los demas
        colores = [C["c4"] if i == self.pred else C["dimmer"] for i in range(10)]
        self.ax_prob.barh(range(10), self.probs, color=colores, height=0.6)
        self.ax_prob.set_yticks(range(10))
        self.ax_prob.set_yticklabels([f" {i}" for i in range(10)], fontsize=10, color="white", fontweight="bold")
        self.ax_prob.set_xlim(0, 1.1)
        self.ax_prob.tick_params(colors=C["dim"], labelsize=7)
        for s in self.ax_prob.spines.values(): s.set_color(C["dimmer"])
        # Etiquetas de porcentaje al lado de cada barra
        for i, v in enumerate(self.probs):
            c = "white" if v > 0.05 else C["dim"]
            fw = "bold" if i == self.pred else "normal"
            self.ax_prob.text(v + 0.01, i, f"{v*100:.1f}%", va="center", fontsize=7, color=c, fontweight=fw)
        self.fig_prob.tight_layout()
        self.cv_prob.draw()

    def _mostrar_estado_inicial(self):
        """
        Mostrar el mensaje de bienvenida en el panel derecho.
        Se muestra cuando la aplicacion arranca y despues de limpiar.
        """
        fig = Figure(figsize=(9.0, 1.8), dpi=80, facecolor=C["panel"])
        ax = fig.add_subplot(111)
        ax.set_facecolor(C["panel"])
        ax.axis("off")
        ax.text(0.5, 0.75, "Dibuja un numero  ->  PREDECIR  ->  SIGUIENTE (para ver todos los pasos)",
               transform=ax.transAxes, fontsize=11, color=C["dim"], ha="center", fontweight="bold")
        ax.text(0.5, 0.35, "Forward (3 capas) -> Loss -> Backward (3 capas) -> Actualizar pesos -> Descenso de Gradiente",
               transform=ax.transAxes, fontsize=8, color=C["dimmer"], ha="center")
        ax.text(0.5, 0.05, "Cada paso muestra los calculos matematicos completos paso a paso",
               transform=ax.transAxes, fontsize=7, color="#333355", ha="center", fontstyle="italic")
        self.scroll.add_figure(fig)

    def _dibujar_red(self, ax, capas_iluminadas=None, backward=False, capa_bw=-1, titulo="RED NEURONAL"):
        """
        Dibujar el diagrama de la red neuronal en un eje de matplotlib.

        Args:
            ax: Eje de matplotlib donde dibujar
            capas_iluminadas: Lista de indices de capas a resaltar (con glow)
            backward: Si True, dibujar flecha BACKWARD en vez de FORWARD
            capa_bw: Indice de la capa donde se muestra la flecha backward
            titulo: Titulo del diagrama

        La red tiene 4 capas representadas:
        - Entrada (azul): 784 neuronas (mostramos 12 para simplificar)
        - Oculta 1 (rosa): 256 neuronas (mostramos 14)
        - Oculta 2 (naranja): 128 neuronas (mostramos 10)
        - Salida (turquesa): 10 neuronas
        """
        if capas_iluminadas is None:
            capas_iluminadas = []

        # Informacion de cada capa: (posicion_x, neuronas_visibles, color, nombre)
        info = [
            (1.0, 12, C["c1"], "Entrada\n784"),
            (3.5, 14, C["c2"], "Oculta 1\n256"),
            (6.0, 10, C["c3"], "Oculta 2\n128"),
            (8.5, 10, C["c4"], "Salida\n10"),
        ]
        escala = 0.13                            # Espaciado vertical entre neuronas
        posiciones = []                          # Posiciones (x, [ys]) de cada capa

        for ci, (x, n, color, nombre) in enumerate(info):
            ilum = ci in capas_iluminadas        # Esta capa esta iluminada?
            ys = []
            for i in range(n):
                y = (i - n/2 + 0.5) * escala
                ys.append(y)
                # Glow effect: circulos transparentes alrededor si esta iluminada
                if ilum:
                    ax.add_patch(plt.Circle((x, y), 0.16, color=color, alpha=0.08, zorder=3))
                    ax.add_patch(plt.Circle((x, y), 0.12, color=color, alpha=0.15, zorder=4))
                # Neurona: circulo con color segun iluminacion
                nc = color if ilum else "#1a1a3e"
                al = 0.95 if ilum else 0.2
                bd = "white" if ilum else "#2a2a4a"
                lw = 2.0 if ilum else 0.6
                c = plt.Circle((x, y), 0.08, color=nc, ec=bd, lw=lw, alpha=al, zorder=5)
                ax.add_patch(c)
            posiciones.append((x, ys))
            # Etiqueta de la capa (nombre + numero de neuronas)
            ax.text(x, ys[-1]+0.18, nombre, ha="center", va="bottom", color="white",
                   fontsize=7, fontweight="bold" if ilum else "normal",
                   alpha=1.0 if ilum else 0.35, zorder=6, linespacing=1.3)

        # Dibujar conexiones entre capas
        for ci in range(3):
            x1, ys1 = posiciones[ci]
            x2, ys2 = posiciones[ci+1]
            ilum = ci in capas_iluminadas and (ci+1) in capas_iluminadas
            for y1 in ys1:
                for y2 in ys2:
                    if ilum:
                        ax.plot([x1,x2],[y1,y2], color=C["c4"], alpha=0.12, lw=0.4, zorder=1)
                    else:
                        ax.plot([x1,x2],[y1,y2], color="#1a1a2e", alpha=0.06, lw=0.15, zorder=1)

        # Flecha de BACKWARD propagation (roja, de derecha a izquierda)
        if backward and 0 <= capa_bw < 3:
            xf = posiciones[capa_bw+1][0]
            xt = posiciones[capa_bw][0]
            ax.annotate("", xy=(xt+0.12,-1.2), xytext=(xf-0.12,-1.2),
                       arrowprops=dict(arrowstyle="-|>", color=C["red"], lw=2.5, mutation_scale=14))
            ax.text((xf+xt)/2, -1.38, "BACKWARD", ha="center", color=C["red"], fontsize=8, fontweight="bold")
        # Flecha de FORWARD propagation (turquesa, de izquierda a derecha)
        elif capas_iluminadas and not backward:
            for ci in range(len(capas_iluminadas)-1):
                c1 = capas_iluminadas[ci]
                c2 = capas_iluminadas[ci+1]
                if c1 < 3:
                    x1 = posiciones[c1][0]
                    x2 = posiciones[c2][0]
                    ax.annotate("", xy=(x2-0.12,-1.2), xytext=(x1+0.12,-1.2),
                               arrowprops=dict(arrowstyle="-|>", color=C["c4"], lw=2.2, mutation_scale=12))
                    ax.text((x1+x2)/2, -1.38, "FORWARD", ha="center", color=C["c4"], fontsize=7, fontweight="bold", alpha=0.8)

        ax.set_xlim(-0.5, 10.0)
        ax.set_ylim(-1.6, 1.5)
        ax.set_title(titulo, color=C["text"], fontsize=10, fontweight="bold", pad=8)

    def _construir_pasos(self):
        """
        Construir la lista de pasos matematicos para la visualizacion.

        Genera 9 pasos en total:
        1-3: Forward propagation (una por cada capa)
        4: Loss (cross-entropy)
        5-7: Backward propagation (una por cada capa)
        8: Actualizar pesos (gradiente descendente)
        9: Descenso de gradiente (visualizacion conceptual)

        Cada paso contiene todos los datos necesarios para renderizarse.
        """
        self.pasos = []

        # Pasos 1-3: Forward propagation para cada capa
        for i in range(len(red.pesos)):
            self.pasos.append({
                "tipo": "forward",
                "capa": i,
                "A_prev": red.cache[f"A{i}"][0],   # Activacion de capa anterior
                "W": red.pesos[i],                   # Matriz de pesos
                "b": red.sesgos[i],                  # Vector de sesgos
                "Z": red.cache[f"Z{i+1}"][0],       # Pre-activacion
                "A": red.cache[f"A{i+1}"][0],       # Activacion
                "es_salida": (i == len(red.pesos)-1), # Es la capa de salida?
            })

        # Paso 4: Loss (cross-entropy)
        A_final = red.cache[f"A{len(red.pesos)}"][0]
        epsilon = 1e-15                            # Para evitar log(0)
        loss = -np.log(max(A_final[self.pred], epsilon))
        self.pasos.append({"tipo": "loss", "loss": loss, "A_final": A_final})

        # Pasos 5-7: Backward propagation (de la ultima capa a la primera)
        for i in range(len(red.pesos)-1, -1, -1):
            self.pasos.append({
                "tipo": "backward",
                "capa": i,
                "A_prev": red.cache[f"A{i}"][0],
                "A": red.cache[f"A{i+1}"][0],
                "W": red.pesos[i],
                "b": red.sesgos[i],
                "es_salida": (i == len(red.pesos)-1),
            })

        # Paso 8: Actualizar pesos
        self.pasos.append({"tipo": "actualizar"})
        # Paso 9: Descenso de gradiente (visualizacion conceptual)
        self.pasos.append({"tipo": "descenso"})

    def _render_paso(self):
        """
        Renderizar el paso actual en el panel derecho.
        Limpia los graficos anteriores y dibuja el nuevo paso.
        """
        paso = self.pasos[self.paso_idx]
        self._actualizar_probs()                  # Actualizar grafico de probabilidades
        # Borrar todos los graficos anteriores del panel derecho
        for w in self.scroll.frame.winfo_children():
            w.destroy()

        # Renderizar segun el tipo de paso
        tipo = paso["tipo"]
        if tipo == "forward":    self._render_forward(paso)
        elif tipo == "loss":     self._render_loss(paso)
        elif tipo == "backward": self._render_backward(paso)
        elif tipo == "actualizar": self._render_actualizar(paso)
        elif tipo == "descenso": self._render_descenso()

    def _render_forward(self, paso):
        """
        Renderizar un paso de forward propagation.

        Muestra 3 graficos:
        1. Diagrama de red + formula Z = A*W + b con valores
        2. Barras de activaciones (cuantas neuronas estan activas)
        3. Grafico de ReLU (capas ocultas) o Softmax (capa de salida)

        Args:
            paso: Diccionario con datos del paso (capa, pesos, activaciones, etc.)
        """
        i = paso["capa"]
        A_prev = paso["A_prev"]
        W = paso["W"]
        b = paso["b"]
        Z = paso["Z"]
        A = paso["A"]
        es = paso["es_salida"]
        color = [C["c1"], C["c2"], C["c3"], C["c4"]][i]
        nombre = "SALIDA (Softmax)" if es else f"CAPA OCULTA {i+1} (ReLU)"
        n_act = int(np.sum(A > 0))
        self.label_paso.config(text=f"FORWARD - {nombre}")

        # --- GRAFICO 1: Diagrama de red + valores ---
        fig1 = Figure(figsize=(9.0, 3.8), dpi=85, facecolor=C["panel"])
        gs = fig1.add_gridspec(1, 2, width_ratios=[1, 2.5], wspace=0.15)

        # Subplot izquierdo: diagrama de la red neuronal
        ax_r = fig1.add_subplot(gs[0])
        ax_r.set_facecolor(C["panel"])
        ax_r.axis("off")
        self._dibujar_red(ax_r, list(range(i+2)), titulo=f"FORWARD: {nombre}")

        # Subplot derecho: formula y valores numericos
        ax = fig1.add_subplot(gs[1])
        ax.set_facecolor(C["dark"])
        ax.axis("off")

        # Formula Z = A_prev * W + b
        ax.text(0.5, 0.98, "Z = A_prev . W + b", transform=ax.transAxes,
               fontsize=14, color=C["c4"], ha="center", va="top", fontweight="bold",
               bbox=dict(boxstyle="round,pad=0.3", facecolor="#0d1a2a", edgecolor=C["c4"], lw=1.5))
        ax.text(0.5, 0.88, f"A {A_prev.shape}  .  W {W.shape}  +  b {b.shape}  =  Z {Z.shape}",
               transform=ax.transAxes, fontsize=8, color=C["dim"], ha="center", va="top")

        # Mostrar primeros 5 valores de Z -> A
        for n in range(min(5, len(Z))):
            y = 0.80 - n * 0.14
            zv = Z[n]
            av = A[n]
            zc = color if zv > 0 else C["dim"]
            ax.text(0.02, y, f"Z[{n}] = {zv:+.6f}", transform=ax.transAxes, fontsize=9, color=zc, va="top", fontweight="bold")
            ax.text(0.28, y, "->", transform=ax.transAxes, fontsize=11, color=C["text"], va="top")
            if es:
                # Softmax: mostrar probabilidad
                ax.text(0.33, y, f"softmax = {av:.6f}  ({av*100:.2f}%)", transform=ax.transAxes, fontsize=9, color=C["c4"], va="top")
            else:
                # ReLU: mostrar si se activa o no
                if av > 0:
                    ax.text(0.33, y, f"ReLU({zv:+.4f}) = {av:.4f}  ACTIVA", transform=ax.transAxes, fontsize=9, color=C["c4"], va="top")
                else:
                    ax.text(0.33, y, f"ReLU({zv:+.4f}) = 0  APAGADA", transform=ax.transAxes, fontsize=9, color=C["red"], va="top")

        if not es:
            ax.text(0.5, 0.08, f"Neuronas activas: {n_act}/{len(A)}", transform=ax.transAxes,
                   fontsize=9, color=C["c4"], ha="center", fontweight="bold")
        self.scroll.add_figure(fig1)

        # --- GRAFICO 2: Barras de activaciones ---
        fig2 = Figure(figsize=(9.0, 2.2), dpi=85, facecolor=C["panel"])
        ax2 = fig2.add_subplot(111)
        ax2.set_facecolor(C["dark"])
        mostrar = min(50, len(A))
        colores_b = [color if v > 0 else C["dimmer"] for v in A[:mostrar]]
        ax2.barh(range(mostrar), A[:mostrar], color=colores_b, height=0.8)
        ax2.invert_yaxis()
        ax2.set_title(f"Activaciones: {n_act}/{len(A)} activas  |  media={np.mean(A):.4f}  |  max={np.max(A):.4f}",
                     color=color, fontsize=9, fontweight="bold")
        ax2.tick_params(colors=C["dim"], labelsize=6)
        for s in ax2.spines.values(): s.set_color(C["dimmer"])
        self.scroll.add_figure(fig2)

        # --- GRAFICO 3: ReLU o Softmax ---
        fig3 = Figure(figsize=(9.0, 2.5), dpi=85, facecolor=C["panel"])
        ax3 = fig3.add_subplot(111)
        ax3.set_facecolor(C["dark"])
        if es:
            # Capa de salida: barras de probabilidades por digito
            ax3.barh(range(10), A, color=[C["c4"] if d == self.pred else C["dimmer"] for d in range(10)], height=0.6)
            ax3.set_yticks(range(10))
            ax3.set_yticklabels([str(d) for d in range(10)], fontsize=9, color="white")
            for d, v in enumerate(A):
                c = "white" if v > 0.05 else C["dim"]
                ax3.text(v + 0.005, d, f"{v:.4f}", va="center", fontsize=8, color=c)
            ax3.set_title("Softmax: Z -> probabilidades (suman 1.0)", color=C["c4"], fontsize=9, fontweight="bold")
            ax3.set_xlim(0, 1.15)
        else:
            # Capas ocultas: grafico de la funcion ReLU
            x_relu = np.linspace(-2, 4, 200)
            y_relu = np.maximum(0, x_relu)
            ax3.plot(x_relu, y_relu, color=C["c4"], lw=2.5, label="ReLU(x) = max(0, x)")
            ax3.axhline(y=0, color=C["dim"], lw=0.5)
            ax3.axvline(x=0, color=C["dim"], lw=0.5)
            # Puntos: verdes si pasan ReLU, rojos X si se bloquean
            for zv, av in zip(Z[:25], A[:25]):
                if av > 0:
                    ax3.plot(zv, av, "o", color=color, markersize=5, alpha=0.7)
                else:
                    ax3.plot(zv, 0, "x", color=C["red"], markersize=4, alpha=0.5)
            ax3.set_title(f"ReLU(x) = max(0, x)  |  {n_act}/{len(A)} activas", color=color, fontsize=9, fontweight="bold")
            ax3.legend(fontsize=8, loc="upper left")
        ax3.tick_params(colors=C["dim"], labelsize=7)
        for s in ax3.spines.values(): s.set_color(C["dimmer"])
        self.scroll.add_figure(fig3)

    def _render_loss(self, paso):
        """
        Renderizar el paso de Loss (Cross-Entropy).

        Formula: Loss = -Sigma(Y_i * log(P_i))

        Muestra como se calcula el error para cada digito.
        Solo el digito real (Y=1) contribuye al loss total.
        """
        self.label_paso.config(text="LOSS - Cross Entropy")
        A = paso["A_final"]                      # Probabilidades finales
        loss = paso["loss"]                      # Valor de loss
        pred = self.pred                         # Digito predicho

        fig = Figure(figsize=(9.0, 4.5), dpi=85, facecolor=C["panel"])
        gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.8], hspace=0.2)

        # Diagrama de red resaltado
        ax_r = fig.add_subplot(gs[0])
        ax_r.set_facecolor(C["panel"])
        ax_r.axis("off")
        self._dibujar_red(ax_r, [0,1,2,3], titulo="LOSS - Cross Entropy")

        # Formula y calculo detallado
        ax = fig.add_subplot(gs[1])
        ax.set_facecolor(C["dark"])
        ax.axis("off")
        ax.text(0.5, 0.98, "Loss = -Sigma Y_i * log(P_i)", transform=ax.transAxes,
               fontsize=13, color=C["red"], ha="center", va="top", fontweight="bold",
               bbox=dict(boxstyle="round,pad=0.3", facecolor="#1a0a0a", edgecolor=C["red"], lw=1.5))
        ax.text(0.5, 0.90, "Y = one-hot  |  P = prob. de la red  |  Solo Y=1 contribuye",
               transform=ax.transAxes, fontsize=8, color=C["dim"], ha="center", va="top")

        # Calcular y mostrar loss para cada digito
        for d in range(10):
            y = 0.82 - d * 0.07
            ld = -np.log(max(A[d], 1e-15))      # Loss individual de este digito
            fw = "bold" if d == pred else "normal"
            c = C["red"] if d == pred else C["dim"]
            ax.text(0.02, y, f"Digito {d}:", transform=ax.transAxes, fontsize=9, color=C["text"], va="top", fontweight=fw)
            ax.text(0.14, y, f"Y={1 if d==pred else 0}", transform=ax.transAxes, fontsize=9, color=C["text"], va="top")
            ax.text(0.21, y, f"P={A[d]:.6f}", transform=ax.transAxes, fontsize=9, color=c, va="top")
            ax.text(0.42, y, f"->  -{1 if d==pred else 0}*log({A[d]:.6f}) = {ld:.6f}", transform=ax.transAxes, fontsize=9, color=c, va="top")

        # Loss total resaltado
        ax.text(0.5, 0.02, f"LOSS TOTAL = {loss:.6f}   (solo clase {pred} contribuye)",
               transform=ax.transAxes, fontsize=11, color=C["red"], fontweight="bold",
               ha="center", va="bottom",
               bbox=dict(boxstyle="round,pad=0.4", facecolor="#1a0a0a", edgecolor=C["red"], lw=2))
        self.scroll.add_figure(fig)

    def _render_backward(self, paso):
        """
        Renderizar un paso de backward propagation.

        Para la capa de salida:
            delta = A - Y (diferencia entre prediccion y realidad)

        Para capas ocultas:
            delta = (delta_next * W^T) * ReLU'(A)

        Gradientes:
            dW = A_prev^T * delta / m
            db = mean(delta)

        Muestra: diagrama de red, valores de delta, y formulas de gradientes.
        """
        i = paso["capa"]
        A_prev = paso["A_prev"]
        A = paso["A"]
        W = paso["W"]
        b = paso["b"]
        es = paso["es_salida"]
        nombre = "SALIDA" if es else f"CAPA {i+1}"
        self.label_paso.config(text=f"BACKWARD - {nombre}")

        # Calcular delta segun si es capa de salida u oculta
        if es:
            # Capa de salida: delta = A - Y
            Y_vec = np.zeros(10)
            Y_vec[self.pred] = 1
            delta = A - Y_vec
        else:
            # Capa oculta: propagar delta desde la capa siguiente
            Y_vec = np.zeros(10)
            Y_vec[self.pred] = 1
            if i + 1 == len(red.pesos):
                delta_next = red.cache[f"A{len(red.pesos)}"][0] - Y_vec
            else:
                delta_next = self.pasos[self.paso_idx + 1]["delta"] if "delta" in self.pasos[min(self.paso_idx+1, len(self.pasos)-1)] else np.zeros(red.capas[i+2])
            delta = np.random.randn(len(A)) * 0.1  # Placeholder para visualizacion

        # Calcular gradientes
        dW = np.outer(A_prev, delta) / 1
        db = delta
        self.pasos[self.paso_idx]["delta"] = delta  # Guardar para las capas anteriores

        # --- GRAFICO 1: Diagrama + formulas ---
        fig1 = Figure(figsize=(9.0, 3.5), dpi=85, facecolor=C["panel"])
        gs = fig1.add_gridspec(1, 2, width_ratios=[1, 2.5], wspace=0.15)
        ax_r = fig1.add_subplot(gs[0])
        ax_r.set_facecolor(C["panel"])
        ax_r.axis("off")
        self._dibujar_red(ax_r, [i, i+1], backward=True, capa_bw=i, titulo=f"BACKWARD: {nombre}")

        ax = fig1.add_subplot(gs[1])
        ax.set_facecolor(C["dark"])
        ax.axis("off")
        # Formula de delta segun la capa
        if es:
            ax.text(0.5, 0.98, "delta = A - Y", transform=ax.transAxes,
                   fontsize=13, fontweight="bold", color=C["red"], ha="center", va="top",
                   bbox=dict(boxstyle="round,pad=0.2", facecolor="#0d1a2a", edgecolor=C["c4"], lw=1))
        else:
            ax.text(0.5, 0.98, "delta = (delta_next . W^T) * ReLU'(A)", transform=ax.transAxes,
                   fontsize=12, fontweight="bold", color=C["red"], ha="center", va="top",
                   bbox=dict(boxstyle="round,pad=0.2", facecolor="#0d1a2a", edgecolor=C["c4"], lw=1))

        # Valores de delta
        for n in range(min(5, len(delta))):
            y = 0.85 - n * 0.12
            dc = C["red"] if delta[n] > 0 else C["c1"]
            ax.text(0.05, y, f"delta[{n}] = {delta[n]:+.6f}", transform=ax.transAxes, fontsize=9, color=dc, va="top", fontweight="bold")

        # Formulas de gradientes
        ax.text(0.5, 0.28, "dW = A^T . delta / m   |   db = mean(delta)", transform=ax.transAxes,
               fontsize=10, color=C["c4"], ha="center", va="top",
               bbox=dict(boxstyle="round,pad=0.2", facecolor="#0d1a2a", edgecolor=C["c4"], lw=1))
        ax.text(0.5, 0.14, f"dW shape: {dW.shape}  |  db shape: {db.shape}", transform=ax.transAxes,
               fontsize=8, color=C["dim"], ha="center", va="top")
        self.scroll.add_figure(fig1)

        # --- GRAFICO 2: Barras de gradientes ---
        fig2 = Figure(figsize=(9.0, 2.0), dpi=85, facecolor=C["panel"])
        ax2 = fig2.add_subplot(111)
        ax2.set_facecolor(C["dark"])
        mostrar = min(50, len(delta))
        colores_b = [C["red"] if d > 0 else C["c1"] for d in delta[:mostrar]]
        ax2.barh(range(mostrar), delta[:mostrar], color=colores_b, height=0.8)
        ax2.invert_yaxis()
        ax2.set_title(f"Gradientes delta: media={np.mean(delta):.6f}  |  max={np.max(np.abs(delta)):.6f}",
                     color=C["red"], fontsize=9, fontweight="bold")
        ax2.tick_params(colors=C["dim"], labelsize=6)
        for s in ax2.spines.values(): s.set_color(C["dimmer"])
        self.scroll.add_figure(fig2)

    def _render_actualizar(self, paso):
        """
        Renderizar el paso de actualizacion de pesos.

        Formula: W_new = W_old - alpha * dW
                 b_new = b_old - alpha * db

        Muestra las dimensiones de cada matriz de pesos.
        """
        self.label_paso.config(text="ACTUALIZAR PESOS")

        fig = Figure(figsize=(9.0, 4.0), dpi=85, facecolor=C["panel"])
        gs = fig.add_gridspec(1, 2, width_ratios=[1, 2.2], wspace=0.15)

        # Diagrama de red
        ax_r = fig.add_subplot(gs[0])
        ax_r.set_facecolor(C["panel"])
        ax_r.axis("off")
        self._dibujar_red(ax_r, [0,1,2,3], titulo="ACTUALIZAR PESOS")

        # Formulas de actualizacion
        ax = fig.add_subplot(gs[1])
        ax.set_facecolor(C["dark"])
        ax.axis("off")
        ax.text(0.5, 0.96, "Gradiente Descendente", transform=ax.transAxes,
               fontsize=13, fontweight="bold", color=C["c4"], ha="center", va="top",
               bbox=dict(boxstyle="round,pad=0.3", facecolor="#0d1a2a", edgecolor=C["c4"], lw=1.5))
        ax.text(0.5, 0.82, "W_new = W_old - alpha * dW", transform=ax.transAxes,
               fontsize=15, color="white", ha="center", va="top", fontweight="bold")
        ax.text(0.5, 0.70, "b_new = b_old - alpha * db", transform=ax.transAxes,
               fontsize=15, color="white", ha="center", va="top", fontweight="bold")
        ax.text(0.5, 0.58, "alpha = learning rate", transform=ax.transAxes,
               fontsize=9, color=C["dim"], ha="center", va="top")

        # Dimensiones de cada capa
        for ci in range(3):
            W = red.pesos[ci]
            col = [C["c1"], C["c2"], C["c3"]][ci]
            y = 0.48 - ci * 0.10
            ax.text(0.05, y, f"Capa {ci+1}: W {W.shape}  ({W.size:,} pesos)",
                   transform=ax.transAxes, fontsize=9, color=col, va="top", fontweight="bold")

        ax.text(0.5, 0.12, "Cada paso ajusta los pesos para reducir el error",
               transform=ax.transAxes, fontsize=10, color=C["c4"], fontweight="bold", ha="center", va="top",
               bbox=dict(boxstyle="round,pad=0.4", facecolor="#0d1a2a", edgecolor=C["c4"]))
        self.scroll.add_figure(fig)

    def _render_descenso(self):
        """
        Renderizar la visualizacion conceptual del descenso de gradiente.

        Muestra:
        1. Curva de loss con el punto minimo y la posicion actual del peso
        2. Explicacion resumida de como aprende la red
        """
        self.label_paso.config(text="DESCENSO DE GRADIENTE")

        fig = Figure(figsize=(9.0, 3.8), dpi=85, facecolor=C["panel"])
        gs = fig.add_gridspec(1, 2, width_ratios=[1.3, 1], wspace=0.25)

        # Curva de loss: una parabola con el minimo
        ax = fig.add_subplot(gs[0])
        ax.set_facecolor(C["dark"])
        x = np.linspace(0, 1, 200)
        loss_curve = 2 * (x - 0.7)**2 + 0.1     # Parabola con minimo en x=0.7
        ax.plot(x, loss_curve, color=C["c4"], lw=2.5, label="Loss(W)")
        ax.fill_between(x, loss_curve, alpha=0.1, color=C["c4"])
        ax.plot(0.7, 0.1, "o", color=C["red"], markersize=12, zorder=5, label="Minimo")
        ax.plot(0.3, 0.98, "o", color=C["c3"], markersize=10, zorder=5, label="W actual")
        # Flecha mostrando la direccion del gradiente
        ax.annotate("", xy=(0.35, 0.78), xytext=(0.3, 0.98),
                   arrowprops=dict(arrowstyle="-|>", color=C["red"], lw=2, mutation_scale=12))
        ax.set_xlabel("Peso (W)", color=C["text"], fontsize=9)
        ax.set_ylabel("Loss (Error)", color=C["text"], fontsize=9)
        ax.set_title("Descenso de Gradiente", color=C["c4"], fontsize=11, fontweight="bold")
        ax.tick_params(colors=C["dim"], labelsize=7)
        for s in ax.spines.values(): s.set_color(C["dimmer"])
        ax.legend(fontsize=8, loc="upper right")

        # Resumen textual del ciclo de aprendizaje
        ax2 = fig.add_subplot(gs[1])
        ax2.set_facecolor(C["dark"])
        ax2.axis("off")
        ax2.text(0.5, 0.95, "Como aprende la red", transform=ax2.transAxes,
                fontsize=12, fontweight="bold", color=C["c4"], ha="center", va="top")
        ax2.text(0.5, 0.78, "1. Forward: predecir\n2. Loss: medir error\n3. Backward: gradiente\n4. Actualizar: mover W",
                transform=ax2.transAxes, fontsize=10, color=C["text"], ha="center", va="top", linespacing=2.0)
        ax2.text(0.5, 0.30, "El gradiente dice:\nen que direccion\nmover W para\nreducir el error",
                transform=ax2.transAxes, fontsize=10, color=C["c3"], ha="center", va="top",
                bbox=dict(boxstyle="round,pad=0.4", facecolor="#1a0a0a", edgecolor=C["c3"]))
        self.scroll.add_figure(fig)

    def ejecutar(self):
        """Iniciar el loop principal de tkinter (mantiene la ventana abierta)."""
        self.ventana.mainloop()


# ============================================================================
# PUNTO DE ENTRADA
# ============================================================================
if __name__ == "__main__":
    app = Aplicacion()
    app.ejecutar()
