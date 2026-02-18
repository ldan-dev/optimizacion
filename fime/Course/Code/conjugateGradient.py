import numpy as np
import matplotlib.pyplot as plt

# Clase que implementa el algoritmo de Gradiente Conjugado para resolver sistemas lineales Ax = b
class conjugateGradient:
    def __init__(self, A, b, tol=1e-9):
        # A: matriz simétrica definida positiva
        # b: vector del lado derecho
        # tol: tolerancia para convergencia
        self.A = A
        self.b = b
        self.tol = tol

    # Evalúa la función objetivo: f(x) = 0.5*x^T*A*x - b^T*x
    def func_eval(self, x):
        return np.dot(x, np.dot(self.A, x)) - np.dot(self.b, x)

    # Calcula el gradiente: ∇f(x) = A*x - b
    def grad_eval(self, x):
        return np.dot(self.A, x) - self.b

    def optimize(self, x_0=None, max_iter=None):
        if x_0 is None:
            x_0 = np.zeros(len(self.b))
        if max_iter is None:
            # Máximo de iteraciones = 2 * dimensión del problema
            self.max_iter = 2*len(self.b)

        x = x_0
        g = self.grad_eval(x)  # Gradiente inicial
        p = -g  # Dirección de búsqueda inicial (opuesta al gradiente)
        r_old = np.dot(g, g)  # Norma cuadrada del gradiente

        self.path = np.array([x])
        self.f_path = np.array(self.func_eval(x))

        for i in range(self.max_iter):
            # Criterio de convergencia: si la norma del gradiente es menor que la tolerancia
            if np.sqrt(r_old) < self.tol:
                break

            # Paso 1: Calcular el tamaño de paso óptimo (alpha)
            Ap = np.dot(self.A, p)
            a = r_old/np.dot(p,Ap)  # alpha = (g^T*g) / (p^T*A*p)
            
            # Paso 2: Actualizar la solución y el gradiente
            x = x + a*p
            g = g + a*Ap  # Actualización rápida del gradiente

            # Paso 3: Calcular beta (coeficiente de conjugación)
            r_new = np.dot(g, g)
            b = r_new/r_old  # beta = (g_new^T*g_new) / (g_old^T*g_old)
            r_old = r_new

            # Paso 4: Actualizar la dirección de búsqueda conjugada
            p = p - b*Ap  # p_new = -g_new + beta*p_old

            self.path = np.vstack([self.path, x])
            self.f_path = np.append(self.f_path, self.func_eval(x))

        return x, self.func_eval(x)



    # Visualiza el paisaje de la función y la trayectoria de optimización en 2D
    def plot2D(self, xlim, ylim):
        # Crear malla de puntos en el dominio
        x = np.linspace(xlim[0], xlim[1], 400)
        y = np.linspace(ylim[0], ylim[1], 400)
        X, Y = np.meshgrid(x, y)

        # Convertir la malla a pares de coordenadas (x, y)
        XX = np.column_stack((X.ravel(), Y.ravel()))

        # Evaluar la función en cada punto de la malla
        Z = []
        for xx in XX:
            Z.append(self.func_eval(xx))

        # Redimensionar los valores para obtener la matriz de contorno
        Z = np.reshape(Z, [400, 400])

        # Crear gráfico de contorno con 20 niveles de contorno
        plt.figure(figsize=(8, 6))
        contour = plt.contour(X, Y, Z, 20, cmap='viridis')
        plt.colorbar(contour)
        
        # Dibujar la trayectoria de optimización en rojo
        plt.plot(self.path[:, 0], self.path[:, 1], color='red', linewidth=2, label='Optimization Path')
        # Marcar todos los puntos visitados en rojo
        plt.scatter(self.path[:, 0], self.path[:, 1], color='red', s=50, label='Markers')
        # Marcar el punto inicial en azul
        plt.scatter(self.path[0, 0], self.path[0, 1], color='blue', s=50, label='Markers')
        plt.title('Landscape Contour and Optimization path')
        plt.xlabel('x_0')
        plt.ylabel('x_1')
        plt.show()

lim = [0, 1]
b = 3*np.random.rand(2)  # Vector b aleatorio
c = 2*np.random.rand(2) - 1  # Vector auxiliar para construir A
# Construir matriz A simétrica y definida positiva: A = 2*I + c*c^T
A = 2*np.identity(2) + np.dot(np.transpose(c), c)

# Punto inicial aleatorio dentro de los límites
x_ini = lim[1]*(2*np.random.rand(2) - 1) + lim[0]
# Crear instancia del optimizador con tolerancia muy pequeña
cG = conjugateGradient(A, b, tol=1e-32)
# Resolver el problema
x_opt, f_opt = cG.optimize()

# Mostrar resultados
print(f"Optimal: {x_opt}\t f(x) {f_opt}")
# Visualizar el proceso de optimización
cG.plot2D(4*(2*np.array(lim)-1), 4*(2*np.array(lim)-1))
