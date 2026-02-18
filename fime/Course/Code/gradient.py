import numpy as np
import matplotlib.pyplot as plt
import sympy as sp

# ==========================================
# CLASE FUNCTION (Generalizada para R^n)
# ==========================================
class Function:
    def __init__(self, expression_str, var_names):
        """
        expression_str: La fórmula (ej: "x**2 + y**2 + z**2")
        var_names: Lista de nombres de variables (ej: ['x', 'y', 'z'])
        """
        self.var_names = var_names
        self.n_vars = len(var_names)
        
        # 1. Crear símbolos dinámicamente según la lista entregada
        # Si var_names=['x','y'], esto equivale a symbols('x y')
        self.vars = sp.symbols(var_names)
        
        # 2. Parsear la expresión matemática
        self.expr = sp.sympify(expression_str)
        
        # 3. Compilar la función principal para evaluación numérica
        # El *self.vars desempaqueta la lista de símbolos
        self.f_func = sp.lambdify(self.vars, self.expr, 'numpy')
        
        # 4. Calcular el Gradiente (Derivadas Parciales) para N variables
        # Esto genera una lista: [df/dx1, df/dx2, ..., df/dxn]
        self.grad_exprs = [sp.diff(self.expr, v) for v in self.vars]
        
        # 5. Compilar cada derivada parcial para uso numérico rápido
        self.grad_funcs = [sp.lambdify(self.vars, g, 'numpy') for g in self.grad_exprs]

    def eval(self, point):
        """
        Evalúa la función en un punto n-dimensional.
        point: array o lista con n coordenadas.
        """
        # El *point desempaqueta el array [1, 2] en argumentos (1, 2)
        return self.f_func(*point)

    def diff(self, point):
        """
        Calcula el gradiente en el punto (vector de derivadas).
        Retorna un array numpy de tamaño n.
        """
        # Evaluamos cada función de derivada parcial con las coordenadas del punto
        grad_vals = [f(*point) for f in self.grad_funcs]
        return np.array(grad_vals, dtype=float)

    def plot_2d(self, plot_obj, x_range=(-10, 10), y_range=(-10, 10)):
        """
        IMPORTANTE: Solo funciona si la función es de 2 variables.
        Si n > 2, no podemos graficar contornos 2D fácilmente.
        """
        if self.n_vars != 2:
            print(f"⚠️ Aviso: No se puede graficar contornos 2D para una función de {self.n_vars} variables.")
            return

        x = np.linspace(x_range[0], x_range[1], 100)
        y = np.linspace(y_range[0], y_range[1], 100)
        X, Y = np.meshgrid(x, y)
        
        # Evaluar en la malla (SymPy necesita desempaquetar)
        Z = self.f_func(X, Y)
        
        cp = plot_obj.ax.contour(X, Y, Z, levels=20, cmap='viridis')
        plot_obj.fig.colorbar(cp)

# ==========================================
# CLASE GRADIENT DESCENT (Agnóstica a dimensión)
# ==========================================
class GradientDescent:
    def __init__(self, learning_rate=0.01, max_iterations=1000, tol=1e-6):
        self.lr = learning_rate
        self.max_iter = max_iterations
        self.tol = tol
        self.path = []

    def solve(self, func_obj, start_point):
        # Convertimos a array numpy para poder hacer operaciones vectoriales
        xk = np.array(start_point, dtype=float)
        
        # Verificación de seguridad
        if len(xk) != func_obj.n_vars:
            raise ValueError(f"El punto de inicio tiene dim {len(xk)}, pero la función espera {func_obj.n_vars}")

        self.path = [xk.copy()]

        for k in range(self.max_iter):
            # 1. Calculamos gradiente (vector n-dimensional)
            grad = func_obj.diff(xk)
            
            # 2. Actualizamos (NumPy maneja la resta de vectores automáticamente)
            # x_new = x_old - alpha * grad
            xk_new = xk - self.lr * grad
            
            self.path.append(xk_new.copy())
            
            # 3. Criterio de parada (Norma del vector)
            if np.linalg.norm(xk_new - xk) < self.tol:
                print(f"Convergió en iteración {k}")
                break
            
            xk = xk_new
            
        return xk

    def plot_2d(self, plot_obj):
        """
        Dibuja el camino proyectado en 2D (toma las primeras 2 coordenadas).
        """
        path = np.array(self.path)
        
        # Solo dibujamos si hay al menos 2 dimensiones para mostrar
        if path.shape[1] >= 2:
            plot_obj.ax.plot(path[:, 0], path[:, 1], 'r-x', label='Descenso', markersize=4)
            plot_obj.ax.plot(path[0, 0], path[0, 1], 'bo', label='Inicio')
            plot_obj.ax.plot(path[-1, 0], path[-1, 1], 'go', label='Fin')
            plot_obj.ax.legend()

# ==========================================
# CLASE PLOT (Canvas)
# ==========================================
class Plot:
    def __init__(self):
        self.fig = None
        self.ax = None

    def canvas(self):
        self.fig, self.ax = plt.subplots(figsize=(8, 6))
        self.ax.set_title("Optimización (Proyección 2D)")
        self.ax.set_xlabel("Var 1")
        self.ax.set_ylabel("Var 2")
        self.ax.grid(True, linestyle='--', alpha=0.6)

    def show(self):
        plt.show()

# ==========================================
# PRUEBA EN 3 DIMENSIONES (R^3)
# ==========================================
if __name__ == "__main__":
    # 1. Definimos una función en 3D: f(x,y,z) = x^2 + y^2 + z^2
    # El mínimo debería estar en (0,0,0)
    vars_list = ['x', 'y', 'z']
    formula_3d = "x**2 + y**2 + z**2" 
    
    # Instanciamos la función genérica
    f3 = Function(formula_3d, vars_list)
    
    # 2. Solver
    gd = GradientDescent(learning_rate=0.1)
    
    # Punto de inicio en 3D
    start_point = [5, 5, 5] 
    
    print(f"Iniciando optimización en R^{len(vars_list)}...")
    optimo = gd.solve(f3, start_point)
    
    print(f"Mínimo encontrado: {optimo}")
    print(f"Valor real esperado: [0. 0. 0.]")

    # 3. Gráfico (Opcional, solo para ver comportamiento 2D de un problema 3D)
    # Nota: No mostrará contornos porque la función detecta que n=3
    p = Plot()
    p.canvas()
    f3.plot_2d(p)   # Esto imprimirá la advertencia y no dibujará fondo
    gd.plot_2d(p)   # Esto dibujará la trayectoria de x y y (la z se ignora visualmente)
    p.show()