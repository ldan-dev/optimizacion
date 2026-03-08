"""
LEONARDO DANIEL AVIÑA NERI
Fecha: 22/02/2026  (dd/mm/aaaa)
MAJOR: LIDIA
Universidad de Guanajuato - Campus Irapuato-Salamanca
Email: ld.avinaneri@ugto.mx
UDA:
DESCRIPTION:
"""

from functions import *
from gradient_descend import GradientDescent
import pandas as pd  # export/import table to csv
import numpy as np


class Table:
    """
    Class table for a specific function

    - function to evaluate
    - dim: n. dimensions
    - x_star: valor del mínimo real
    - step_conditions: lista de nombres de condiciones de paso
    - directions: lista de direcciones de descenso
    - n: number of runs

    | Step Condition | Direction | Accuracy (MSE) | Performance (mean k) |
    |---:|---:|---:|---:|
    | armijo | dg | ... | ... |
    | armijo | newton | ... | ... |
    | wolfe_descent | dg | ... | ... |
    | ... | ... | ... | ... |
    """

    def __init__(
        self,
        function: Function,
        dim: int,
        x_star: float,
        step_conditions=["armijo", "wolfe_descent", "wolfe_curvature", "wolfe_strong", "goldstein"],
        directions=["dg", "newton"],
        n=30,
        max_it=10000,
        step_size=1.0,
    ):
        self.function = function
        self.dim = dim
        self.x_star = (
            x_star  # valor real del mínimo (escalar, e.g. 0 para esfera, 1 para rosen)
        )
        self.step_conditions = step_conditions  # 5 condiciones de paso
        self.directions = directions  # 2 direcciones de descenso
        self.n = n
        self.max_it = max_it
        self.step_size = step_size  # step_size inicial para line search

        # Total de combinaciones: step_conditions × directions
        self.n_combos = len(self.step_conditions) * len(self.directions)
        self.accuracy = np.zeros(self.n_combos)
        self.performance = np.zeros(self.n_combos)

        self.tab = None  # se llena después de solve()

    def solve(self, verbose=False):
        """
        Ejecuta el experimento completo:
        Para cada combinación (condición de paso, dirección), corre n veces y calcula accuracy y performance.
        """
        combo_idx = 0
        combo_labels = []  # para guardar (cond, dir) de cada fila
        
        for cond in self.step_conditions:
            for direction in self.directions:
                ks = np.zeros(self.n)  # iteraciones por corrida
                xs = np.zeros((self.n, self.dim))  # soluciones encontradas

                grad_des = GradientDescent(
                    self.function, 
                    cond_step=cond, 
                    descent_dir=direction,
                    max_it=self.max_it, 
                    step_size=self.step_size
                )

                for i in range(self.n):
                    s_point = np.random.uniform(-5, 5, size=self.dim)
                    xi, ki = grad_des.solve(s_point) # type: ignore

                    ks[i] = ki + 1  # ki es 0-indexed, sumamos 1
                    xs[i] = xi if np.all(np.isfinite(xi)) else np.full(self.dim, np.nan)

                self.performance[combo_idx] = ks.mean()
                self.accuracy[combo_idx] = self._mse(xs)
                combo_labels.append((cond, direction))

                if verbose:
                    print(
                        f"  cond={cond:18s} | dir={direction:8s} | MSE={self.accuracy[combo_idx]:.4e} | mean(k)={self.performance[combo_idx]:.1f}"
                    )
                
                combo_idx += 1

        # Construir DataFrame de resultados
        self.tab = pd.DataFrame({
                "Step Condition": [c[0] for c in combo_labels],
                "Direction": [c[1] for c in combo_labels],
                "Accuracy (MSE)": self.accuracy,
                "Performance (mean k)": self.performance,
            })

        return self.tab

# dime, la funcion _mse() si calcula con la regla l2 ? no estoy seguro si asi se dice
    def _mse(self, xs: np.ndarray) -> float:
        """
        Mean Squared Error entre las soluciones encontradas y el mínimo real x*.
        xs: array de shape (n, dim) con las n soluciones.
        x_star: valor escalar del mínimo (se expande a vector de dim).
        """
        x_true = np.full(self.dim, self.x_star)  # e.g. [0,0,...,0] o [1,1,...,1]
        # Para cada corrida: MSE = mean((xi - x*)^2) promediado sobre dimensiones
        # Luego promediamos sobre las n corridas
        valid = np.all(np.isfinite(xs), axis=1)
        if not np.any(valid):
            return np.inf
        errors = np.mean((xs[valid] - x_true) ** 2, axis=1)  # MSE por corrida
        return np.mean(errors)  # promedio sobre corridas

    def export_table(self, path: str):
        """Exporta la tabla de resultados a CSV"""
        if self.tab is not None:
            self.tab.to_csv(path, index=False)
            print(f"Tabla exportada a {path}")
        else:
            print("Error: primero ejecuta solve()")

    def __str__(self):
        """Representación como string de la tabla"""
        if self.tab is not None:
            return self.tab.to_string(index=False)
        return "Tabla vacía — ejecuta solve() primero"


def main():
    """Docstring for main"""
    np.random.seed(42)

    step_conds = ["armijo", "wolfe_descent", "wolfe_curvature", "wolfe_strong", "goldstein"]
    dirs = ["dg", "newton"]

    # Esfera: mínimo en x* = [0, 0]
    func = Func_Sphere()
    t = Table(func, dim=2, x_star=0, step_conditions=step_conds, directions=dirs)
    print("=== Función Esfera, dim=2 ===")
    t.solve(verbose=True)
    print(t)
    t.export_table("esfera_dim2.csv")
    print()

    # Cigarro: mínimo en x* = [0, 0]
    func2 = Func_Cigarro()
    t2 = Table(func2, dim=2, x_star=0, step_conditions=step_conds, directions=dirs)
    print("=== Función Cigarro, dim=2 ===")
    t2.solve(verbose=True)
    print(t2)
    t2.export_table("cigarro_dim2.csv")


if __name__ == "__main__":
    main()
