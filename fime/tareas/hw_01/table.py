"""
LEONARDO DANIEL AVIÑA NERI
Fecha: 22/02/2026  (dd/mm/aaaa)
MAJOR: LIDIA
Universidad de Guanajuato - Campus Irapuato-Salamanca
Email: ld.avinaneri@ugto.mx
UDA:
DESCRIPTION:
"""

from function import Function

from func_sphere import Func_Sphere
from func_cigarro import Func_Cigarro
from func_rosen import Func_Rosen
from gradient_descend import GradientDescent
import pandas as pd  # export/import table to csv
import numpy as np


class Table:
    """
    Class table for a specific function

    - function to evaluate
    - dim: n. dimensions
    - x_: array of real min values
    - alphas: array of learning rates to use
    - n: number of runs

    | alpha | Accuracy (MSE) | Performance (mean (k) ) |
    |---:|---:|---:|
    | 0.01 | ... | ... |
    | 0.11 | ... | ... |
    | 0.21 | ... | ... |
    | 0.31 | ... | ... |
    | 0.41 | ... | ... |
    | 0.51 | ... | ... |
    | 0.61 | ... | ... |
    | 0.71 | ... | ... |
    | 0.81 | ... | ... |
    | 0.91 | ... | ... |
    """

    def __init__(
        self,
        function: Function,
        dim: int,
        x_star: float,
        alphas=np.array([1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3]),
        n=30,
        max_it=10000,
    ):
        self.function = function
        self.dim = dim
        self.x_star = (
            x_star  # valor real del mínimo (escalar, e.g. 0 para esfera, 1 para rosen)
        )
        self.alphas = alphas  # 10 alphas
        self.n = n
        self.max_it = max_it

        self.accuracy = np.zeros(len(self.alphas))  # MSE por alpha
        self.performance = np.zeros(len(self.alphas))  # mean(k) por alpha

        self.tab = None  # se llena después de solve()

    def solve(self, verbose=False):
        """
        Ejecuta el experimento completo:
        Para cada alpha, corre n veces el gradient descent y calcula accuracy y performance.
        """
        for j, a in enumerate(self.alphas):
            ks = np.zeros(self.n)  # iteraciones por corrida
            xs = np.zeros((self.n, self.dim))  # soluciones encontradas

            grad_des = GradientDescent(self.function, alpha=a, max_it=self.max_it)

            for i in range(self.n):
                s_point = np.random.uniform(-1, 1, size=self.dim)
                # s_point = np.random.random() * 2 -1
                xi, ki = grad_des.solve(s_point) # type: ignore

                ks[i] = ki + 1  # ki es 0-indexed, sumamos 1
                xs[i] = xi if np.all(np.isfinite(xi)) else np.full(self.dim, np.nan)

            self.performance[j] = ks.mean()
            self.accuracy[j] = self._mse(xs)

            if verbose:
                print(
                    f"  a={a:.1e} | MSE={self.accuracy[j]:.4e} | mean(k)={self.performance[j]:.1f}"
                )

        # Construir DataFrame de resultados
        self.tab = pd.DataFrame({
                "alpha": self.alphas,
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

    # Esfera: mínimo en x* = [0, 0]
    func = Func_Sphere()
    t = Table(func, dim=2, x_star=0)
    print("=== Función Esfera, dim=2 ===")
    t.solve(verbose=True)
    print(t)
    t.export_table("esfera_dim2.csv")
    print()

    # Cigarro: mínimo en x* = [0, 0]
    func2 = Func_Cigarro()
    t2 = Table(func2, dim=2, x_star=0)
    print("=== Función Cigarro, dim=2 ===")
    t2.solve(verbose=True)
    print(t2)
    t2.export_table("cigarro_dim2.csv")


if __name__ == "__main__":
    main()
