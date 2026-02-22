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
import pandas as pd
import numpy as np


class table:
    """
    Class table for a specific function

    - function to evaluate
    - dim: n. dimensions
    - x_: array of real min values
    - alphas: array of learning rates to use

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
        x_: np.ndarray,
        alphas=np.array([1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3]),
    ):
        self.function = function
        self.dim = dim
        self.x_ = x_
        self.alphas = alphas


def main():
    """Docstring for main"""


# functions here


if __name__ == "__main__":
    main()
