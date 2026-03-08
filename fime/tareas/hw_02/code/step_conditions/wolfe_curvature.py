"""
Wolfe Curvature Condition (Condición de Curvatura de Wolfe)
===========================================================

La condición de curvatura de Wolfe (segunda condición de Wolfe) asegura que
el tamaño de paso no sea demasiado pequeño, requiriendo que la pendiente
en el nuevo punto sea suficientemente mayor que en el punto actual.

NOTA: Para ser una condición válida de line search, debe combinarse con
la condición de Armijo (descenso suficiente). Esta implementación incluye
ambas condiciones.

Las condiciones se satisfacen cuando AMBAS se cumplen:
    1) f(x_k + alpha * p_k) <= f(x_k) + c1 * alpha * grad(f(x_k))^T * p_k  (Armijo)
    2) grad(f(x_k + alpha * p_k))^T * p_k >= c2 * grad(f(x_k))^T * p_k     (Curvatura)

Donde:
    - x_k: punto actual
    - alpha: tamaño de paso (step size)
    - p_k: dirección de descenso
    - c1: constante de Armijo (típicamente c1 = 1e-4)
    - c2: constante de curvatura (típicamente c2 ∈ (c1, 1), comúnmente c2 = 0.9)
    - grad(f(x)): gradiente de f en x

Referencias:
    - Nocedal & Wright, "Numerical Optimization", Chapter 3
"""

import numpy as np


def wolfe_curvature_cond(func, xk, alpha, pk, c1=1e-4, c2=0.9):
    """
    Evalúa las condiciones de Wolfe (Armijo + Curvatura).

    Parameters
    ----------
    func : Function
        Objeto función con métodos eval() y diff() para evaluar f(x) y grad(f(x))
    xk : np.ndarray
        Punto actual en el espacio de búsqueda
    alpha : float
        Tamaño de paso propuesto (alpha > 0)
    pk : np.ndarray
        Dirección de descenso (debe satisfacer grad(f(x_k))^T * p_k < 0)
    c1 : float, optional
        Constante de Armijo, por defecto 1e-4
    c2 : float, optional
        Constante de curvatura de Wolfe, por defecto 0.9.

    Returns
    -------
    bool
        True si ambas condiciones se satisfacen, False en caso contrario
    """
    # Calcular el nuevo punto
    x_next = xk + (alpha * pk)
    
    # Evaluar función en ambos puntos
    fk = func.eval(xk)
    fk_next = func.eval(x_next)
    
    # Obtener gradientes
    grad_xk = func.diff(xk)
    grad_next = func.diff(x_next)
    
    # Derivada direccional en punto actual
    pendiente = np.dot(grad_xk, pk)
    
    # Condición 1: Armijo (descenso suficiente)
    cond_armijo = fk_next <= fk + c1 * alpha * pendiente
    
    # Condición 2: Curvatura de Wolfe
    pendiente_next = np.dot(grad_next, pk)
    cond_curvatura = pendiente_next >= c2 * pendiente
    
    return bool(cond_armijo and cond_curvatura)
