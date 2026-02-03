import numpy as np
import matplotlib.pyplot as plt

class SimulatedAnnealing:
    def __init__(self, func_eval, temp_func, neig_gen):
        """
        Line search Method initialization
        :param func_eval: Objective function evaluation function
        :param grad_eval: Gradient evaluation function
        :param hess_eval: Hessian evaluation function
        :param max_iter: Maximum iteration number
        :param tol: Convergence tolerance
        """
        self.func = func_eval
        self.temp = temp_func
        self.neig = neig_gen

    def optimize(self, x_0=None, max_iter=10000, T_init=5000):
        """
        Executes Conjugate Gradient
        :param x_0: Initial guess
        :return: x that minimize the objective function
        """

        x = x_0
        f = self.func(x)
        T = T_init
        self.path = np.array([x])
        self.f_path = np.array(f)

        self.best_x = x
        self.best_f = f
        self.Temp = T

        for i in range(max_iter):
            if T < 0.00001:
                break

            x_ = self.neig(x)
            f_ = self.func(x_)
            df = f_ - f

            if df < 0:
                x = x_
                f = f_
                self.path = np.vstack([self.path, x])
                self.f_path = np.append(self.f_path, f)

                self.best_x = x
                self.best_f = f
            else:
                gibs = -df/T
                if np.random.rand(1) < np.exp(gibs):
                    x = x_
                    f = f_
                    self.path = np.vstack([self.path, x])
                    self.f_path = np.append(self.f_path, f)

            T = self.temp(T, i)

        return self.best_x, self.best_f


    def plot2D(self, xlim, ylim):
        x = np.linspace(xlim[0], xlim[1], 400)
        y = np.linspace(ylim[0], ylim[1], 400)
        X, Y = np.meshgrid(x, y)

        # Evaluate the function on the grid
        XX = np.column_stack((X.ravel(), Y.ravel()))

        Z = []
        for xx in XX:
            Z.append(self.func(xx))

        Z = np.reshape(Z, [400, 400])

        # Create the contour plot
        plt.figure(figsize=(8, 6))
        contour = plt.contour(X, Y, Z, 20, cmap='viridis')  # Use contourf for filled contours
        plt.colorbar(contour)
        plt.plot(self.path[:, 0], self.path[:, 1], color='red', linewidth=2, label='Optimization Path')
        plt.scatter(self.path[:, 0], self.path[:, 1], color='red', s=50, label='Markers')
        plt.scatter(self.path[0, 0], self.path[0, 1], color='blue', s=50, label='Markers')
        plt.scatter(self.best_x[0], self.best_x[1], color='green', s=50, label='Markers')
        plt.title('Landscape Contour and Optimization path')
        plt.xlabel('x_0')
        plt.ylabel('x_1')
        plt.show()


def func(x):
    return 100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2
    #return np.dot((x - 3), (x - 3))

def temp(T, k):
    return T * 0.99

def neig(x):
    return x + 0.2*(2*np.random.rand(len(x)) - 1)

lim = [-10,10]
x = 10*(2*np.random.rand(2) - 1)
#x = np.zeros(2)

x_ini = lim[1]*(2*np.random.rand(2) - 1) + lim[0]
SA = SimulatedAnnealing(func, temp, neig)
x_opt, f_opt = SA.optimize(x, max_iter=10000, T_init=5000)

print(f"Optimal: {x_opt}\t f(x) {f_opt}")
SA.plot2D(lim, lim)
