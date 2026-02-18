import numpy as np
import matplotlib.pyplot as plt

class LineSearchMethod:
    def __init__(self, func_eval, grad_eval, hess_eval, cond, max_iter=1000, tol=1e-6, rho=0.8):
        """
        Line search Method initialization
        :param func_eval: Objective function evaluation function
        :param grad_eval: Gradient evaluation function
        :param hess_eval: Hessian evaluation function
        :param max_iter: Maximum iteration number
        :param tol: Convergence tolerance
        """
        self.func_eval = func_eval
        self.grad_eval = grad_eval
        self.hess_eval = hess_eval
        self.max_iter = max_iter
        self.cond = cond
        self.tol = tol
        self.rho = rho
        self.a = 1

    def optimize(self, x_0):
        """
        Executes Line Search Method
        :param x_0: Initial guess
        :return: x that minimize the objective function
        """
        x = x_0
        f = self.func_eval(x)
        self.path = np.array([x])
        self.f_path = np.array(f)

        for i in range(self.max_iter):
            G = self.grad_eval(x)
            H = self.hess_eval(x)

            #Solve linear eq. sys. (H * p = -G)
            try:
                p = np.linalg.solve(H, -G)
            except np.linalg.LinAlgError:
                # np.linalg.LinAlgError: print("Singular Hessian matrix. Unable to resolve")
                print("Singular Hessian matrix. Unable to resolve")
                return x
            x_k = x + self.a*p
            f_k = self.func_eval(x_k)

            #Step size backtrack
            if(self.cond(f_k, f, G)):
                x = x_k
                f = f_k
                self.path = np.vstack([self.path, x])
                self.f_path = np.append(self.f_path, f)
            else:
                self.a = self.rho*self.a

            if(np.linalg.norm(G) < self.tol or self.a < self.tol):
                return x, f

        return x, f

    def plot2D(self, xlim, ylim):
        x = np.linspace(xlim[0], xlim[1], 400)
        y = np.linspace(ylim[0], ylim[1], 400)
        X, Y = np.meshgrid(x, y)

        # Evaluate the function on the grid
        XX = np.column_stack((X.ravel(), Y.ravel()))

        Z = []
        for xx in XX:
            Z.append(self.func_eval(xx))

        Z = np.reshape(Z, [400, 400])

        # Create the contour plot
        plt.figure(figsize=(8, 6))
        contour = plt.contour(X, Y, Z, 20, cmap='viridis')  # Use contourf for filled contours
        plt.colorbar(contour)
        plt.plot(self.path[:, 0], self.path[:, 1], color='red', linewidth=2, label='Optimization Path')
        plt.scatter(self.path[:, 0], self.path[:, 1], color='red', s=50, label='Markers')
        plt.scatter(self.path[0, 0], self.path[0, 1], color='blue', s=50, label='Markers')
        plt.title('Landscape Contour and Optimization path')
        plt.xlabel('x_0')
        plt.ylabel('x_1')
        plt.show()



def func(x):
    return 100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2
    # return np.dot((x - 3), (x - 3))


def grad(x):
    grad = np.zeros(2)
    grad[0] = -400 * x[0] * (x[1] - x[0] ** 2) - 2 * (1 - x[0])
    grad[1] = 200 * (x[1] - x[0] ** 2)
    return grad
    # return 2 * (x - 3)


def hess(x):
    hess = np.zeros((2, 2))

    hess[0, 0] = 1200 * x[0] ** 2 - 400 * x[1] + 2
    hess[0, 1] = -400 * x[0]
    hess[1, 0] = -400 * x[0]
    hess[1, 1] = 200
    return hess
    # return 2*np.identity(2)


def ident(x):
    return np.identity(2)


def armijo(f_k, f, g):
    if f_k < f:
        return True
    return False

lim = [-20, 10]

x_ini = lim[1]*(2*np.random.rand(2) - 1) - lim[0]
lsm = LineSearchMethod(func, grad, hess, armijo)
x_opt, f_opt = lsm.optimize(x_ini)

print(f"Optimal: {x_opt}\t f(x) {f_opt}")
lsm.plot2D(np.array(lim), np.array(lim))


