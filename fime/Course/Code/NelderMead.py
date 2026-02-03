import numpy as np
import matplotlib.pyplot as plt

class NelderMead:
    def __init__(self, func_eval, alpha=1, gamma=0.5, rho=0.25, sigma=0.5, tol=1e-6):
        """

        :param func_eval: Objective function evaluation function
        :param alpha:
        :param gamma:
        :param rho:
        :param sigma:
        :param tol: Convergence tolerance
        """
        self.func = func_eval
        self.alpha = alpha
        self.gamma = gamma
        self.rho = rho
        self.sigma = sigma
        self.tol = tol

    def optimize(self, x_0, max_iter=10000):
        """

        :param x_0: Initial guess
        :param max_iter:
        :return: x that minimize the objective function
        """

        n = len(x_0)
        simplex = np.zeros((n + 1, n))
        simplex[0] = x_0

        for i in range(1, n + 1):
            x = np.copy(x_0)
            x[i - 1] = x[i - 1] + 0.5 if x[i - 1] != 0 else 0.0025
            simplex[i] = x

        f_values = [self.func(x) for x in simplex]

        # Order simplex points
        indices = np.argsort(f_values)
        simplex = simplex[indices]
        f_values = np.array(f_values)[indices]

        self.path = np.array([simplex])
        self.f_path = np.array([f_values])

        self.best_x = np.array([simplex[0, :]])
        self.best_f = np.array(f_values[0])

        for i in range(max_iter):
            # Compute centroid of the best n points
            centroid = np.mean(simplex[:-1], axis=0)

            # Reflection
            xr = centroid + self.alpha * (centroid - simplex[-1])
            fr = self.func(xr)

            if f_values[0] <= fr < f_values[-2]:
                simplex[-1] = xr
                f_values[-1] = fr
            elif fr < f_values[0]:
                # Expansion
                xe = centroid + self.gamma * (xr - centroid)
                fe = self.func(xe)
                if fe < fr:
                    simplex[-1] = xe
                    f_values[-1] = fe
                else:
                    simplex[-1] = xr
                    f_values[-1] = fr
            else:
                # Contraction
                xc = centroid + self.rho * (simplex[-1] - centroid)
                fc = self.func(xc)
                if fc < f_values[-1]:
                    simplex[-1] = xc
                    f_values[-1] = fc
                else:
                    # Shrink
                    for i in range(1, len(simplex)):
                        simplex[i] = simplex[0] + self.sigma * (simplex[i] - simplex[0])
                    f_values = [self.func(x) for x in simplex]

            # Order simplex points
            indices = np.argsort(f_values)
            simplex = simplex[indices]
            f_values = np.array(f_values)[indices]

            self.path = np.append(self.path, [simplex], axis=0)
            self.f_path = np.vstack([self.f_path, f_values])

            self.best_x = np.vstack([self.best_x, simplex[0]])
            self.best_f = np.append(self.best_f, f_values[0])

            # Check for convergence
            if np.max(np.abs(simplex[0] - simplex[1:])) < self.tol:
                return simplex[0], f_values[0]

        return simplex[0], f_values[0]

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
        plt.plot(self.best_x[:, 0], self.best_x[:, 1], color='red', linewidth=2, label='Optimization Path')
        plt.scatter(self.best_x[:, 0], self.best_x[:, 1], color='red', s=50, label='Markers')
        plt.scatter(self.best_x[0, 0], self.best_x[0, 1], color='blue', s=50, label='Markers')
        plt.scatter(self.best_x[-1, 0], self.best_x[-1, 1], color='green', s=50, label='Markers')
        plt.title('Landscape Contour and Optimization path')
        plt.xlabel('x_0')
        plt.ylabel('x_1')
        plt.show()

    def plotSimplex2D(self, xlim, ylim):
        x = np.linspace(xlim[0], xlim[1], 400)
        y = np.linspace(ylim[0], ylim[1], 400)
        X, Y = np.meshgrid(x, y)

        # Evaluate the function on the grid
        XX = np.column_stack((X.ravel(), Y.ravel()))

        Z = []
        for xx in XX:
            Z.append(self.func(xx))

        Z = np.reshape(Z, [400, 400])

        iterations = self.path.shape[0]
        # Create the contour plot
        plt.figure(figsize=(8, 6))
        contour = plt.contour(X, Y, Z, 20, cmap='viridis')  # Use contourf for filled contours
        plt.colorbar(contour)
        for i in range(iterations):
            x = list(self.path[i, :, 0]) + [self.path[i, 0, 0]]
            y = list(self.path[i, :, 1]) + [self.path[i, 0, 1]]
            plt.plot(x, y, linewidth=2, label='Optimization Path')
        plt.scatter(self.best_x[0, 0], self.best_x[0, 1], color='blue', s=50, label='Markers')
        plt.scatter(self.best_x[-1, 0], self.best_x[-1, 0], color='green', s=50, label='Markers')
        plt.title('Landscape Contour and Optimization path')
        plt.xlabel('x_0')
        plt.ylabel('x_1')
        plt.show()


def func(x):
    return 100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2
    #return np.dot((x - 3), (x - 3))

lim = [-5,5]
x = 5*(2*np.random.rand(2) - 1)
#x = np.zeros(2)

simplex = NelderMead(func)
x_ini = lim[1]*(2*np.random.rand(2) - 1) + lim[0]
x_opt, f_opt = simplex.optimize(x_ini)

print(f"Optimal: {x_opt}\t f(x) {f_opt}")
# simplex.plot2D(lim, lim)
simplex.plotSimplex2D(lim, lim)
