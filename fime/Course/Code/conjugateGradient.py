import numpy as np
import matplotlib.pyplot as plt

class conjugateGradient:
    def __init__(self, A, b, tol=1e-9):
        self.A = A
        self.b = b
        self.tol = tol

    def func_eval(self, x):
        return np.dot(x, np.dot(self.A, x)) - np.dot(self.b, x)

    def grad_eval(self, x):
        return np.dot(self.A, x) - self.b

    def optimize(self, x_0=None, max_iter=None):
        if x_0 is None:
            x_0 = np.zeros(len(self.b))
        if max_iter is None:
            self.max_iter = 2*len(self.b)

        x = x_0
        g = self.grad_eval(x)
        p = -g
        r_old = np.dot(g, g)

        self.path = np.array([x])
        self.f_path = np.array(self.func_eval(x))

        for i in range(self.max_iter):
            if np.sqrt(r_old) < self.tol:
                break

            Ap = np.dot(self.A, p)
            a = r_old/np.dot(p,Ap)
            x = x + a*p
            g = g + a*Ap

            r_new = np.dot(g, g)
            b = r_new/r_old
            r_old = r_new

            p = p - b*Ap

            self.path = np.vstack([self.path, x])
            self.f_path = np.append(self.f_path, self.func_eval(x))

        return x, self.func_eval(x)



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

lim = [0, 1]
b = 3*np.random.rand(2)
c = 2*np.random.rand(2) - 1
A = 2*np.identity(2) + np.dot(np.transpose(c), c)

x_ini = lim[1]*(2*np.random.rand(2) - 1) + lim[0]
cG = conjugateGradient(A, b, tol=1e-32)
x_opt, f_opt = cG.optimize()

print(f"Optimal: {x_opt}\t f(x) {f_opt}")
cG.plot2D(4*(2*np.array(lim)-1), 4*(2*np.array(lim)-1))
