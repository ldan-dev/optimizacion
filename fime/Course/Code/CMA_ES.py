import math
import random
import numpy as np
import matplotlib.pyplot as plt

class CMA_ES:
    def __init__(self, fitness, initial_mean, sigma, population_size, max_iter=1000, tol=1e-6):
        """
        Genertic algorithm with SBX and polynomic mutation initialization

        """
        self.function = fitness
        self.population_size = population_size
        self.n = len(initial_mean)
        self.max_iter = max_iter
        self.tol = tol
        self.generation = 0

        self.mean = np.copy(initial_mean)
        self.covariance_matrix = np.identity(self.n)
        self.sigma = sigma
        self.best_solution = None
        self.best_score = float('inf')

        # Evolution strategy parameters
        self.weights = np.log(2 + population_size) - np.log(np.arange(1, 1 + population_size))
        self.weights = self.weights / np.sum(self.weights)
        self.mu_eff = 1 / np.sum(self.weights ** 2)

        # Strategy parameters for adaptation
        self.c_c = (4 + self.mu_eff / self.n) / (self.n + 4 + 2 * self.mu_eff / self.n)
        self.c_s = (self.mu_eff + 2) / (self.n + self.mu_eff + 5)
        self.c_1 = 2 / ((self.n + 1.3) ** 2 + self.mu_eff)
        self.c_mu = min(1 - self.c_1, 2 * (self.mu_eff - 2 + 1 / self.mu_eff) / ((self.n + 2) ** 2 + self.mu_eff))
        self.damping_factor = 1 + 2 * max(0, np.sqrt((self.mu_eff - 1) / (self.n + 1)) - 1) + self.c_s

        self.p_c = np.zeros(self.n)
        self.p_s = np.zeros(self.n)
        self.C = np.identity(self.n)
        self.inv_sqrt_C = np.identity(self.n)

        self.population = np.random.multivariate_normal(self.mean, self.sigma ** 2 * self.C, self.population_size)
        self.fitness = self.calculate_fitness(self.population)

        self.best_fitness = self.fitness
        self.best = self.population

        self.global_best_fitness = self.fitness[np.argmax(self.fitness)]
        self.global_best = self.population[np.argmin(self.fitness)]

        self.x_gen = np.array([self.population])
        self.f_gen = np.array([self.fitness])

    # Calculate the fitness of each individual in the population
    def calculate_fitness(self, population):
        return np.array([self.function(individual) for individual in population])

    def compute_sort_population(self):
        index = np.argsort(self.fitness)
        self.population = self.population[index]
        self.fitness = self.fitness[index]

        # if self.fitness[0] < self.global_best_fitness:
        self.global_best_fitness = self.fitness[0]
        self.global_best = self.population[0]

    # Calculate the weighted mean of the best individuals
    def compute_weighted_mean(self):
        self.mean_new = np.sum(self.weights[:, np.newaxis] * self.population[:len(self.weights)], axis=0)

    def update_path_and_covariance(self):
        # Update evolution paths
        y = self.mean_new - self.mean
        z = self.inv_sqrt_C @ y
        self.p_s = (1 - self.c_s) * self.p_s + np.sqrt(self.c_s * (2 - self.c_s) * self.mu_eff) * z / self.sigma

        h_sigma = int(np.linalg.norm(self.p_s) / np.sqrt(1 - (1 - self.c_s)**(2 * (self.generation + 1))) < (1.4 + 2 / (self.n + 1)) * np.sqrt(self.n))
        self.p_c = (1 - self.c_c) * self.p_c + h_sigma * np.sqrt(self.c_c * (2 - self.c_c) * self.mu_eff) * y / self.sigma

        # Update covariance matrix
        delta_h_sigma = (1 - h_sigma) * self.c_c * (2 - self.c_c)
        self.C = (1 - self.c_1 - self.c_mu) * self.C + self.c_1 * (np.outer(self.p_c, self.p_c) + delta_h_sigma * self.C)
        for i in range(len(self.weights)):
            self.C += self.c_mu * self.weights[i] * np.outer(self.population[i] - self.mean, self.population[i] - self.mean) / self.sigma**2

    # Update sigma
    def update_sigma(self):
        self.sigma *= np.exp((self.c_s / self.damping_factor) * (np.linalg.norm(self.p_s) / np.sqrt(self.n) - 1))

    # Update mean and covariance matrix
    def update_gaussian_parameters(self):
        self.mean = self.mean_new

        # Perform Cholesky decomposition
        L = np.linalg.cholesky(self.C)

        # Compute the inverse of L
        L_inv = np.linalg.inv(L)

        # Compute the inverse square root of C
        self.inv_sqrt_C = L_inv.T @ L_inv

    def optimize(self):
        # Mutual Information (MIMIC)
        for generation in range(self.max_iter):

            self.compute_sort_population()
            self.compute_weighted_mean()
            self.update_path_and_covariance()
            self.update_sigma()

            self.x_gen = np.append(self.x_gen, [self.population], axis=0)
            self.f_gen = np.vstack([self.f_gen, self.fitness])
            print(f"Iteration {generation + 1}: Best Fitness = {self.global_best_fitness}")

            if np.linalg.norm(self.mean - self.mean_new) < self.tol:
                break

            self.update_gaussian_parameters()
            self.population = np.random.multivariate_normal(self.mean, self.sigma ** 2 * self.C, self.population_size)
            self.fitness = self.calculate_fitness(self.population)
            self.generation += 1

        # Final result
        return self.global_best, self.global_best_fitness


    def plot2D(self, xlim, ylim):
        x = np.linspace(xlim[0], xlim[1], 400)
        y = np.linspace(ylim[0], ylim[1], 400)
        X, Y = np.meshgrid(x, y)

        # Evaluate the function on the grid
        XX = np.column_stack((X.ravel(), Y.ravel()))

        Z = self.calculate_fitness(XX)
        Z = np.reshape(Z, [400, 400])

        # Create the contour plot
        for i in range(self.generation):
            plt.figure(figsize=(8, 6))
            contour = plt.contour(X, Y, Z, 20, cmap='viridis')  # Use contourf for filled contours
            plt.colorbar(contour)
            plt.scatter(self.x_gen[i, :, 0], self.x_gen[i, :, 1], s=50, label='Markers')
            plt.title('Landscape Contour and Optimization path')
            plt.xlabel('x_0')
            plt.ylabel('x_1')
            plt.show()

def func(x):
    return 100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2
    #return np.dot((x - 3), (x - 3))

lim = [-5, 5]
x_ini = lim[1]*(2*np.random.rand(2) - 1) + lim[0]
evo = CMA_ES(func, x_ini, 0.3, 50)
x_opt, f_opt = evo.optimize()

print(f"Optimal: {x_opt}\t f(x) {f_opt}")
evo.plot2D(4*(2*np.array(lim)-1), 4*(2*np.array(lim)-1))


