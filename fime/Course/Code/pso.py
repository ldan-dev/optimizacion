import math
import random
import numpy as np
import matplotlib.pyplot as plt

class particule_swarm_optimezer:
    def __init__(self, fitness, pop_size, var_size, num_generation=1000, c1=2.0, c2=2.0, w=0.7, bound=[-600, 600], init=None, delta=0.2, seed=None):
        """
        Genertic algorithm with SBX and polynomic mutation initialization

        """
        self.function = fitness
        self.npop = pop_size
        self.nvar = var_size
        self.nGen = num_generation
        self.Pop = np.random.uniform(-5, 5, size=(pop_size, var_size))
        self.c1 = c1
        self.c2 = c2
        self.w = w
        self.delta = delta
        self.bound = bound
        self.velocity = np.zeros([self.npop, self.nvar])
        match init:
            case "seed":
                self.seed_neighborhoodInitPopulation(seed, delta)
            case "neighbor":
                self.random_neighborhoodInitPopulation(delta)
            case _:
                self.random_initPopulation()

        self.fitness = self.calculate_fitness(self.Pop)
        self.best_fitness = self.fitness
        self.best = self.Pop

        self.global_best_fitness = self.fitness[np.argmax(self.fitness)]
        self.global_best = self.Pop[np.argmin(self.fitness)]

        self.x_gen = np.array([self.Pop])
        self.f_gen = np.array([self.fitness])

    def random_initPopulation(self):
        self.Pop = (self.bound[1] - self.bound[0])*np.random.uniform(0, 1, size=(self.npop, self.nvar)) + self.bound[0]

    def seed_neighborhoodInitPopulation(self, seed, delta):
        if seed is None:
            self.random_neighborhoodInitPopulation(delta)
            return
        self.Pop = np.zeros((self.npop, self.nvar))
        self.Pop[1:] = self.delta*np.random.uniform(-1, 1, size=(self.npop - 1, self.nvar))
        self.Pop[1:] = self.Pop[1:] + seed

        # Clamp position to bounds
        self.position = np.clip(self.Pop, self.bound[0], self.bound[1])

    def random_neighborhoodInitPopulation(self, delta):
        seed = self.Pop = (self.bound[1] - self.bound[0])*np.random.uniform(0, 1, size=(1, self.nvar)) + self.bound[0]
        self.Pop = np.zeros((self.npop, self.nvar))
        self.Pop[1:] = self.delta * np.random.uniform(-1, 1, size=(self.npop - 1, self.nvar))
        self.Pop[1:] = self.Pop[1:] + seed

        # Clamp position to bounds
        self.position = np.clip(self.Pop, self.bound[0], self.bound[1])

    # Calculate the fitness of each individual in the population
    def calculate_fitness(self, population):
        return np.array([self.function(individual) for individual in population])

    #  # Update personal & global best
    def update_best(self):
        for i in range(self.npop):
            if self.best_fitness[i] > self.fitness[i]:
                self.best_fitness[i] = self.fitness[i]
                self.best[i] = self.Pop[i]

            # Update global best
            if self.global_best_fitness > self.fitness[i]:
                self.global_best_fitness = self.fitness[i]
                self.global_best = self.Pop[i]

    def compute_velocity(self):
        for i in range(self.npop):
            # Update velocity
            r1 = np.random.rand(self.nvar)
            r2 = np.random.rand(self.nvar)
            cognitive_component = self.c1 * r1 * (self.best[i] - self.Pop[i])
            social_component = self.c2 * r2 * (self.global_best - self.Pop[i])
            self.velocity[i] = self.w * self.velocity[i] + cognitive_component + social_component

    def update_population(self):
        # Update position
        self.Pop += self.velocity

        # Clamp position to bounds
        self.Pop = np.clip(self.Pop, self.bound[0], self.bound[1])

    def optimize(self):
        # Particule Swarn Optimizer (PSO)
        for generation in range(self.nGen):
            self.update_best()
            self.compute_velocity()
            self.update_population()
            self.fitness = self.calculate_fitness(self.Pop)

            self.x_gen = np.append(self.x_gen, [self.Pop], axis=0)
            self.f_gen = np.vstack([self.f_gen, self.fitness])
            print(f"Iteration {generation + 1}: Best Fitness = {self.global_best_fitness}")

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
        for i in range(self.nGen):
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

evo = particule_swarm_optimezer(func, 50, 2, bound=lim, init="seed", seed=[2.0, 2.0], delta=0.5)
x_opt, f_opt = evo.optimize()

print(f"Optimal: {x_opt}\t f(x) {f_opt}")
evo.plot2D(4*(2*np.array(lim)-1), 4*(2*np.array(lim)-1))


