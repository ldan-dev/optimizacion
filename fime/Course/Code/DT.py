import math
import random
import numpy as np
import matplotlib.pyplot as plt

class DT:
    def __init__(self, fitness, pop_size, var_size, num_generation=300, threshold=0.5, bound=[-600, 600], init=None, delta=0.2, seed=None):
        """
        Genertic algorithm with SBX and polynomic mutation initialization

        """

        self.function = fitness
        self.npop = pop_size
        self.nvar = var_size
        self.nGen = num_generation
        self.Pop = np.random.uniform(-5, 5, size=(pop_size, var_size))
        self.m = np.min([math.ceil(threshold*pop_size), pop_size])
        self.l = pop_size - self.m
        self.mu = np.zeros([self.nvar, 1])
        self.cov = np.zeros([self.nvar, self.nvar])
        self.mi = np.zeros([self.nvar, self.nvar])
        self.father = np.empty(self.nvar)
        self.delta = delta
        self.bound = bound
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

    def compute_sortPop(self):
        index = np.argsort(self.fitness)
        self.Pop = self.Pop[index]
        self.fitness = self.fitness[index]

        self.global_best_fitness = self.fitness[0]
        self.global_best = self.Pop[0]

    def compute_pdf_parameter(self, population):
        self.mu = np.zeros([1, self.nvar])
        self.cov = np.zeros([self.nvar, self.nvar])
        for selected in population:
            self.mu += selected
        self.mu /= population.shape[0]

        for selected in population:
            delta = selected - self.mu
            self.cov += np.transpose(delta)*delta
        self.cov /= population.shape[0]

    def compute_mi_matrix(self):
        self.mi = np.zeros([self.nvar, self.nvar])
        for i in range(self.nvar):
            ii = i + 1
            for j in range(self.nvar - ii):
                jj = ii + j
                const = (self.cov[i, jj]**2/(self.cov[i, i] * self.cov[jj, jj]))
                self.mi[i, jj] = -0.5*np.log(1.0 - const)
                self.mi[jj, i] = self.mi[i, jj]

    def set_father_array(self):
        self.father.fill(-1)
        size = self.nvar

        mi = self.mi
        index = np.arange(0, self.nvar)

        max = np.max(mi)
        ix, jx = np.argwhere(mi == max)
        ix = ix[0]
        jx = jx[0]
        self.father[jx] = ix
        index = np.delete(index, [ix, jx])
        xedni = np.array([ix, jx])

        mi = self.mi[index, :]
        while np.size(xedni) < self.nvar:
            max = np.max(mi[:, xedni])
            ix_, jx_ = np.argwhere(mi == max)
            ix_ = ix_[0]
            jx_ = jx_[0]

            self.father[index[ix_]] = jx_

            index = np.delete(index, ix_)
            np.append(xedni, ix_)
            mi = self.mi[index, :]
            size -= 1

    def sample_offspring(self):
        mu = np.zeros([self.nvar, self.l])
        std = np.empty(self.nvar)
        offspring = np.zeros([self.l, self.nvar])

        ix = np.array([np.argmin(self.father)])
        mu[ix[0], :].fill(self.mu[0, ix[0]])
        std[ix[0]] = math.sqrt(self.cov[ix, ix[0]])
        offspring[:, ix[0]] = np.random.normal(self.mu[0, ix[0]], std[ix[0]], self.l)

        size = 1
        buffer = np.array([ix])
        while size < self.nvar:
            mu_old = mu[ix, :]
            std_old = std[ix]
            for ii in range(np.size(ix)):
                ix_ = np.where(self.father == ix[ii])
                for k in range(np.size(ix)):
                    mean = np.mean(offspring[:, ix[ii]])
                    ratio = float(self.cov[ix[ii], ix_[k]] / self.cov[ix[ii], ix[ii]])
                    std[ix[ii]] = std_old[ii] - self.cov[ix[ii], ix_[k]]*ratio
                    for j in range(self.l):
                        mu[ix[ii], j] = mu_old[ii, j] + ratio*(offspring[j, ix[ii]] - mean)
                        offspring[j, ix_] = np.random.normal(mu[ix[ii], j], std[ix[ii]])
                size += 1
            ix = ix_

        return offspring

    def optimize(self):
        # Mutual Information (MIMIC)
        for generation in range(self.nGen):
            self.compute_sortPop()
            self.compute_pdf_parameter(self.Pop[0:self.m, :])
            self.compute_mi_matrix()
            self.set_father_array()
            offspring = self.sample_offspring()
            self.Pop[self.m:, :] = offspring
            self.fitness[self.m:] = self.calculate_fitness(offspring)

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

lim = [-8, 8]

evo = DT(func, 50, 2, bound=lim)
x_opt, f_opt = evo.optimize()

print(f"Optimal: {x_opt}\t f(x) {f_opt}")
evo.plot2D(4*(2*np.array(lim)-1), 4*(2*np.array(lim)-1))


