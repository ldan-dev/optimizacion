import math
import random
import numpy as np
import matplotlib.pyplot as plt

class geneticAlgoritm_SBX:
    def __init__(self, fitness, pop_size, var_size, num_generation=1000, eta_c=20, eta_m=20, p_c=0.8, p_m=0.1, replace=0.5):
        """
        Genertic algorithm with SBX and polynomic mutation initialization

        """
        self.fitness = fitness
        self.npop = pop_size
        self.nvar = var_size
        self.Pop = np.random.uniform(-5, 5, size=(pop_size, var_size))
        self.p_c = p_c
        self.p_m = p_m
        self.eta_c = eta_c
        self.eta_m = eta_m
        self.nGen = num_generation
        self.nrePop = math.ceil(pop_size*replace)

        if self.nrePop % 2 != 0:
            self.nrePop += 1


    # Calculate the fitness of each individual in the population
    def calculate_fitness(self, population):
        return np.array([self.fitness(individual) for individual in population])

    # Select individuals to reproduce
    def select_individuals(self, population, fitness, num_parents):
        return population[np.argsort(fitness)][:num_parents]

    # Simulated Binary Crossover (SBX)
    def simulated_binary_crossover(self, parent1, parent2):
        if random.random() < self.p_c:
            child1 = parent1
            child2 = parent2
            return child1, child2
        rand = np.random.rand(parent1.shape[0])
        beta = np.empty(parent1.shape[0])
        beta[rand <= 0.5] = (2 * rand[rand <= 0.5]) ** (1 / (self.eta_c + 1))
        beta[rand > 0.5] = (1 / (2 * (1 - rand[rand > 0.5]))) ** (1 / (self.eta_c + 1))
        child1 = 0.5 * ((1 + beta) * parent1 + (1 - beta) * parent2)
        child2 = 0.5 * ((1 - beta) * parent1 + (1 + beta) * parent2)
        return child1, child2

    # Polynomial Mutation
    def polynomial_mutation(self, offspring):
        for individual in offspring:
            for j in range(individual.shape[0]):
                if random.random() < self.p_m:
                    delta = 0
                    r = random.random()
                    if r < 0.5:
                        delta = (2 * r) ** (1 / (self.eta_m + 1)) - 1
                    else:
                        delta = 1 - (2 * (1 - r)) ** (1 / (self.eta_m + 1))
                    individual[j] += delta
        return offspring

    def optimize(self):
        # Genetic algorithm
        population = self.Pop
        fitness = self.calculate_fitness(self.Pop)
        self.x_gen = np.array([population])
        self.f_gen = np.array([fitness])

        for generation in range(self.nGen):
            fitness = self.calculate_fitness(population)
            parents = self.select_individuals(population, fitness, self.nrePop)

            self.x_gen = np.append(self.x_gen, [population], axis=0)
            self.f_gen = np.vstack([self.f_gen, fitness])

            # Create offspring
            offspring = []
            while len(offspring) < (self.npop - self.nrePop):
                parent1, parent2 = random.sample(list(parents), 2)
                child1, child2 = self.simulated_binary_crossover(parent1, parent2)
                offspring.append(child1)
                if len(offspring) < (self.npop - self.nrePop):
                    offspring.append(child2)

            offspring = np.array(offspring)
            offspring = self.polynomial_mutation(offspring)

            # Combine parents and offspring
            population = np.vstack((parents, offspring))
            best_fitness = np.max(fitness)
            print(f'Generation {generation}: Best Fitness = {best_fitness}')

        # Final result
        best_individual = population[np.argmax(fitness)]
        return best_individual, best_fitness


    def plot2D(self, xlim, ylim):
        x = np.linspace(xlim[0], xlim[1], 400)
        y = np.linspace(ylim[0], ylim[1], 400)
        X, Y = np.meshgrid(x, y)

        # Evaluate the function on the grid
        XX = np.column_stack((X.ravel(), Y.ravel()))

        Z = []
        for xx in XX:
            Z.append(self.fitness(xx))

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

lim = [-1, 2]

evo = geneticAlgoritm_SBX(func, 20, 2)
x_opt, f_opt = evo.optimize()

print(f"Optimal: {x_opt}\t f(x) {f_opt}")
evo.plot2D(4*(2*np.array(lim)-1), 4*(2*np.array(lim)-1))


