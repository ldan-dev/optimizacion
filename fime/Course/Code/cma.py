import cma
import numpy as np

# Define the objective function (e.g., Rosenbrock function)
def objective_function(x):
    return 100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2


# Initial guess for the solution
lim = [-5, 5]
initial_guess = lim[1]*(2*np.random.rand(2) - 1) + lim[0]

# Standard deviation for the search distribution
sigma = 0.3

# Custom options for CMA-ES
options = {
    'maxiter': 1000,        # Maximum number of iterations
    'popsize': 20,          # Population size
    'tolx': 1e-12,           # Tolerance in x
    'verb_disp': 1          # Verbosity level
}

# Run CMA-ES with custom options
result = cma.fmin(objective_function, initial_guess, sigma, options=options)
# result = cma.fmin(objective_function, initial_guess, sigma)

print(f"Best solution: {result[0]}")
print(f"Best objective value: {result[1]}")