"""
Ant System (AS) and Max-Min Ant System (MMAS) implementations for TSP.
"""

import numpy as np
import time
import copy


def ant_system(distance_matrix, n_ants=10, n_iterations=100, alpha=1.0, beta=2.0,
               rho=0.5, Q=1.0, initial_pheromone=0.1):
    """
    Ant System algorithm for TSP.

    Parameters:
        distance_matrix: 2D list or numpy array of distances between cities
        n_ants: number of ants
        n_iterations: number of iterations
        alpha: pheromone importance factor
        beta: heuristic importance factor
        rho: evaporation rate (0 to 1)
        Q: pheromone deposit constant
        initial_pheromone: initial pheromone level on all edges

    Returns:
        dict with best_tour, best_length, convergence history, and timing info
    """
    dist = np.array(distance_matrix, dtype=float)
    n_cities = len(dist)

    # Initialize pheromone matrix
    pheromone = np.full((n_cities, n_cities), initial_pheromone)

    # Heuristic information (1 / distance), avoid division by zero
    with np.errstate(divide='ignore', invalid='ignore'):
        eta = np.where(dist > 0, 1.0 / dist, 0.0)

    best_tour = None
    best_length = float('inf')
    convergence = []

    start_time = time.time()

    for iteration in range(n_iterations):
        all_tours = []
        all_lengths = []

        for ant in range(n_ants):
            # Each ant builds a tour
            tour = _build_tour(n_cities, pheromone, eta, alpha, beta)
            length = _tour_length(tour, dist)
            all_tours.append(tour)
            all_lengths.append(length)

            if length < best_length:
                best_length = length
                best_tour = tour[:]

        # Pheromone evaporation
        pheromone *= (1 - rho)

        # Pheromone deposit
        for ant in range(n_ants):
            deposit = Q / all_lengths[ant]
            tour = all_tours[ant]
            for i in range(len(tour) - 1):
                pheromone[tour[i]][tour[i + 1]] += deposit
                pheromone[tour[i + 1]][tour[i]] += deposit

        convergence.append({
            "iteration": iteration + 1,
            "best_length": best_length,
            "iteration_best": min(all_lengths),
            "iteration_avg": float(np.mean(all_lengths)),
        })

    elapsed = time.time() - start_time

    return {
        "algorithm": "Ant System (AS)",
        "best_tour": best_tour,
        "best_length": best_length,
        "execution_time": round(elapsed, 6),
        "convergence": convergence,
        "parameters": {
            "n_ants": n_ants,
            "n_iterations": n_iterations,
            "alpha": alpha,
            "beta": beta,
            "rho": rho,
            "Q": Q,
            "initial_pheromone": initial_pheromone,
        }
    }


def max_min_ant_system(distance_matrix, n_ants=10, n_iterations=100, alpha=1.0,
                        beta=2.0, rho=0.5, Q=1.0, initial_pheromone=0.1,
                        tau_min=0.01, tau_max=None):
    """
    Max-Min Ant System (MMAS) algorithm for TSP.

    Parameters:
        distance_matrix: 2D list or numpy array of distances between cities
        n_ants: number of ants
        n_iterations: number of iterations
        alpha: pheromone importance factor
        beta: heuristic importance factor
        rho: evaporation rate (0 to 1)
        Q: pheromone deposit constant
        initial_pheromone: initial pheromone level
        tau_min: minimum pheromone level
        tau_max: maximum pheromone level (auto-calculated if None)

    Returns:
        dict with best_tour, best_length, convergence history, and timing info
    """
    dist = np.array(distance_matrix, dtype=float)
    n_cities = len(dist)

    # Initialize pheromone matrix
    pheromone = np.full((n_cities, n_cities), initial_pheromone)

    # Heuristic information
    with np.errstate(divide='ignore', invalid='ignore'):
        eta = np.where(dist > 0, 1.0 / dist, 0.0)

    best_tour = None
    best_length = float('inf')
    convergence = []

    start_time = time.time()

    for iteration in range(n_iterations):
        all_tours = []
        all_lengths = []

        for ant in range(n_ants):
            tour = _build_tour(n_cities, pheromone, eta, alpha, beta)
            length = _tour_length(tour, dist)
            all_tours.append(tour)
            all_lengths.append(length)

            if length < best_length:
                best_length = length
                best_tour = tour[:]

        # Calculate tau_max based on best solution found so far
        current_tau_max = tau_max if tau_max else (Q / (rho * best_length))
        current_tau_min = tau_min

        # Pheromone evaporation
        pheromone *= (1 - rho)

        # Only the best ant deposits pheromone (iteration best or global best)
        iter_best_idx = int(np.argmin(all_lengths))
        iter_best_tour = all_tours[iter_best_idx]
        iter_best_length = all_lengths[iter_best_idx]

        # Use global best for deposit
        deposit_tour = best_tour if iteration % 2 == 0 else iter_best_tour
        deposit_length = best_length if iteration % 2 == 0 else iter_best_length

        deposit = Q / deposit_length
        for i in range(len(deposit_tour) - 1):
            pheromone[deposit_tour[i]][deposit_tour[i + 1]] += deposit
            pheromone[deposit_tour[i + 1]][deposit_tour[i]] += deposit

        # Clamp pheromone to [tau_min, tau_max]
        pheromone = np.clip(pheromone, current_tau_min, current_tau_max)

        convergence.append({
            "iteration": iteration + 1,
            "best_length": best_length,
            "iteration_best": min(all_lengths),
            "iteration_avg": float(np.mean(all_lengths)),
        })

    elapsed = time.time() - start_time

    return {
        "algorithm": "Max-Min Ant System (MMAS)",
        "best_tour": best_tour,
        "best_length": best_length,
        "execution_time": round(elapsed, 6),
        "convergence": convergence,
        "parameters": {
            "n_ants": n_ants,
            "n_iterations": n_iterations,
            "alpha": alpha,
            "beta": beta,
            "rho": rho,
            "Q": Q,
            "initial_pheromone": initial_pheromone,
            "tau_min": tau_min,
            "tau_max": tau_max,
        }
    }


def _build_tour(n_cities, pheromone, eta, alpha, beta):
    """Build a tour for a single ant using probabilistic transition rule."""
    visited = [False] * n_cities
    start = np.random.randint(n_cities)
    tour = [start]
    visited[start] = True

    for _ in range(n_cities - 1):
        current = tour[-1]
        probabilities = []

        for j in range(n_cities):
            if not visited[j]:
                prob = (pheromone[current][j] ** alpha) * (eta[current][j] ** beta)
                probabilities.append((j, prob))
            else:
                probabilities.append((j, 0.0))

        total = sum(p for _, p in probabilities)
        if total == 0:
            # Fallback: pick a random unvisited city
            unvisited = [j for j in range(n_cities) if not visited[j]]
            next_city = np.random.choice(unvisited)
        else:
            probs = [p / total for _, p in probabilities]
            next_city = np.random.choice(n_cities, p=probs)

        tour.append(int(next_city))
        visited[next_city] = True

    # Return to start
    tour.append(start)
    return tour


def _tour_length(tour, dist):
    """Calculate the total distance of a tour."""
    total = 0.0
    for i in range(len(tour) - 1):
        total += dist[tour[i]][tour[i + 1]]
    return total
