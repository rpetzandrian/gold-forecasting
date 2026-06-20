"""
Module for metaheuristic optimization algorithms.
Implements Particle Swarm Optimization (PSO) and Differential Evolution (DE)
to search for optimal LSTM hyperparameters (hidden_size, dropout, learning_rate).
"""

import time
from typing import Tuple, Dict, Any
import numpy as np
import tensorflow as tf
from config import ModelConfig

def evaluate_fitness(
    params: np.ndarray,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    input_shape: Tuple[int, int],
    config: ModelConfig
) -> float:
    """
    Evaluates the fitness (Validation RMSE) of an LSTM model trained on a set of hyperparameters.
    Clears the Keras session after evaluation to prevent memory leaks.

    Args:
        params (np.ndarray): Hyperparameter array [units, dropout, learning_rate].
        X_train, y_train: Training dataset.
        X_val, y_val: Validation dataset.
        input_shape (Tuple[int, int]): Sequence shape (lookback, num_features).
        config (ModelConfig): Global configuration.

    Returns:
        float: Validation RMSE score (smaller is better).
    """
    # Extract and decode hyperparameters
    units = int(round(params[0]))
    dropout = float(params[1])
    learning_rate = float(params[2])
    
    # Clip parameters to ensure they stay within valid bounds
    units = max(16, min(128, units))
    dropout = max(0.0, min(0.5, dropout))
    learning_rate = max(0.0001, min(0.01, learning_rate))
    
    # Prevent circular import issues
    from model import build_lstm_from_params
    
    try:
        # Clear keras session to reclaim RAM/VRAM
        tf.keras.backend.clear_session()
        
        # Build custom LSTM model
        model = build_lstm_from_params(
            units=units,
            dropout=dropout,
            learning_rate=learning_rate,
            input_shape=input_shape,
            output_size=config.horizon
        )
        
        # Train model for a small number of epochs (config.opt_epochs) quietly
        history = model.fit(
            x=X_train,
            y=y_train,
            validation_data=(X_val, y_val),
            epochs=config.opt_epochs,
            batch_size=config.batch_size,
            verbose=0
        )
        
        # Validation loss is MSE. Fitness is Validation RMSE
        val_loss = history.history["val_loss"][-1]
        fitness = np.sqrt(val_loss)
        
        # Check for NaN fitness
        if np.isnan(fitness):
            return 9999.0
            
        return float(fitness)
        
    except Exception as e:
        print(f"Error evaluating model with parameters [Units={units}, Dropout={dropout:.4f}, LR={learning_rate:.6f}]: {e}")
        return 9999.0
        
    finally:
        tf.keras.backend.clear_session()

def pso_optimize(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    input_shape: Tuple[int, int],
    config: ModelConfig
) -> Tuple[Dict[str, Any], float]:
    """
    Optimizes LSTM hyperparameters using Particle Swarm Optimization (PSO).

    Args:
        X_train, y_train: Training data sequences.
        X_val, y_val: Validation data sequences.
        input_shape (Tuple[int, int]): Sequence shape (lookback, num_features).
        config (ModelConfig): Global configuration.

    Returns:
        Tuple[Dict[str, Any], float]: Dictionary of optimized hyperparameters and best fitness score.
    """
    print("\n" + "=" * 50)
    print(" STARTING PARTICLE SWARM OPTIMIZATION (PSO)...")
    print("=" * 50)
    
    start_time = time.time()
    
    # Search bounds: [units, dropout, learning_rate]
    lower_bounds = np.array([16.0, 0.0, 0.0001])
    upper_bounds = np.array([128.0, 0.5, 0.01])
    
    num_particles = config.pso_num_particles
    max_iter = config.pso_max_iter
    
    # Initialize particles
    # Positions
    positions = np.zeros((num_particles, 3))
    positions[:, 0] = np.random.uniform(lower_bounds[0], upper_bounds[0], num_particles)
    positions[:, 1] = np.random.uniform(lower_bounds[1], upper_bounds[1], num_particles)
    positions[:, 2] = np.random.uniform(lower_bounds[2], upper_bounds[2], num_particles)
    
    # Velocities
    velocities = np.zeros((num_particles, 3))
    
    # Personal bests
    pbest_positions = positions.copy()
    pbest_fitnesses = np.ones(num_particles) * np.inf
    
    # Global best
    gbest_position = np.zeros(3)
    gbest_fitness = np.inf
    
    # Evaluate initial population
    print(f"Evaluating initial population of {num_particles} particles...")
    for i in range(num_particles):
        fit = evaluate_fitness(positions[i], X_train, y_train, X_val, y_val, input_shape, config)
        pbest_fitnesses[i] = fit
        
        if fit < gbest_fitness:
            gbest_fitness = fit
            gbest_position = positions[i].copy()
            
        print(f"  Particle #{i+1}: Params=[Units={int(round(positions[i, 0]))}, Dropout={positions[i, 1]:.4f}, LR={positions[i, 2]:.6f}] -> Fitness (Val RMSE): {fit:.6f}")
        
    # Iterative search
    for it in range(max_iter):
        print(f"\n--- PSO Iteration {it+1}/{max_iter} (Current Best: {gbest_fitness:.6f}) ---")
        
        for i in range(num_particles):
            # Generate random coefficients
            r1 = np.random.uniform(0, 1, 3)
            r2 = np.random.uniform(0, 1, 3)
            
            # Update velocity
            cognitive = config.pso_c1 * r1 * (pbest_positions[i] - positions[i])
            social = config.pso_c2 * r2 * (gbest_position - positions[i])
            velocities[i] = config.pso_w * velocities[i] + cognitive + social
            
            # Update position
            positions[i] += velocities[i]
            
            # Clip positions to bounds
            positions[i] = np.clip(positions[i], lower_bounds, upper_bounds)
            
            # Evaluate new position
            fit = evaluate_fitness(positions[i], X_train, y_train, X_val, y_val, input_shape, config)
            
            # Update personal best
            if fit < pbest_fitnesses[i]:
                pbest_fitnesses[i] = fit
                pbest_positions[i] = positions[i].copy()
                
                # Update global best
                if fit < gbest_fitness:
                    gbest_fitness = fit
                    gbest_position = positions[i].copy()
                    print(f"  * NEW GLOBAL BEST found by Particle #{i+1}! Fitness: {fit:.6f}")
                    
            print(f"  Particle #{i+1}: Params=[Units={int(round(positions[i, 0]))}, Dropout={positions[i, 1]:.4f}, LR={positions[i, 2]:.6f}] -> Fitness: {fit:.6f}")
            
    best_params = {
        "hidden_size": int(round(gbest_position[0])),
        "dropout": float(gbest_position[1]),
        "learning_rate": float(gbest_position[2])
    }
    
    duration = time.time() - start_time
    print("\n" + "=" * 50)
    print(" PSO OPTIMIZATION COMPLETE!")
    print(f" Duration: {duration:.2f} seconds")
    print(f" Best Hyperparameters: {best_params}")
    print(f" Best Validation RMSE: {gbest_fitness:.6f}")
    print("=" * 50 + "\n")
    
    return best_params, gbest_fitness

def de_optimize(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    input_shape: Tuple[int, int],
    config: ModelConfig
) -> Tuple[Dict[str, Any], float]:
    """
    Optimizes LSTM hyperparameters using Differential Evolution (DE).

    Args:
        X_train, y_train: Training data sequences.
        X_val, y_val: Validation data sequences.
        input_shape (Tuple[int, int]): Sequence shape (lookback, num_features).
        config (ModelConfig): Global configuration.

    Returns:
        Tuple[Dict[str, Any], float]: Dictionary of optimized hyperparameters and best fitness score.
    """
    print("\n" + "=" * 50)
    print(" STARTING DIFFERENTIAL EVOLUTION (DE)...")
    print("=" * 50)
    
    start_time = time.time()
    
    # Search bounds: [units, dropout, learning_rate]
    lower_bounds = np.array([16.0, 0.0, 0.0001])
    upper_bounds = np.array([128.0, 0.5, 0.01])
    
    pop_size = config.de_pop_size
    max_iter = config.de_max_iter
    
    # Initialize population
    population = np.zeros((pop_size, 3))
    population[:, 0] = np.random.uniform(lower_bounds[0], upper_bounds[0], pop_size)
    population[:, 1] = np.random.uniform(lower_bounds[1], upper_bounds[1], pop_size)
    population[:, 2] = np.random.uniform(lower_bounds[2], upper_bounds[2], pop_size)
    
    # Evaluate initial population and cache fitness scores
    print(f"Evaluating initial population of {pop_size} vectors...")
    fitnesses = np.ones(pop_size) * np.inf
    
    best_idx = 0
    best_fitness = np.inf
    
    for i in range(pop_size):
        fit = evaluate_fitness(population[i], X_train, y_train, X_val, y_val, input_shape, config)
        fitnesses[i] = fit
        
        if fit < best_fitness:
            best_fitness = fit
            best_idx = i
            
        print(f"  Vector #{i+1}: Params=[Units={int(round(population[i, 0]))}, Dropout={population[i, 1]:.4f}, LR={population[i, 2]:.6f}] -> Fitness (Val RMSE): {fit:.6f}")
        
    # Evolution loop
    for gen in range(max_iter):
        print(f"\n--- DE Generation {gen+1}/{max_iter} (Current Best: {best_fitness:.6f}) ---")
        
        for i in range(pop_size):
            # 1. Mutation: Choose 3 distinct random vectors r1, r2, r3, all distinct from target i
            candidates = [idx for idx in range(pop_size) if idx != i]
            r1, r2, r3 = np.random.choice(candidates, 3, replace=False)
            
            # Mutant vector Vi = Xr1 + F * (Xr2 - Xr3)
            mutant = population[r1] + config.de_f * (population[r2] - population[r3])
            
            # 2. Crossover: Combine mutant and target vector to form trial vector Ui
            trial = population[i].copy()
            rand_idx = np.random.randint(0, 3)
            
            for j in range(3):
                if np.random.rand() < config.de_cr or j == rand_idx:
                    trial[j] = mutant[j]
                    
            # Ensure trial vector is within bounds
            trial = np.clip(trial, lower_bounds, upper_bounds)
            
            # 3. Selection: Compare trial fitness with target fitness
            trial_fitness = evaluate_fitness(trial, X_train, y_train, X_val, y_val, input_shape, config)
            
            if trial_fitness < fitnesses[i]:
                population[i] = trial.copy()
                fitnesses[i] = trial_fitness
                print(f"  Vector #{i+1}: Trial REPLACED target. New Fitness: {trial_fitness:.6f}")
                
                # Update global best
                if trial_fitness < best_fitness:
                    best_fitness = trial_fitness
                    best_idx = i
                    print(f"    * NEW BEST POPULATION MEMBER found at Vector #{i+1}! Fitness: {trial_fitness:.6f}")
            else:
                print(f"  Vector #{i+1}: Target RETAINED. Target Fitness: {fitnesses[i]:.6f} vs Trial Fitness: {trial_fitness:.6f}")
                
    best_params = {
        "hidden_size": int(round(population[best_idx, 0])),
        "dropout": float(population[best_idx, 1]),
        "learning_rate": float(population[best_idx, 2])
    }
    
    duration = time.time() - start_time
    print("\n" + "=" * 50)
    print(" DE OPTIMIZATION COMPLETE!")
    print(f" Duration: {duration:.2f} seconds")
    print(f" Best Hyperparameters: {best_params}")
    print(f" Best Validation RMSE: {best_fitness:.6f}")
    print("=" * 50 + "\n")
    
    return best_params, best_fitness
