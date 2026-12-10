# LOOCV with varying training set sizes (1, 2, 3, ... points)
# For each fold, randomly sample n training points and test on the remaining points

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.metrics import r2_score

kernel = 1.0 * RBF(length_scale=1e1, length_scale_bounds=(1e-10, 1e4)) + WhiteKernel(
    noise_level=1, noise_level_bounds=(1e-10, 1e1)
)

model = GaussianProcessRegressor(
    kernel=kernel, 
    normalize_y=True, 
    n_restarts_optimizer=10,
    alpha=0,
    random_state=0
)

# Store results for each training set size
results_by_size = []

# Try different training set sizes: 1, 2, 3, ..., len(X)-1
for train_size in range(1, len(X)):
    val_predictions = []
    val_actuals = []
    train_r2_scores = []
    
    # Number of test points for this training size
    test_size = len(X) - train_size
    
    # Run multiple random splits for each training size
    num_splits = max(10, len(X) // 2)  # Adjust as needed
    for split_num in range(num_splits):
        # Randomly select training indices
        all_indices = np.arange(len(X))
        train_idx = np.random.choice(all_indices, size=train_size, replace=False)
        val_idx = np.array([i for i in all_indices if i not in train_idx])
        
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        # Fit model on training fold
        model.fit(X_train, y_train)
        
        # Store validation predictions
        val_pred = model.predict(X_val)
        val_predictions.extend(val_pred)
        val_actuals.extend(y_val)
        
        # Evaluate on training fold
        train_pred = model.predict(X_train)
        train_r2 = r2_score(y_train, train_pred)
        train_r2_scores.append(train_r2)
    
    # Calculate average R² for this training size
    if len(val_predictions) > 0:
        val_r2 = r2_score(val_actuals, val_predictions)
        avg_train_r2 = np.mean(train_r2_scores)
        
        results_by_size.append({
            'Training Points': train_size,
            'Train R²': avg_train_r2,
            'Validation R²': val_r2,
            'Test Points': test_size
        })
        
        print(f"Training Size: {train_size:2d} | Train R²: {avg_train_r2:.3f} | Val R²: {val_r2:.3f} | Test Points: {test_size}")

# Create summary table with all results
results_df = pd.DataFrame(results_by_size)

print("\n" + "="*70)
print("EVALUATION SUMMARY - VARYING TRAINING SET SIZES")
print("="*70)
print(results_df.to_string(index=False))

# Plot results (optional)
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))
plt.plot(results_df['Training Points'], results_df['Train R²'], 'o-', label='Train R²', linewidth=2)
plt.plot(results_df['Training Points'], results_df['Validation R²'], 's-', label='Validation R²', linewidth=2)
plt.xlabel('Number of Training Points')
plt.ylabel('R² Score')
plt.title('Model Performance vs Training Set Size')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
