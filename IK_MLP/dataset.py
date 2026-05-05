import math
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
from tqdm import tqdm # For a progress bar during dataset generation

# --- Constants from the problem ---
L1 = 92.59
L2 = 178.7
L3 = 180.0
L4 = 257.5
L5 = 70.0

'''
theta1: 20 - 150
theta2: -60 - +65
'''

# --- 0: Forward Kinematics Function (Modified for robustness and clarity) ---
def calculate_E(theta1_deg, theta2_deg):
    """
    Calculates the end-effector position E(Ex, Ey) for given theta1, theta2 in degrees.
    Returns (Ex, Ey) or None if the configuration is invalid.
    """
    theta1_rad = math.radians(theta1_deg)
    theta2_rad = math.radians(theta2_deg)

    # L6 calculation
    # L6 = sqrt(L1**2 + L2**2 - 2*L1*L2*cos(theta1 + theta2))
    cos_t1_plus_t2 = math.cos(theta1_rad + theta2_rad)
    val_L6_sq = L1**2 + L2**2 - 2*L1*L2*cos_t1_plus_t2
    if val_L6_sq < 1e-9: # Effectively zero or negative (problematic)
        return None
    L6_val = math.sqrt(val_L6_sq)
    if L6_val < 1e-6: # L6 is too small, avoid division by zero later
        return None

    # theta4 calculation
    # theta4 = acos((L3**2 + L5**2 - L1**2 - L2**2 + 2*L1*L2*cos(theta1+theta2))  /  (2*L3*L5))
    # which is equivalent to: theta4 = acos((L3**2 + L5**2 - L6_val**2) / (2*L3*L5))
    if L3 == 0 or L5 == 0 or L3*L5 < 1e-6 : # Avoid division by zero or very small denominator
        return None
        
    arg_acos_theta4 = (L3**2 + L5**2 - L6_val**2) / (2*L3*L5)
    
    # Clip argument for acos due to potential floating point inaccuracies or invalid geometry
    if not (-1.0 <= arg_acos_theta4 <= 1.0):
        if abs(arg_acos_theta4) > 1.000001: # Allow tiny tolerance for floating point math
            return None
        arg_acos_theta4 = np.clip(arg_acos_theta4, -1.0, 1.0) # Clip to valid range
    
    try:
        theta4_rad = math.acos(arg_acos_theta4)
    except ValueError: 
        return None

    # theta5 calculation
    # Original: asin(sin(theta4 * L3/L6)) + asin(sin(theta1+theta2)*L1/L6)
    # Interpreting theta4 as theta4_rad, and (theta1+theta2) as (theta1_rad+theta2_rad)
    angle_for_sin1 = theta4_rad * L3 / L6_val
    angle_for_sin2 = (theta1_rad + theta2_rad) * L1 / L6_val
    
    # sin(any_angle) is in [-1, 1], so asin(sin(any_angle)) is well-defined and returns angle in [-pi/2, pi/2]
    term1_theta5 = math.asin(math.sin(angle_for_sin1))
    term2_theta5 = math.asin(math.sin(angle_for_sin2))
    theta5_rad = term1_theta5 + term2_theta5

    # theta7 calculation
    # Original: 180-theta5 + theta1
    # Assuming 180 is pi, and theta5, theta1 are in radians (theta5_rad, theta1_rad)
    theta7_rad = math.pi - theta5_rad + theta1_rad

    # E calculation
    # Original: E = (-L2*cos(theta1)+L4*cos(theta7), -L2*sin(theta1)-L4*sin(theta7))
    # Assuming theta1, theta7 are in radians for cos/sin (theta1_rad, theta7_rad)
    Ex = -L2 * math.cos(theta1_rad) + L4 * math.cos(theta7_rad)
    Ey = -L2 * math.sin(theta1_rad) - L4 * math.sin(theta7_rad)

    return (Ex, Ey)

# --- 1: Make a dataset of point E with regard to theta1 and theta2 ---
print("Step 1: Generating dataset...")
theta_inputs = []  # To store (theta1, theta2) targets
E_outputs = []     # To store (Ex, Ey) features

# Define ranges for theta1 and theta2 (in degrees)
# Adjust these ranges and step for more/less data and coverage
theta1_range_deg = np.arange(20, 150.1, 0.1)  # 0 to 180 degrees, step 5
theta2_range_deg = np.arange(-60, 65.1, 0.1)  # 0 to 180 degrees, step 5

num_total_configs = len(theta1_range_deg) * len(theta2_range_deg)
print(f"Total possible (theta1, theta2) configurations to check: {num_total_configs}")

for t1_deg in tqdm(theta1_range_deg, desc="Theta1 progress"):
    for t2_deg in theta2_range_deg:
        E_pos = calculate_E(t1_deg, t2_deg)
        if E_pos is not None:
            # Store features (E position) and targets (thetas)
            E_outputs.append(list(E_pos)) 
            theta_inputs.append([t1_deg, t2_deg])

# Convert to NumPy arrays
X_data = np.array(E_outputs)    # Features for MLP: (Ex, Ey)
y_data = np.array(theta_inputs) # Targets for MLP: (theta1, theta2)

print(f"Dataset generated with {len(X_data)} valid (E_x, E_y) points.")

if len(X_data) == 0:
    print("No valid (E_x, E_y) points generated. Check linkage parameters or theta ranges.")
    print("The linkage might have a very restricted workspace or the chosen theta ranges don't produce valid poses.")
    exit()

# --- 2: Train an MLP model to predict theta1 and theta2 from an E input ---
print("\nStep 2: Training MLP model...")

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_data, y_data, test_size=0.2, random_state=42)

# Scale the features (E_x, E_y coordinates)
# Neural networks usually perform better with scaled input data
scaler_X = StandardScaler()
X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)

# Define and train the MLP Regressor
# Hidden layer sizes, activation, solver, max_iter can be tuned for better performance
mlp = MLPRegressor(hidden_layer_sizes=(128, 64, 32), # Example: 3 hidden layers
                   activation='relu',
                   solver='adam',
                   max_iter=1000,        # Max iterations for training
                   random_state=42,      # For reproducibility
                   early_stopping=True,  # Stop training if validation score isn't improving
                   n_iter_no_change=50,  # Number of iterations with no improvement to wait before stopping
                   alpha=0.0001,         # L2 penalty (regularization term) parameter
                   learning_rate_init=0.001,
                   verbose=False)        # Set to True to see training progress per iteration

print("Training MLP (this might take a moment)...")
mlp.fit(X_train_scaled, y_train)

# Evaluate the model
y_pred_train = mlp.predict(X_train_scaled)
y_pred_test = mlp.predict(X_test_scaled)

mse_train = mean_squared_error(y_train, y_pred_train)
mse_test = mean_squared_error(y_test, y_pred_test)
r2_train = r2_score(y_train, y_pred_train)
r2_test = r2_score(y_test, y_pred_test)

print(f"\nModel Evaluation:")
print(f"Training MSE: {mse_train:.4f} (Average RMSE per angle: {math.sqrt(mse_train/2):.4f} degrees)")
print(f"Test MSE: {mse_test:.4f} (Average RMSE per angle: {math.sqrt(mse_test/2):.4f} degrees)")
print(f"Training R^2 score: {r2_train:.4f}")
print(f"Test R^2 score: {r2_test:.4f}")

# --- 3: Run inference for a given E ---
print("\nStep 3: Running inference...")

if len(X_test) > 0:
    # Example: Use the first point from the test set for inference
    E_input_example_coords = X_test[0] # This is the (Ex, Ey) coordinate pair
    true_thetas_example = y_test[0]    # These are the corresponding (theta1, theta2)

    print(f"\nExample Inference:")
    print(f"Input E (Ex, Ey): ({E_input_example_coords[0]:.2f}, {E_input_example_coords[1]:.2f})")
    print(f"True Thetas (theta1, theta2): ({true_thetas_example[0]:.2f}, {true_thetas_example[1]:.2f}) degrees")

    # Scale the input E for prediction (using the same scaler_X fitted on training data)
    E_input_scaled = scaler_X.transform(np.array([E_input_example_coords]))

    # Predict thetas
    predicted_thetas = mlp.predict(E_input_scaled)[0] # [0] because predict returns a 2D array
    print(f"Predicted Thetas (theta1, theta2): ({predicted_thetas[0]:.2f}, {predicted_thetas[1]:.2f}) degrees")

    # Calculate error for this specific prediction
    error_theta1 = abs(predicted_thetas[0] - true_thetas_example[0])
    error_theta2 = abs(predicted_thetas[1] - true_thetas_example[1])
    print(f"Prediction Error: d_theta1 = {error_theta1:.2f} deg, d_theta2 = {error_theta2:.2f} deg")

    # Example with a custom E point (ensure it's plausible for the workspace)
    # To find a plausible point, you could look at the X_data min/max values.
    # Let's try a point near the center of the generated workspace if available.
    if X_data.shape[0] > 0:
        E_mid_x = (X_data[:,0].min() + X_data[:,0].max()) / 2
        E_mid_y = (X_data[:,1].min() + X_data[:,1].max()) / 2
        E_custom = np.array([[E_mid_x, E_mid_y]]) 
        
        E_custom_scaled = scaler_X.transform(E_custom)
        predicted_custom = mlp.predict(E_custom_scaled)[0]
        print(f"\nCustom Input E ({E_custom[0,0]:.2f}, {E_custom[0,1]:.2f}): Predicted Thetas ({predicted_custom[0]:.2f}, {predicted_custom[1]:.2f}) degrees")
        # We can verify this prediction by feeding it back into forward kinematics
        E_recalculated = calculate_E(predicted_custom[0], predicted_custom[1])
        if E_recalculated:
            print(f"  Forward kinematics for predicted thetas: ({E_recalculated[0]:.2f}, {E_recalculated[1]:.2f})")
            dist_error = math.sqrt((E_recalculated[0]-E_custom[0,0])**2 + (E_recalculated[1]-E_custom[0,1])**2)
            print(f"  Distance error between custom E and recalculated E: {dist_error:.2f}")
        else:
            print(f"  Forward kinematics for predicted thetas resulted in an invalid configuration.")


else:
    print("Test set is empty, cannot run example inference.")


# --- Optional: Plotting for visualization ---
# Plot generated E points (workspace)
plt.figure(figsize=(8, 6))
plt.scatter(X_data[:, 0], X_data[:, 1], s=5, alpha=0.3, label='Generated E points (Workspace)')
if len(X_test) > 0:
    plt.scatter(E_input_example_coords[0], E_input_example_coords[1], color='red', s=50, marker='x', label='Test E Point for Inference')
plt.title('Workspace of the Manipulator (Generated E points)')
plt.xlabel('Ex (mm)')
plt.ylabel('Ey (mm)')
plt.legend()
plt.grid(True)
plt.axis('equal') # Important for correct aspect ratio of workspace
plt.show()

# Plot true vs. predicted for theta1 and theta2 on the test set
if len(X_test) > 0:
    fig, axs = plt.subplots(1, 2, figsize=(15, 6))

    # Theta1
    axs[0].scatter(y_test[:, 0], y_pred_test[:, 0], alpha=0.5, s=10)
    axs[0].plot([y_test[:, 0].min(), y_test[:, 0].max()], [y_test[:, 0].min(), y_test[:, 0].max()], 'k--', lw=2, label="Ideal")
    axs[0].set_xlabel('True Theta1 (degrees)')
    axs[0].set_ylabel('Predicted Theta1 (degrees)')
    axs[0].set_title(f'Theta1 Prediction (Test R2: {r2_score(y_test[:, 0], y_pred_test[:, 0]):.3f})')
    axs[0].grid(True)
    axs[0].legend()

    # Theta2
    axs[1].scatter(y_test[:, 1], y_pred_test[:, 1], alpha=0.5, s=10)
    axs[1].plot([y_test[:, 1].min(), y_test[:, 1].max()], [y_test[:, 1].min(), y_test[:, 1].max()], 'k--', lw=2, label="Ideal")
    axs[1].set_xlabel('True Theta2 (degrees)')
    axs[1].set_ylabel('Predicted Theta2 (degrees)')
    axs[1].set_title(f'Theta2 Prediction (Test R2: {r2_score(y_test[:, 1], y_pred_test[:, 1]):.3f})')
    axs[1].grid(True)
    axs[1].legend()

    plt.tight_layout()
    plt.show()

print("\nProgram finished.")