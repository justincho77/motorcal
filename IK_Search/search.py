import numpy as np
import time

# --- Constants ---
L1 = 92.59
L2 = 178.7
L3 = 180.0
L4 = 257.5
L5 = 70.0

# --- 1. Function to calculate D for given theta1, theta2 (VECTORIZED) ---
# This function replaces the previous forward kinematics calculation.
# It calculates the end-effector D = (Dx, Dy).
@np.vectorize
def calculate_D_vectorized(theta1_deg, theta2_deg):
    """
    Calculates the end-effector position D = (Dx, Dy) for given theta1 and theta2.
    This is the forward kinematics based on the provided geometric constraints.
    Angles are expected in degrees and will be converted to radians.
    Returns D as a tuple (Dx, Dy) or (np.nan, np.nan) if the configuration is invalid.
    """
    theta1_rad = np.radians(theta1_deg)
    theta2_rad = np.radians(theta2_deg)

    # --- Step 1: Define points A and C based on input angles ---
    # Using NumPy functions for compatibility with vectorization
    Ax = -L1 * np.cos(theta2_rad)
    Ay = L1 * np.sin(theta2_rad)
    Cx = -L2 * np.cos(theta1_rad)
    Cy = -L2 * np.sin(theta1_rad)
    
    # --- Step 2: Find point B (intersection of two circles) ---
    # Circle 1: Centered at A(Ax, Ay), radius L3
    # Circle 2: Centered at C(Cx, Cy), radius L5
    
    # Distance between centers A and C
    d_sq = (Cx - Ax)**2 + (Cy - Ay)**2
    # Handle case where A and C are coincident
    if d_sq == 0:
        return (np.nan, np.nan)
    d = np.sqrt(d_sq)

    # Check for solvability: circles must intersect or be tangent.
    # The distance between centers must be between |r1-r2| and r1+r2.
    if not (abs(L3 - L5) <= d <= (L3 + L5)):
        # This condition handles both cases: no intersection (too far apart)
        # or one circle contained within the other (too close).
        return (np.nan, np.nan)

    # 'a' is the distance from A to the point P on the line segment AC,
    # where P is the base of the altitude from B to AC.
    a = (L3**2 - L5**2 + d**2) / (2 * d)

    # 'h' is the length of the altitude from B to the line segment AC.
    h_sq = L3**2 - a**2
    # Floating point errors might make h_sq slightly negative, so clamp to 0.
    h = np.sqrt(max(0, h_sq))

    # Coordinates of point P
    Px = Ax + a * (Cx - Ax) / d
    Py = Ay + a * (Cy - Ay) / d

    # There are two possible solutions for B, symmetrical across the line AC.
    # We calculate both and choose the one with the lower y-coordinate.
    B1x = Px + h * (Cy - Ay) / d
    B1y = Py - h * (Cx - Ax) / d

    B2x = Px - h * (Cy - Ay) / d
    B2y = Py + h * (Cx - Ax) / d

    # Choose the point B with the lower 'y' coordinate
    Bx, By = B1x, B1y

    # --- Step 3: Find point D by extending the line from B through C ---
    # Vector from B to C
    vec_BC_x = Cx - Bx
    vec_BC_y = Cy - By
    
    # The magnitude of vector BC should be L5. Division by zero is not an issue
    # as L5 is a non-zero constant.
    
    # Unit vector in the direction of BC
    unit_vec_x = vec_BC_x / L5
    unit_vec_y = vec_BC_y / L5

    # Point D is at C, moved by L4 in the direction of the unit vector.
    Dx = Cx + unit_vec_x * L4
    Dy = Cy + unit_vec_y * L4

    return (Dx, Dy)


# --- 2. Create a dataset of D values (NumPy optimized) ---
def create_D_dataset_numpy(step_deg=0.1):
    """
    Creates a dataset of D values for a range of theta1 and theta2 using NumPy.
    Dataset format: list of dictionaries [{'theta1': t1, 'theta2': t2, 'D': (Dx, Dy)}]
    """
    theta1_start_deg = 20
    theta1_end_deg = 150
    theta2_start_deg = -60
    theta2_end_deg = 65

    print(f'generating dataset using NumPy with step_deg={step_deg}...')

    # Use np.arange for float steps. Add a small epsilon to end_deg to ensure it's included
    epsilon = 1e-9 
    theta1_range = np.arange(theta1_start_deg, theta1_end_deg + epsilon, step_deg)
    theta2_range = np.arange(theta2_start_deg, theta2_end_deg + epsilon, step_deg)

    # Create a meshgrid for all combinations of theta1 and theta2
    theta1_grid, theta2_grid = np.meshgrid(theta1_range, theta2_range)

    # Apply the vectorized function directly to the grids
    # Dx_grid and Dy_grid will be 2D arrays, with np.nan for invalid points
    Dx_grid, Dy_grid = calculate_D_vectorized(theta1_grid, theta2_grid)

    # Flatten the grids for easier processing into a list of dictionaries
    theta1_flat = theta1_grid.flatten()
    theta2_flat = theta2_grid.flatten()
    Dx_flat = Dx_grid.flatten()
    Dy_flat = Dy_grid.flatten()

    # Identify valid points (where Dx is not NaN). We assume if Dx is NaN, Dy is also NaN.
    valid_indices = ~np.isnan(Dx_flat)

    # Construct the dataset using boolean indexing and a list comprehension for efficiency
    dataset = []
    for t1, t2, dx, dy in zip(theta1_flat[valid_indices], theta2_flat[valid_indices], 
                              Dx_flat[valid_indices], Dy_flat[valid_indices]):
        dataset.append({'theta1': t1, 'theta2': t2, 'D': (dx, dy)})

    print(f"Dataset generation complete. Total valid points: {len(dataset)}")
    return dataset

# --- 3. Search the closest D in the dataset (NumPy optimized) ---
def find_closest_D_numpy(dataset, D_target):
    """
    Searches the dataset for the (theta1, theta2) pair that produces a D
    closest to D_target = (Dx_target, Dy_target).
    Uses NumPy for faster distance calculation.
    Returns ( (theta1, theta2), min_distance, D_found ) or (None, float('inf'), None) if dataset is empty.
    """
    if not dataset:
        return None, float('inf'), None

    # Extract all D values into a 2D NumPy array for efficient calculation
    D_values_np = np.array([entry['D'] for entry in dataset])
    
    # Convert D_target to a NumPy array for vectorized subtraction
    D_target_np = np.array(D_target)

    # Calculate the difference vector for all D values
    differences = D_values_np - D_target_np

    # Calculate squared Euclidean distance for all points simultaneously
    squared_distances = np.sum(differences**2, axis=1)

    # Find the index of the minimum squared distance
    min_index = np.argmin(squared_distances)

    # Retrieve the best match details using the index
    min_distance = np.sqrt(squared_distances[min_index])
    best_entry = dataset[min_index]
    
    best_match_thetas = (best_entry['theta1'], best_entry['theta2'])
    D_found_at_best_match = best_entry['D']
            
    return best_match_thetas, min_distance, D_found_at_best_match


# --- Main execution example ---
if __name__ == "__main__":
    print("\n--- Running with updated forward kinematics for end-effector D ---")
    d_dataset = create_D_dataset_numpy(step_deg=0.5) 

    if not d_dataset:
        print("No valid points found in the dataset. Check constants or angle ranges.")
    else:
        print(f"\nFirst 5 entries in the dataset:")
        for i in range(min(5, len(d_dataset))):
            print(d_dataset[i])

        print('\nstarting search')
        t0 = time.time()
        arbitrary_D_target = (100.0, -200.0)
        print(f"\nSearching for D closest to arbitrary target: {arbitrary_D_target}")
        closest_thetas_arb, min_dist_arb, D_found_arb = find_closest_D_numpy(d_dataset, arbitrary_D_target)
        if closest_thetas_arb:
            print(f"  Target D:         {arbitrary_D_target}")
            print(f"  Found D:          {D_found_arb}")
            print(f"  Achieved with:    theta1 = {closest_thetas_arb[0]} deg, theta2 = {closest_thetas_arb[1]} deg")
            print(f"  Distance:         {min_dist_arb:.4f}")
        else:
            print("Could not find any match for arbitrary target.")
        
        print(f'search finished in {time.time()-t0:.2f} seconds')