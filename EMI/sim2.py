import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button

# --- Simulation Parameters ---
N = 100              # Grid resolution
L = 10.0             # Domain size (-5 to 5)
iters = 1500         # Number of solver iterations
mu_0 = 1.0           # Permeability of free space
mu_steel = 500.0     # Relative permeability of steel
brush_radius = 2     # Radius of the drawing brush in grid cells

# Setup the grid
x = np.linspace(-L/2, L/2, N)
y = np.linspace(-L/2, L/2, N)
X, Y = np.meshgrid(x, y)
dx = x[1] - x[0]

# Setup the current density Jz (Wire at the center)
Jz = np.zeros((N, N))
Jz[N//2, N//2] = 100.0 / (dx**2)

# Global states
current_B_mag = None
steel_mask = np.zeros((N, N), dtype=bool) # Tracks where the steel is
is_drawing = False

def calculate_field():
    """Solves the magnetostatic BVP using the drawn steel mask."""
    mu = np.ones((N, N)) * mu_0
    
    # Apply steel permeability wherever the mask is True
    mu[steel_mask] = mu_steel * mu_0
    
    nu = 1.0 / mu
    nu_x = 0.5 * (nu[:, 1:] + nu[:, :-1])
    nu_y = 0.5 * (nu[1:, :] + nu[:-1, :])
    
    nu_e = nu_x[1:-1, 1:]   
    nu_w = nu_x[1:-1, :-1]  
    nu_n = nu_y[1:, 1:-1]   
    nu_s = nu_y[:-1, 1:-1]  
    sum_nu = nu_e + nu_w + nu_n + nu_s
    
    Az = np.zeros((N, N))
    
    for _ in range(iters):
        term_e = nu_e * Az[1:-1, 2:]
        term_w = nu_w * Az[1:-1, :-2]
        term_n = nu_n * Az[2:, 1:-1]
        term_s = nu_s * Az[:-2, 1:-1]
        
        Az[1:-1, 1:-1] = (term_e + term_w + term_n + term_s + Jz[1:-1, 1:-1] * dx**2) / sum_nu
        
    grad_y, grad_x = np.gradient(Az, dx, dx)
    Bx = grad_y
    By = -grad_x
    B_mag = np.sqrt(Bx**2 + By**2)
    
    return Az, B_mag

# --- Interactive GUI Setup ---
fig, ax = plt.subplots(figsize=(8, 8))
plt.subplots_adjust(bottom=0.15) # Less bottom space needed now without sliders
ax.set_aspect('equal')

# Plot objects
steel_overlay = None
cursor_text = ax.text(0.02, 0.95, 'Draw on the grid with your mouse...', 
                      transform=ax.transAxes, color='white', fontsize=10, 
                      bbox=dict(facecolor='black', alpha=0.7, edgecolor='none'), zorder=10)

def generate_steel_rgba():
    """Generates an RGBA image array to display the cyan steel mask."""
    rgba = np.zeros((N, N, 4))
    rgba[..., 0] = 0.0 # R
    rgba[..., 1] = 1.0 # G
    rgba[..., 2] = 1.0 # B
    rgba[..., 3] = np.where(steel_mask, 0.5, 0.0) # 50% opacity where steel exists
    return rgba

def update_plot(val=None):
    global current_B_mag, steel_overlay, cursor_text
    
    # Calculate the physics
    Az, B_mag = calculate_field()
    current_B_mag = B_mag 
    
    # Redraw the entire plot
    ax.clear()
    ax.set_aspect('equal')
    ax.set_title("Magnetic Field Simulation (Draw to add steel)")
    ax.set_xlabel("X Position")
    ax.set_ylabel("Y Position")
    
    # 1. Background Field
    ax.pcolormesh(X, Y, np.log10(B_mag + 1e-6), cmap='magma', shading='auto')
    
    # 2. Flux Lines
    ax.contour(X, Y, Az, levels=25, colors='white', linewidths=0.8, alpha=0.7)
    
    # 3. Steel Overlay (Using imshow for fast visual updates)
    steel_overlay = ax.imshow(generate_steel_rgba(), extent=[-L/2, L/2, -L/2, L/2], 
                              origin='lower', zorder=5)
    
    # 4. Center Wire
    ax.plot(0, 0, 'wo', markersize=6, zorder=6)
    ax.plot(0, 0, 'k+', markersize=4, zorder=6)
    
    # Re-add text
    cursor_text = ax.text(0.02, 0.95, 'Ready.', transform=ax.transAxes, color='white', 
                          fontsize=10, bbox=dict(facecolor='black', alpha=0.7, edgecolor='none'),
                          zorder=10)
    
    fig.canvas.draw_idle()

# --- Mouse Event Handlers ---
def draw_brush(x_val, y_val):
    """Updates the steel mask at the given coordinates."""
    # Convert physical coordinates back to grid indices
    i = int(np.clip(round((x_val + L/2) / dx), 0, N-1))
    j = int(np.clip(round((y_val + L/2) / dx), 0, N-1))
    
    # Apply a "brush" by setting a localized square of cells to True
    i_min, i_max = max(0, i - brush_radius), min(N, i + brush_radius + 1)
    j_min, j_max = max(0, j - brush_radius), min(N, j + brush_radius + 1)
    
    steel_mask[j_min:j_max, i_min:i_max] = True
    
    # Fast update of just the visual overlay, skipping a full plot recalculation
    if steel_overlay is not None:
        steel_overlay.set_data(generate_steel_rgba())
        fig.canvas.draw_idle()

def on_mouse_press(event):
    global is_drawing
    if event.inaxes == ax and event.button == 1: # Left click
        is_drawing = True
        draw_brush(event.xdata, event.ydata)

def on_mouse_release(event):
    global is_drawing
    if event.button == 1:
        is_drawing = False

def on_mouse_move(event):
    if event.inaxes != ax: return
    
    # 1. Handle Drawing
    if is_drawing:
        draw_brush(event.xdata, event.ydata)
        
    # 2. Handle Cursor Readout (from previous step)
    elif current_B_mag is not None:
        x_val, y_val = event.xdata, event.ydata
        i = int(np.clip(round((x_val + L/2) / dx), 0, N-1))
        j = int(np.clip(round((y_val + L/2) / dx), 0, N-1))
        b_val = current_B_mag[j, i]
        cursor_text.set_text(f"Pos: ({x_val:.2f}, {y_val:.2f}) \n|B| Strength: {b_val:.2f}")
        fig.canvas.draw_idle()

# Bind events
fig.canvas.mpl_connect('button_press_event', on_mouse_press)
fig.canvas.mpl_connect('button_release_event', on_mouse_release)
fig.canvas.mpl_connect('motion_notify_event', on_mouse_move)

# --- Buttons ---
ax_clear = plt.axes([0.2, 0.03, 0.2, 0.06])
ax_recalc = plt.axes([0.6, 0.03, 0.2, 0.06])

btn_clear = Button(ax_clear, 'Clear Steel', color='lightcoral', hovercolor='0.9')
btn_recalc = Button(ax_recalc, 'Recalculate', color='lightgreen', hovercolor='0.9')

def clear_steel(val):
    steel_mask.fill(False)
    if steel_overlay is not None:
        steel_overlay.set_data(generate_steel_rgba())
        fig.canvas.draw_idle()

btn_clear.on_clicked(clear_steel)
btn_recalc.on_clicked(update_plot)

# Initial render
update_plot()
plt.show()