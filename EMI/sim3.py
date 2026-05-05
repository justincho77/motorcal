import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, RectangleSelector

# --- Simulation Parameters ---
# Grid resolution for 0.3mm cells in a 100mm domain
N = 334              
L = 0.1              # Domain size in meters (10 cm)
iters = 2000         # Number of solver iterations
mu_0 = 1.0           
mu_steel = 500.0     

# Setup the physical grid (in meters)
x = np.linspace(-L/2, L/2, N)
y = np.linspace(-L/2, L/2, N)
X, Y = np.meshgrid(x, y)
dx = x[1] - x[0]

# Setup the display grid (in centimeters)
X_cm = X * 100
Y_cm = Y * 100

# Setup the current density Jz (Wire at the center)
Jz = np.zeros((N, N))
Jz[N//2, N//2] = 100.0 / (dx**2)

# Global states
current_B_mag = None
steel_mask = np.zeros((N, N), dtype=bool) 

def calculate_field():
    """Solves the magnetostatic BVP using the drawn steel mask."""
    mu = np.ones((N, N)) * mu_0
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
plt.subplots_adjust(bottom=0.15)
ax.set_aspect('equal')

steel_overlay = None
cursor_text = ax.text(0.02, 0.95, 'Drag a box to draw steel...', 
                      transform=ax.transAxes, color='white', fontsize=10, 
                      bbox=dict(facecolor='black', alpha=0.7, edgecolor='none'), zorder=10)

def generate_steel_rgba():
    """Generates an RGBA image array for the steel mask."""
    rgba = np.zeros((N, N, 4))
    rgba[..., 0] = 0.0 # R
    rgba[..., 1] = 1.0 # G
    rgba[..., 2] = 1.0 # B
    rgba[..., 3] = np.where(steel_mask, 1.0, 0.0) 
    return rgba

def update_plot(val=None):
    global current_B_mag, steel_overlay, cursor_text
    
    cursor_text.set_text("Calculating... Please wait.")
    fig.canvas.draw()
    
    Az, B_mag = calculate_field()
    current_B_mag = B_mag 
    
    ax.clear()
    ax.set_aspect('equal')
    ax.set_title("Magnetic Field Simulation (Drag boxes to draw steel)")
    ax.set_xlabel("X Position (cm)")
    ax.set_ylabel("Y Position (cm)")
    
    # Background Field & Flux Lines
    ax.pcolormesh(X_cm, Y_cm, np.log10(B_mag + 1e-6), cmap='magma', shading='auto')
    ax.contour(X_cm, Y_cm, Az, levels=25, colors='white', linewidths=0.8, alpha=0.7)
    
    # Steel Overlay
    steel_overlay = ax.imshow(generate_steel_rgba(), extent=[-5.0, 5.0, -5.0, 5.0], 
                              origin='lower', zorder=5)
    
    # Center Wire
    ax.plot(0, 0, 'wo', markersize=6, zorder=6)
    ax.plot(0, 0, 'k+', markersize=4, zorder=6)
    
    cursor_text = ax.text(0.02, 0.95, 'Ready. (Drag to draw area)', transform=ax.transAxes, color='white', 
                          fontsize=10, bbox=dict(facecolor='black', alpha=0.7, edgecolor='none'),
                          zorder=10)
    
    fig.canvas.draw_idle()

# --- Mouse Event Handlers ---
def on_select(eclick, erelease):
    """Draws a solid steel rectangle between click and release coordinates."""
    x1_cm, y1_cm = eclick.xdata, eclick.ydata
    x2_cm, y2_cm = erelease.xdata, erelease.ydata
    
    # Convert cm display coordinates back to meters
    x_min, x_max = min(x1_cm, x2_cm) / 100.0, max(x1_cm, x2_cm) / 100.0
    y_min, y_max = min(y1_cm, y2_cm) / 100.0, max(y1_cm, y2_cm) / 100.0
    
    # Convert to matrix indices
    i_min = int(np.clip(round((x_min + L/2) / dx), 0, N-1))
    i_max = int(np.clip(round((x_max + L/2) / dx), 0, N-1))
    j_min = int(np.clip(round((y_min + L/2) / dx), 0, N-1))
    j_max = int(np.clip(round((y_max + L/2) / dx), 0, N-1))
    
    # Apply bounding box to mask
    steel_mask[j_min:j_max+1, i_min:i_max+1] = True
    
    if steel_overlay is not None:
        steel_overlay.set_data(generate_steel_rgba())
        fig.canvas.draw_idle()

def on_mouse_move(event):
    """Handles the hover readout for magnetic field strength."""
    if event.inaxes != ax: return
    
    if current_B_mag is not None:
        x_val_cm, y_val_cm = event.xdata, event.ydata
        x_m = x_val_cm / 100.0
        y_m = y_val_cm / 100.0
        
        i = int(np.clip(round((x_m + L/2) / dx), 0, N-1))
        j = int(np.clip(round((y_m + L/2) / dx), 0, N-1))
        b_val = current_B_mag[j, i]
        cursor_text.set_text(f"Pos: ({x_val_cm:.2f} cm, {y_val_cm:.2f} cm) \n|B| Strength: {b_val:.2f}")
        fig.canvas.draw_idle()

# Bind the hover event to the canvas
fig.canvas.mpl_connect('motion_notify_event', on_mouse_move)

# Initialize the Rectangle Selector for drag-to-draw
selector = RectangleSelector(ax, on_select, useblit=True,
                             button=[1],  # Left click to draw
                             minspanx=5, minspany=5,
                             spancoords='pixels',
                             interactive=False,
                             props=dict(facecolor='cyan', edgecolor='white', alpha=0.4, fill=True))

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

update_plot()
plt.show()