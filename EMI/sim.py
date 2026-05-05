import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
import matplotlib.patches as patches

# --- Simulation Parameters ---
N = 100              # Grid resolution
L = 10.0             # Domain size (-5 to 5)
iters = 1500         # Number of solver iterations
mu_0 = 1.0           # Permeability of free space (normalized)
mu_steel = 500.0     # Relative permeability of steel

# Setup the grid
x = np.linspace(-L/2, L/2, N)
y = np.linspace(-L/2, L/2, N)
X, Y = np.meshgrid(x, y)
dx = x[1] - x[0]

# Setup the current density Jz (Wire at the center)
Jz = np.zeros((N, N))
Jz[N//2, N//2] = 100.0 / (dx**2)

# Global variable to store the latest field calculation for the cursor 
current_B_mag = None

def calculate_field(s_x, s_y, s_w, s_h):
    """Solves the magnetostatic BVP using a finite difference method."""
    mu = np.ones((N, N)) * mu_0
    
    mask = (X >= s_x) & (X <= s_x + s_w) & (Y >= s_y) & (Y <= s_y + s_h)
    mu[mask] = mu_steel * mu_0
    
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
plt.subplots_adjust(bottom=0.35)
ax.set_aspect('equal')

# Initial steel geometry parameters
init_x, init_y = 1.0, -1.0
init_w, init_h = 2.0, 2.0

# Initial plot objects
mesh = None
contours = None
steel_patch = None

# Text box to display the cursor readout
cursor_text = ax.text(0.02, 0.95, '', transform=ax.transAxes, color='white', 
                      fontsize=10, bbox=dict(facecolor='black', alpha=0.7, edgecolor='none'),
                      zorder=10) # High zorder to keep it on top

def update_plot(val=None):
    global mesh, contours, steel_patch, current_B_mag, cursor_text
    
    sx = slider_x.val
    sy = slider_y.val
    sw = slider_w.val
    sh = slider_h.val
    
    Az, B_mag = calculate_field(sx, sy, sw, sh)
    
    # Store globally so the mouse event can access the data
    current_B_mag = B_mag 
    
    ax.clear()
    ax.set_aspect('equal')
    ax.set_title("Magnetic Field Simulation")
    ax.set_xlabel("X Position")
    ax.set_ylabel("Y Position")
    
    mesh = ax.pcolormesh(X, Y, np.log10(B_mag + 1e-6), cmap='magma', shading='auto')
    contours = ax.contour(X, Y, Az, levels=25, colors='white', linewidths=0.8, alpha=0.7)
    
    ax.plot(0, 0, 'wo', markersize=6, label='Current Wire')
    ax.plot(0, 0, 'k+', markersize=4)
    
    steel_patch = patches.Rectangle((sx, sy), sw, sh, linewidth=2, edgecolor='cyan', 
                                    facecolor='none', hatch='///', label='Steel Geometry')
    ax.add_patch(steel_patch)
    ax.legend(loc='lower right')
    
    # Re-add the cursor text box after clearing the axis
    cursor_text = ax.text(0.02, 0.95, 'Hover over the plot...', transform=ax.transAxes, color='white', 
                          fontsize=10, bbox=dict(facecolor='black', alpha=0.7, edgecolor='none'),
                          zorder=10)
    
    fig.canvas.draw_idle()

# --- Mouse Hover Event Handler ---
def on_mouse_move(event):
    if event.inaxes == ax and current_B_mag is not None:
        x_val, y_val = event.xdata, event.ydata
        
        # Convert physical coordinates back to grid indices
        # We shift by L/2 because our grid goes from -L/2 to L/2
        i = int(np.clip(round((x_val + L/2) / dx), 0, N-1))
        j = int(np.clip(round((y_val + L/2) / dx), 0, N-1))
        
        # Retrieve the field strength at that specific index
        b_val = current_B_mag[j, i]
        
        # Update the text box
        cursor_text.set_text(f"Pos: ({x_val:.2f}, {y_val:.2f}) \n|B| Strength: {b_val:.2f}")
        fig.canvas.draw_idle()

# Bind the mouse motion event to our figure
fig.canvas.mpl_connect('motion_notify_event', on_mouse_move)

# --- Sliders & Buttons ---
axcolor = 'lightgoldenrodyellow'
ax_x = plt.axes([0.15, 0.25, 0.65, 0.03], facecolor=axcolor)
ax_y = plt.axes([0.15, 0.20, 0.65, 0.03], facecolor=axcolor)
ax_w = plt.axes([0.15, 0.15, 0.65, 0.03], facecolor=axcolor)
ax_h = plt.axes([0.15, 0.10, 0.65, 0.03], facecolor=axcolor)
ax_button = plt.axes([0.4, 0.03, 0.2, 0.05])

slider_x = Slider(ax_x, 'Steel X', -4.0, 4.0, valinit=init_x)
slider_y = Slider(ax_y, 'Steel Y', -4.0, 4.0, valinit=init_y)
slider_w = Slider(ax_w, 'Width', 0.5, 5.0, valinit=init_w)
slider_h = Slider(ax_h, 'Height', 0.5, 5.0, valinit=init_h)
btn_recalc = Button(ax_button, 'Recalculate', color='lightgreen', hovercolor='0.975')

btn_recalc.on_clicked(update_plot)
update_plot()
plt.show()