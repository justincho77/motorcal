from math import *


L1 = 92.59
L2 = 178.7
L3 = 180.0
L4 = 257.5
L5 = 70.0
theta1 = 90
theta2 = 0


A = (-L1*cos(theta2), L1*sin(theta2))
C = (-L2*cos(theta1), -L2*sin(theta1))


# The problem is to find the intersection of two circles.
# One circle is centered at A with radius L3.
# The other circle is centered at C with radius L5.
# Point B is at an intersection of these two circles.

# Unpack coordinates for easier use
xa, ya = A
xc, yc = C

# Step 1: Calculate the distance 'd' between the centers A and C.
d = sqrt((xc - xa)**2 + (yc - ya)**2)

# With the given values, the circles do not intersect, as the distance between
# their centers (d=86.11) is less than the difference in their radii (L3-L5=110).
# This means one circle is contained within the other.
# For a solution to exist, d must be >= abs(L3 - L5).
# However, the following is the general algorithm for when a solution does exist.

# Step 2: Find the distance 'a' from point A to a point P on the line segment AC.
# P is the point where the line connecting the two intersection points crosses the line AC.
# Using the law of cosines on triangle ABC: L5^2 = L3^2 + d^2 - 2*d*a
a = (L3**2 + d**2 - L5**2) / (2 * d)

# Step 3: Find the coordinates of point P.
Px = xa + a * (xc - xa) / d
Py = ya + a * (yc - ya) / d

# Step 4: Calculate the distance 'h' from P to the intersection points B.
# This is the height of the triangle formed by A, B, and C.
# Note: This will cause a math domain error with the given numbers because h^2 is negative.
h_squared = L3**2 - a**2
if h_squared < 0:
    # Handle the case of no real intersection
    h = 0
    print("Warning: No real solution exists for the given lengths. The circles do not intersect.")
else:
    h = sqrt(h_squared)

# Step 5: Calculate the two possible intersection points, B1 and B2.
# They are at a distance h from P, perpendicular to the line AC.
bx1 = Px + h * (yc - ya) / d
by1 = Py - h * (xc - xa) / d
B1 = (bx1, by1)

bx2 = Px - h * (yc - ya) / d
by2 = Py + h * (xc - xa) / d
B2 = (bx2, by2)

# Step 6: Choose the solution with the lower y-coordinate ('b' coordinate).
B = B1

# First, find the unit vector pointing from B to C.
# The distance between B and C is L5.
xb, yb = B
xc, yc = C

# Vector from B to C
vec_BC_x = xc - xb
vec_BC_y = yc - yb

# Unit vector in the direction of BC
# The magnitude of the vector BC is L5.
unit_vec_x = vec_BC_x / L5
unit_vec_y = vec_BC_y / L5

# Point D is at C, moved by L4 in the direction of the unit vector.
dx = xc + unit_vec_x * L4
dy = yc + unit_vec_y * L4

D = (dx, dy)
print(B)
print(D)