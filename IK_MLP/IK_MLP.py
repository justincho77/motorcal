from math import sin, cos, tan, asin, acos, sqrt

L1 = 92.59
L2 = 178.7
L3 = 180.0
L4 = 257.5
L5 = 70.0

theta1 = 0
theta2 = 0
L6 = sqrt(L1**2 + L2**2 - 2*L1*L2*cos(theta1 + theta2))

theta4 = acos((L3**2 + L5**2 - L1**2 - L2**2 + 2*L1*L2*cos(theta1+theta2))  /  (2*L3*L5))


theta5 = asin(sin(theta4 * L3/L6)) + asin(sin(theta1+theta2)*L1/L6)
theta7 = 180-theta5 + theta1



E = (-L2*cos(theta1)+L4*cos(theta7), -L2*sin(theta1)-L4*sin(theta7))