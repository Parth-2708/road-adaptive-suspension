import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# Car values
m_b = 300        # mass of body (kg)
m_w = 40         # mass of wheel (kg)
k_s = 18000      # stiffness of suspension spring (N/m)
c_s = 1200       # damping of suspension damper (Ns/m)
k_t = 180000     # stiffness of tyre (N/m)

# Speed bump
speed = 20 / 3.6                   # car speed, 20 km/h in m/s
bump_height = 0.08                 # height of bump (m)
bump_length = 3.0                  # length of bump (m)
bump_start = 0.5                   # time when wheel reaches the bump (s)
bump_time = bump_length / speed    # time taken to cross the bump (s)

# Road height at time t
def road(t):
    if bump_start <= t <= bump_start + bump_time:
        return bump_height * np.sin(np.pi * (t - bump_start) / bump_time)    # on the bump
    return 0.0                                                               # flat road

t = np.linspace(0, 5, 5001)                # time from 0 to 5 s
x_r = np.array([road(ti) for ti in t])     # road height at every time

# Equations of motion
def car(t, state):
    x_b, v_b, x_w, v_w = state
    # x_b = height of body,  v_b = speed of body (up/down)
    # x_w = height of wheel, v_w = speed of wheel (up/down)

    F_s = k_s * (x_w - x_b) + c_s * (v_w - v_b)    # suspension force (spring + damper)
    F_t = k_t * (road(t) - x_w)                    # tyre force

    a_b = F_s / m_b              # acceleration of body
    a_w = (F_t - F_s) / m_w      # acceleration of wheel

    return [v_b, a_b, v_w, a_w]  # how fast x_b, v_b, x_w, v_w are changing

# Solve
start = [0, 0, 0, 0]             # x_b, v_b, x_w, v_w at the start (nothing moving)
sol = solve_ivp(car, [0, 5], start, t_eval=t, max_step=0.002)    # small steps so it doesn't miss the bump
x_b, v_b, x_w, v_w = sol.y       # results at every time

print(f"Highest body position = {x_b.max() * 1000:.1f} mm")

# Plot (x 1000 changes m to mm)
plt.plot(t, x_r * 1000, "k--", label="Road")
plt.plot(t, x_w * 1000, label="Wheel")
plt.plot(t, x_b * 1000, label="Body")
plt.xlabel("Time (s)")
plt.ylabel("Height (mm)")
plt.legend()
plt.grid()
plt.show()