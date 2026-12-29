import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# Car values
m_b = 300        # mass of body (kg)
m_w = 40         # mass of wheel (kg)
k_s = 18000      # stiffness of suspension spring (N/m)
k_t = 180000     # stiffness of tyre (N/m)
W = (m_b + m_w) * 9.81     # weight on the tyre when parked (N)

# Drive
speed = 60 / 3.6                   # car speed, 60 km/h in m/s
t = np.linspace(0, 12, 12001)      # time from 0 to 12 s
x = speed * t                      # distance covered at every time (m)

# Road roughness from ISO 8608
roads = {"A": 16e-6, "B": 64e-6, "C": 256e-6, "D": 1024e-6}

n = np.arange(0.005, 3, 0.005)     # waves per metre
dn = 0.005                         # gap between the n values
np.random.seed(1)                                    # same random road every time
phase = np.random.uniform(0, 2 * np.pi, len(n))      # random starting point for each wave

# Makes a road by adding many sine waves 
def make_road(G):
    x_r = np.zeros(len(x))
    for i in range(len(n)):
        G_n = G * (n[i] / 0.1) ** -2
        height = np.sqrt(2 * G_n * dn)
        x_r = x_r + height * np.sin(2 * np.pi * n[i] * x + phase[i])
    return x_r - x_r[0]            # shift the road so it starts at height 0

# Equations of motion
def car(t_now, state, x_r, c_s):
    x_b, v_b, x_w, v_w = state             # body height, body speed, wheel height, wheel speed
    road_now = np.interp(t_now, t, x_r)    # road height at this moment

    F_s = k_s * (x_w - x_b) + c_s * (v_w - v_b)    # suspension force
    F_t = k_t * (road_now - x_w)                   # extra tyre force (above the parked weight)
    F_t = max(F_t, -W)                             # tyre can push the road but can't pull it

    a_b = F_s / m_b              # acceleration of body
    a_w = (F_t - F_s) / m_w      # acceleration of wheel
    return [v_b, a_b, v_w, a_w]

# RMS = average size of something that goes up and down
def rms(y):
    return np.sqrt(np.mean(y ** 2))

# Drive on one road with one damper and give the three scores
def ride(x_r, c_s):
    sol = solve_ivp(car, [0, 12], [0, 0, 0, 0], t_eval=t, max_step=0.005, args=(x_r, c_s))
    x_b, v_b, x_w, v_w = sol.y
    a_b = (k_s * (x_w - x_b) + c_s * (v_w - v_b)) / m_b    # acceleration of body
    F_t = np.maximum(k_t * (x_r - x_w), -W)                # extra tyre force

    comfort = rms(a_b)                          # shaking of the body (m/s^2)
    grip = rms(F_t) / W * 100                   # change in tyre force (% of parked weight)
    travel = np.max(np.abs(x_w - x_b)) * 1000   # biggest suspension movement (mm)
    return comfort, grip, travel

dampers = [300, 600, 900, 1200, 1500, 2000, 3000]    # damper values to try (Ns/m)
grip_limit = 40                                      # our own limit for a safe grip score (%)

for name, G in roads.items():
    x_r = make_road(G)
    comforts, grips = [], []           # scores of all dampers on this road
    best_c, best_comfort = None, 999   # best damper found so far

    print(f"Road {name}")
    for c_s in dampers:
        comfort, grip, travel = ride(x_r, c_s)
        comforts.append(comfort)
        grips.append(grip)
        print(f"  damper {c_s}: comfort = {comfort:.2f}, grip = {grip:.1f} %, travel = {travel:.1f} mm")

        # keep this damper if grip is safe and it is more comfortable than the best so far
        if grip < grip_limit and comfort < best_comfort:
            best_c, best_comfort = c_s, comfort

    print(f"  best damper = {best_c}")
    plt.plot(comforts, grips, "o-", label=f"Road {name}")

plt.axhline(grip_limit, color="k", linestyle="--", label="Grip limit")
plt.xlabel("Comfort score (m/s^2), lower is better")
plt.ylabel("Grip score (%), lower is better")
plt.legend()
plt.grid()
plt.show()