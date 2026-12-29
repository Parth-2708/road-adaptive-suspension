import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# Car values
m_b = 300        # mass of body (kg)
m_w = 40         # mass of wheel (kg)
k_s = 18000      # stiffness of suspension spring (N/m)
k_t = 180000     # stiffness of tyre (N/m)
W = (m_b + m_w) * 9.81     # weight on the tyre when parked (N)

# Skyhook damper values
c_soft = 300     # soft setting (Ns/m)
c_hard = 1500    # hard setting (Ns/m)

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

# Skyhook rule: choose soft or hard from the body and wheel speeds
def skyhook(v_b, v_w):
    if v_b * (v_b - v_w) > 0:    # damper force would slow the body down
        return c_hard
    return c_soft                # damper force would push the body more

# Equations of motion
def car(t_now, state, x_r, damper):
    x_b, v_b, x_w, v_w = state             # body height, body speed, wheel height, wheel speed
    road_now = np.interp(t_now, t, x_r)    # road height at this moment

    if damper == "skyhook":
        c_s = skyhook(v_b, v_w)            # changes all the time
    else:
        c_s = damper                       # normal damper, fixed value

    F_s = k_s * (x_w - x_b) + c_s * (v_w - v_b)    # suspension force
    F_t = k_t * (road_now - x_w)                   # extra tyre force (above the parked weight)
    F_t = max(F_t, -W)                             # tyre can push the road but can't pull it

    a_b = F_s / m_b              # acceleration of body
    a_w = (F_t - F_s) / m_w      # acceleration of wheel
    return [v_b, a_b, v_w, a_w]

# RMS = average size of something that goes up and down
def rms(y):
    return np.sqrt(np.mean(y ** 2))

# Drive on one road with one damper and give the scores and body acceleration
def ride(x_r, damper):
    sol = solve_ivp(car, [0, 12], [0, 0, 0, 0], t_eval=t, max_step=0.005, args=(x_r, damper))
    x_b, v_b, x_w, v_w = sol.y

    # damper value at every time
    if damper == "skyhook":
        c_s = np.array([skyhook(v_b[i], v_w[i]) for i in range(len(t))])
    else:
        c_s = damper

    a_b = (k_s * (x_w - x_b) + c_s * (v_w - v_b)) / m_b    # acceleration of body
    F_t = np.maximum(k_t * (x_r - x_w), -W)                # extra tyre force

    comfort = rms(a_b)                          # shaking of the body (m/s^2)
    grip = rms(F_t) / W * 100                   # change in tyre force (% of parked weight)
    travel = np.max(np.abs(x_w - x_b)) * 1000   # biggest suspension movement (mm)
    return comfort, grip, travel, a_b

# Compare normal dampers with skyhook
for name, G in roads.items():
    x_r = make_road(G)
    print(f"Road {name}")
    for damper in [900, 1500, "skyhook"]:
        comfort, grip, travel, a_b = ride(x_r, damper)
        print(f"  {damper}: comfort = {comfort:.2f}, grip = {grip:.1f} %, travel = {travel:.1f} mm")

        # plot only road D, normal 900 and skyhook
        if name == "D" and damper != 1500:
            plt.plot(t, a_b, label=damper)

plt.xlim(5, 8)     # show only 5 to 8 s so it is easy to see
plt.xlabel("Time (s)")
plt.ylabel("Body acceleration (m/s^2)")
plt.title("Road D")
plt.legend()
plt.grid()
plt.show()