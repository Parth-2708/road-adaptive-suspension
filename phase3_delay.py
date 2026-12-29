import numpy as np
import matplotlib.pyplot as plt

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
dt = 0.001                         # time step (s)
t = np.arange(0, 12, dt)           # time from 0 to 12 s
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

# RMS = average size of something that goes up and down
def rms(y):
    return np.sqrt(np.mean(y ** 2))

# Drive on one road. We step forward in time ourselves, so we can look back at old speeds
def ride(x_r, damper, delay):
    x_b, v_b, x_w, v_w = 0, 0, 0, 0          # body height, body speed, wheel height, wheel speed
    d = round(delay / dt)                    # delay in number of steps
    v_b_all = np.zeros(len(t))               # body speed at every time
    v_w_all = np.zeros(len(t))               # wheel speed at every time
    a_b_all = np.zeros(len(t))               # body acceleration at every time
    F_t_all = np.zeros(len(t))               # extra tyre force at every time

    for i in range(len(t)):
        v_b_all[i], v_w_all[i] = v_b, v_w    # save the speeds

        if damper == "skyhook":
            old = max(i - d, 0)              # the moment the damper is reacting to
            c_s = skyhook(v_b_all[old], v_w_all[old])
        else:
            c_s = damper

        F_s = k_s * (x_w - x_b) + c_s * (v_w - v_b)    # suspension force
        F_t = max(k_t * (x_r[i] - x_w), -W)            # extra tyre force
        a_b = F_s / m_b                                # acceleration of body
        a_w = (F_t - F_s) / m_w                        # acceleration of wheel
        a_b_all[i], F_t_all[i] = a_b, F_t

        # new value = old value + rate of change * small time
        v_b = v_b + a_b * dt
        v_w = v_w + a_w * dt
        x_b = x_b + v_b * dt
        x_w = x_w + v_w * dt

    return rms(a_b_all), rms(F_t_all) / W * 100        # comfort, grip

# Try different delays on road C
x_r = make_road(roads["C"])
normal_comfort, normal_grip = ride(x_r, 900, 0)
print(f"normal 900: comfort = {normal_comfort:.2f}, grip = {normal_grip:.1f} %")

delays = [0, 5, 10, 15, 20, 30, 40, 50, 75, 100]    # delay (ms)
comforts = []
for delay in delays:
    comfort, grip = ride(x_r, "skyhook", delay / 1000)
    comforts.append(comfort)
    print(f"skyhook, delay {delay} ms: comfort = {comfort:.2f}, grip = {grip:.1f} %")

plt.plot(delays, comforts, "o-", label="Skyhook")
plt.axhline(normal_comfort, color="k", linestyle="--", label="Normal 900")
plt.xlabel("Delay (ms)")
plt.ylabel("Comfort score (m/s^2), lower is better")
plt.legend()
plt.grid()
plt.show()