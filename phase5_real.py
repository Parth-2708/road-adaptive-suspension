import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# Train the ML model (same as Phase 4)
data = pd.read_csv("road_data.csv")
data["body_fixed"] = data["body_rms"] / np.sqrt(data["speed"])      # body shaking without the effect of speed
data["wheel_fixed"] = data["wheel_rms"] / np.sqrt(data["speed"])    # wheel shaking without the effect of speed
features = ["speed", "c_soft", "body_fixed", "wheel_fixed"]
model = RandomForestClassifier(n_estimators=200, random_state=1)
model.fit(data[features], data["road"])

# Car values
m_w = 40         # mass of wheel (kg)
k_s = 18000      # stiffness of suspension spring (N/m)
k_t = 180000     # stiffness of tyre (N/m)
c_hard = 1500    # hard setting of skyhook (Ns/m)

# Soft setting to use on each road
setting = {"A": 300, "B": 300, "C": 300, "D": 900}

# Drive
speed = 60                       # car speed (km/h)
dt = 0.001                       # time step (s)
t = np.arange(0, 60, dt)         # 60 s drive
x = speed / 3.6 * t              # distance covered (m)

# The road changes every 15 s: A, then D, then B, then D
roads = {"A": 16e-6, "B": 64e-6, "C": 256e-6, "D": 1024e-6}
plan = ["A", "D", "B", "D"]
real_road = [plan[int(ti // 15)] for ti in t]    # road class at every time

# Make a road with roughness 1, then scale it for each class
np.random.seed(5)
n = np.arange(0.01, 3, 0.002)    # waves per metre
dn = 0.002                       # gap between the n values
x_r = np.zeros(len(t))
for ni in n:
    height = np.sqrt(2 * (ni / 0.1) ** -2 * dn)
    x_r = x_r + height * np.sin(2 * np.pi * ni * x + np.random.uniform(0, 2 * np.pi))

scale = np.array([np.sqrt(roads[r]) for r in real_road])         # rougher road = bigger scale
scale = np.convolve(scale, np.ones(1000) / 1000, mode="same")    # change slowly over 1 s, no sudden step
x_r = x_r * scale
x_r = x_r - x_r[0]

# RMS = average size of something that goes up and down
def rms(y):
    return np.sqrt(np.mean(y ** 2))

# Drive the whole road. mode = "normal", "skyhook" or "adaptive". c = damper or soft setting
# m_b = mass of body (kg), delay = damper delay (ms), noise = sensor error (m/s^2)
def drive(mode, c, m_b, delay, noise):
    W = (m_b + m_w) * 9.81             # weight on the tyre when parked (N)
    x_b, v_b, x_w, v_w = 0, 0, 0, 0    # body height, body speed, wheel height, wheel speed
    a_b_all = np.zeros(len(t))         # body acceleration at every time
    a_w_all = np.zeros(len(t))         # wheel acceleration at every time
    F_t_all = np.zeros(len(t))         # extra tyre force at every time
    v_b_all = np.zeros(len(t))         # body speed at every time
    v_w_all = np.zeros(len(t))         # wheel speed at every time
    guesses = []                       # roads named by the ML

    for i in range(len(t)):
        v_b_all[i], v_w_all[i] = v_b, v_w    # save the speeds

        # every 1 s the ML looks at the last 3 s and names the road
        if mode == "adaptive" and i >= 3000 and i % 1000 == 0:
            error_b = np.random.normal(0, noise, 3000)    # sensor errors
            error_w = np.random.normal(0, noise, 3000)
            body = rms(a_b_all[i-3000:i] + error_b) / np.sqrt(speed)
            wheel = rms(a_w_all[i-3000:i] + error_w) / np.sqrt(speed)
            now = pd.DataFrame([[speed, c, body, wheel]], columns=features)
            road = model.predict(now)[0]
            c = setting[road]          # change the soft setting
            guesses.append((t[i], road))

        # choose the damper value, using old speeds because of the delay
        old = max(i - delay, 0)        # 1 step = 1 ms
        if mode == "normal":
            c_s = c
        elif v_b_all[old] * (v_b_all[old] - v_w_all[old]) > 0:    # skyhook rule
            c_s = c_hard
        else:
            c_s = c

        F_s = k_s * (x_w - x_b) + c_s * (v_w - v_b)    # suspension force
        F_t = max(k_t * (x_r[i] - x_w), -W)            # extra tyre force
        a_b = F_s / m_b                                # acceleration of body
        a_w = (F_t - F_s) / m_w                        # acceleration of wheel
        a_b_all[i], a_w_all[i], F_t_all[i] = a_b, a_w, F_t

        v_b = v_b + a_b * dt
        v_w = v_w + a_w * dt
        x_b = x_b + v_b * dt
        x_w = x_w + v_w * dt

    return a_b_all, F_t_all / W * 100, guesses    # tyre force as % of parked weight

real_road = np.array(real_road)
good = real_road != "D"      # times on good roads (A and B)
poor = real_road == "D"      # times on the poor road (D)

# name, body mass (kg), delay (ms), sensor error (m/s^2)
conditions = [("Ideal", 300, 0, 0),
              ("5 ms delay + noise", 300, 5, 0.2),
              ("10 ms delay + noise", 300, 10, 0.2),
              ("Full car, 5 ms delay + noise", 400, 5, 0.2)]

tests = [("Normal 900", "normal", 900),
         ("Skyhook, soft 600", "skyhook", 600),
         ("Adaptive (ML)", "adaptive", 300)]

for condition, m_b, delay, noise in conditions:
    print(condition)
    for name, mode, c in tests:
        a_b, F_t, guesses = drive(mode, c, m_b, delay, noise)
        print(f"  {name}: good road comfort = {rms(a_b[good]):.3f}, "
              f"poor road comfort = {rms(a_b[poor]):.2f}, poor road grip = {rms(F_t[poor]):.1f} %")