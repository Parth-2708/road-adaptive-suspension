import numpy as np

# Car values
m_w = 40         # mass of wheel (kg)
k_s = 18000      # stiffness of suspension spring (N/m)
k_t = 180000     # stiffness of tyre (N/m)
c_hard = 1500    # hard setting of skyhook (Ns/m)

dt = 0.001                   # time step (s)
t = np.arange(0, 4, dt)      # each drive is 4 s long

n = np.arange(0.01, 3, 0.01)    # waves per metre
dn = 0.01                       # gap between the n values

# Smallest and biggest roughness of each road class (ISO 8608)
roads = {
    "A": (8e-6, 32e-6),
    "B": (32e-6, 128e-6),
    "C": (128e-6, 512e-6),
    "D": (512e-6, 2048e-6),
}

# Makes a random road. G = roughness, x = distance covered
def make_road(G, x):
    x_r = np.zeros(len(x))
    phase = np.random.uniform(0, 2 * np.pi, len(n))    # random starting point for each wave
    for i in range(len(n)):
        G_n = G * (n[i] / 0.1) ** -2
        height = np.sqrt(2 * G_n * dn)
        x_r = x_r + height * np.sin(2 * np.pi * n[i] * x + phase[i])
    return x_r - x_r[0]

# RMS = average size of something that goes up and down
def rms(y):
    return np.sqrt(np.mean(y ** 2))

# One drive with skyhook. Gives body and wheel acceleration
def drive(x_r, m_b, c_soft):
    W = (m_b + m_w) * 9.81                   # weight on the tyre when parked (N)
    x_b, v_b, x_w, v_w = 0, 0, 0, 0          # body height, body speed, wheel height, wheel speed
    a_b_all = np.zeros(len(t))               # body acceleration at every time
    a_w_all = np.zeros(len(t))               # wheel acceleration at every time

    for i in range(len(t)):
        if v_b * (v_b - v_w) > 0:            # skyhook rule
            c_s = c_hard
        else:
            c_s = c_soft

        F_s = k_s * (x_w - x_b) + c_s * (v_w - v_b)    # suspension force
        F_t = max(k_t * (x_r[i] - x_w), -W)            # extra tyre force
        a_b = F_s / m_b                                # acceleration of body
        a_w = (F_t - F_s) / m_w                        # acceleration of wheel
        a_b_all[i], a_w_all[i] = a_b, a_w

        v_b = v_b + a_b * dt
        v_w = v_w + a_w * dt
        x_b = x_b + v_b * dt
        x_w = x_w + v_w * dt

    return a_b_all, a_w_all

np.random.seed(1)          # same random numbers every time
drives = 200               # drives for each road class

file = open("road_data.csv", "w")
file.write("speed,c_soft,body_rms,wheel_rms,road\n")    # column names

for name, (G_min, G_max) in roads.items():
    for k in range(drives):
        # pick random conditions for this drive
        G = np.exp(np.random.uniform(np.log(G_min), np.log(G_max)))    # roughness inside this class
        speed = np.random.uniform(20, 100)       # car speed (km/h)
        m_b = np.random.uniform(300, 400)        # body mass, empty to full car (kg)
        c_soft = np.random.choice([300, 600, 900])    # soft setting of skyhook

        x_r = make_road(G, speed / 3.6 * t)
        a_b, a_w = drive(x_r, m_b, c_soft)

        # add small random errors, like a real sensor
        a_b = a_b + np.random.normal(0, 0.2, len(t))
        a_w = a_w + np.random.normal(0, 0.2, len(t))

        # ignore the first 1 s, while the car is still settling
        body_rms = rms(a_b[1000:])
        wheel_rms = rms(a_w[1000:])

        file.write(f"{speed:.1f},{c_soft},{body_rms:.3f},{wheel_rms:.3f},{name}\n")
    print(f"Road {name} done")

file.close()
print("Saved road_data.csv")