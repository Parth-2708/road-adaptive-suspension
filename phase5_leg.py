import numpy as np
import matplotlib.pyplot as plt

# Car values
m_w = 40         # mass of wheel (kg)
k_s = 18000      # stiffness of normal spring (N/m)
c_s = 900        # normal damper (Ns/m)
k_t = 180000     # stiffness of tyre (N/m)
m_empty = 300    # mass of body with empty car (kg)

# Leg values: two bones joined at a knee, like a bent leg
# (chosen so the empty car sits the same and feels as stiff as the normal one)
L = 0.25                       # length of each bone (m)
park = np.radians(45)          # angle of each bone when parked, empty car
free = np.radians(63.1)        # angle where the knee spring is relaxed
k_knee = 1645                  # stiffness of knee spring (Nm/rad)
c_knee = 56                    # damping at the knee (Nms/rad)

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

# Force of the leg. H = height of the leg, v = how fast it is getting shorter
def leg_force(H, v):
    angle = np.arcsin(H / (2 * L))               # angle of the bones at this height
    angle_speed = v / (2 * L * np.cos(angle))    # how fast the knee is bending
    torque = k_knee * (free - angle) + c_knee * angle_speed    # turning force at the knee
    return torque / (L * np.cos(angle))          # upward push on the body

# Force of the normal suspension. squeeze is measured from the parked, empty car
def normal_force(squeeze, v):
    return m_empty * 9.81 + k_s * squeeze + c_s * v

# Upward push for any squeeze (m) and squeezing speed (m/s)
def force(kind, squeeze, v):
    if kind == "leg":
        return leg_force(2 * L * np.sin(park) - squeeze, v)
    return normal_force(squeeze, v)

# Drive the whole road and give the scores
def drive(kind, m_b):
    W = (m_b + m_w) * 9.81             # weight on the tyre when parked (N)

    # find how far this load squeezes the suspension when parked
    sag = 0
    while force(kind, sag, 0) < m_b * 9.81:
        sag = sag + 0.0001

    x_b, v_b, x_w, v_w = 0, 0, 0, 0    # body height, body speed, wheel height, wheel speed
    a_b_all = np.zeros(len(t))         # body acceleration at every time
    F_t_all = np.zeros(len(t))         # extra tyre force at every time

    for i in range(len(t)):
        F_s = force(kind, sag + x_w - x_b, v_w - v_b) - m_b * 9.81    # extra suspension force
        F_t = max(k_t * (x_r[i] - x_w), -W)                           # extra tyre force
        a_b = F_s / m_b                                # acceleration of body
        a_w = (F_t - F_s) / m_w                        # acceleration of wheel
        a_b_all[i], F_t_all[i] = a_b, F_t

        v_b = v_b + a_b * dt
        v_w = v_w + a_w * dt
        x_b = x_b + v_b * dt
        x_w = x_w + v_w * dt

    return a_b_all, F_t_all / W * 100, sag

real_road = np.array(real_road)
good = real_road != "D"      # times on good roads (A and B)
poor = real_road == "D"      # times on the poor road (D)

for name, m_b in [("Empty car", 300), ("Full car", 400)]:
    print(name)
    for kind in ["normal", "leg"]:
        a_b, F_t, sag = drive(kind, m_b)
        print(f"  {kind}: good road comfort = {rms(a_b[good]):.3f}, poor road comfort = {rms(a_b[poor]):.2f}, "
              f"poor road grip = {rms(F_t[poor]):.1f} %, sits lower by {sag * 1000:.0f} mm")

# Plot force against squeeze
squeeze = np.linspace(-0.06, 0.12, 100)
plt.plot(squeeze * 1000, [force("normal", s, 0) for s in squeeze], label="Normal spring")
plt.plot(squeeze * 1000, [force("leg", s, 0) for s in squeeze], label="Leg")
plt.axhline(300 * 9.81, color="k", linestyle=":", label="Empty car weight")
plt.axhline(400 * 9.81, color="k", linestyle="--", label="Full car weight")
plt.xlabel("Squeeze (mm)")
plt.ylabel("Force (N)")
plt.legend()
plt.grid()
plt.show()