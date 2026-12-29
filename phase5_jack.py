import numpy as np
import matplotlib.pyplot as plt

# Car values
m_w = 40         # mass of wheel (kg)
k_s = 18000      # stiffness of normal spring (N/m)
c_s = 900        # normal damper (Ns/m)
k_t = 180000     # stiffness of tyre (N/m)
m_empty = 300    # mass of body with empty car (kg)

# Jack values: 4 equal bars in a diamond, spring and damper across the middle
L = 0.3                          # length of each bar (m)
park = np.radians(60)            # angle of the bars when parked (from horizontal)
H_park = 2 * L * np.sin(park)    # height of the jack when parked (m)
k_a = 6440                       # stiffness of the spring across the middle (N/m)
c_a = 300                        # damper across the middle (Ns/m)
k_h = 10000                      # stiffness of the upright helper spring (N/m)
F_h = 1470                       # force of the helper spring when parked, half of the empty car (N)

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

# Upward push of the jack. H = height, v = how fast it is getting shorter
# screw = width at which the spring across the middle is relaxed (the screw changes this)
def jack_force(H, v, screw):
    angle = np.arcsin(H / (2 * L))              # angle of the bars at this height
    width = 2 * L * np.cos(angle)               # distance between the side joints
    width_speed = v * np.tan(angle)             # how fast the side joints move apart
    pull = k_a * (width - screw) + c_a * width_speed    # force pulling the side joints together
    helper = F_h + k_h * (H_park - H)           # force of the helper spring
    return pull * np.tan(angle) + helper        # tan(angle) turns the sideways pull into upward push

# Turn the screw until the jack holds this weight at the parked height
def set_screw(m_b):
    screw = 0.3                                 # start loose
    while jack_force(H_park, 0, screw) < m_b * 9.81:
        screw = screw - 0.0001                  # tighten by 0.1 mm
    return screw

# Upward push for any squeeze (m) and squeezing speed (m/s)
def force(kind, squeeze, v, screw):
    if kind == "jack":
        return jack_force(H_park - squeeze, v, screw)
    return m_empty * 9.81 + k_s * squeeze + c_s * v    # normal suspension

# Drive the whole road and give the scores
def drive(kind, m_b, screw):
    W = (m_b + m_w) * 9.81             # weight on the tyre when parked (N)

    # find how far this load squeezes the suspension when parked
    sag = 0
    while force(kind, sag, 0, screw) < m_b * 9.81:
        sag = sag + 0.0001

    x_b, v_b, x_w, v_w = 0, 0, 0, 0    # body height, body speed, wheel height, wheel speed
    a_b_all = np.zeros(len(t))         # body acceleration at every time
    F_t_all = np.zeros(len(t))         # extra tyre force at every time

    for i in range(len(t)):
        F_s = force(kind, sag + x_w - x_b, v_w - v_b, screw) - m_b * 9.81    # extra suspension force
        F_t = max(k_t * (x_r[i] - x_w), -W)            # extra tyre force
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

screw_empty = set_screw(300)     # screw position for the empty car
screw_full = set_screw(400)      # screw position for the full car
print(f"Screw moves {(screw_empty - screw_full) * 1000:.0f} mm from empty to full car")

tests = [("Empty car, normal", "normal", 300, 0),
         ("Empty car, jack", "jack", 300, screw_empty),
         ("Full car, normal", "normal", 400, 0),
         ("Full car, jack, screw not moved", "jack", 400, screw_empty),
         ("Full car, jack, screw tightened", "jack", 400, screw_full)]

for name, kind, m_b, screw in tests:
    a_b, F_t, sag = drive(kind, m_b, screw)
    print(f"{name}: good road comfort = {rms(a_b[good]):.3f}, poor road comfort = {rms(a_b[poor]):.2f}, "
          f"poor road grip = {rms(F_t[poor]):.1f} %, sits lower by {sag * 1000:.0f} mm")

# Plot force against squeeze
squeeze = np.linspace(-0.05, 0.1, 100)
plt.plot(squeeze * 1000, [force("normal", s, 0, 0) for s in squeeze], label="Normal spring")
plt.plot(squeeze * 1000, [force("jack", s, 0, screw_empty) for s in squeeze], label="Jack, screw for empty car")
plt.plot(squeeze * 1000, [force("jack", s, 0, screw_full) for s in squeeze], label="Jack, screw for full car")
plt.axhline(300 * 9.81, color="k", linestyle=":", label="Empty car weight")
plt.axhline(400 * 9.81, color="k", linestyle="--", label="Full car weight")
plt.xlabel("Squeeze (mm)")
plt.ylabel("Force (N)")
plt.legend()
plt.grid()
plt.show()