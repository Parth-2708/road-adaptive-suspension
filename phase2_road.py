import numpy as np
import matplotlib.pyplot as plt

# Road roughness from ISO 8608 (bigger number = rougher road)
roads = {
    "A (very good)": 16e-6,
    "B (good)": 64e-6,
    "C (average)": 256e-6,
    "D (poor)": 1024e-6,
}

x = np.linspace(0, 100, 5001)      # distance along the road, 0 to 100 m
n = np.arange(0.01, 3, 0.01)       # waves per metre (0.01 = 100 m long wave, 3 = 33 cm wave)
dn = 0.01                          # gap between the n values

np.random.seed(1)                                    # gives the same random road every time
phase = np.random.uniform(0, 2 * np.pi, len(n))      # random starting point for each wave

# Makes a road by adding many sine waves
def make_road(G):                                    # G = roughness of the road
    x_r = np.zeros(len(x))                           # start with a flat road
    for i in range(len(n)):
        G_n = G * (n[i] / 0.1) ** -2                 # ISO formula: short waves are smaller
        height = np.sqrt(2 * G_n * dn)               # height of this wave (m)
        x_r = x_r + height * np.sin(2 * np.pi * n[i] * x + phase[i])    # add this wave
    return x_r

# Make and plot each road
for name, G in roads.items():
    x_r = make_road(G)                               # road height (m)
    rms = np.sqrt(np.mean(x_r ** 2))                 # average size of the ups and downs (m)
    print(f"Road {name}: average height = {rms * 1000:.1f} mm")
    plt.plot(x, x_r * 1000, label=name)

plt.xlabel("Distance (m)")
plt.ylabel("Road height (mm)")
plt.legend()
plt.grid()
plt.show()