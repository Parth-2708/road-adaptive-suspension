# Road-Adaptive Suspension Simulation

A Python simulation of a car suspension that feels the road, works out how rough it is, and changes its damping to suit. It also tests a scissor jack suspension that adjusts to the car's load without fast electronics.

**Questions I wanted to answer**
1. How much better is a skyhook damper than a normal one, and how much delay can it handle?
2. Can machine learning identify the road from vibration, and does that improve the ride?
3. Can a mechanical linkage get close to an electronic suspension?

## Main results

- **Skyhook** was about 15% more comfortable than the best normal damper, but only with a fast damper. Beyond about **13 ms** of delay it was worse than a normal one.
- **Road detection** was **93% accurate at speeds not used in training**. It was only 62% before I removed the effect of speed from the vibration data.
- **Road-adaptive skyhook** improved the poor-road grip score from 44.6% to 40.4% (lower is better) with 5 ms delay and sensor noise. Most of this came from skyhook itself, and the machine learning added a small extra gain.
- **Scissor jack suspension** was 11 to 28% more comfortable than the normal one with a full car, and kept the car level. It was slightly worse with an empty car.

## The model

A quarter-car model: one wheel and a quarter of the car body, with 2 degrees of freedom.

| Value | Number |
|---|---|
| Body mass | 300 kg (empty), 400 kg (full) |
| Wheel mass | 40 kg |
| Spring stiffness | 18,000 N/m |
| Tyre stiffness | 180,000 N/m |

Rough roads are made from sine waves using the ISO 8608 road classes A (very good) to D (poor).

Each ride gets these scores, and lower is better for all of them:
- **Comfort:** RMS body acceleration (m/s²)
- **Grip:** RMS change in tyre force, as a % of the parked weight
- **Travel:** biggest suspension movement (mm)

## Results in detail

### 1. Choosing a normal damper
A damping of 900 Ns/m gave the best comfort on every road. On road D, more damping was needed to keep the tyre on the ground.

![Comfort and grip for each damper](plots/dampers.png)

### 2. Skyhook and delay
Skyhook switches between soft and hard damping to keep the body steady. A late switch works against it.

![Effect of delay on comfort](plots/delay.png)

### 3. Finding the road type with machine learning
A random forest was trained on 800 simulated drives with random speeds, loads and sensor noise.

| Test | Raw vibration | Vibration ÷ √speed |
|---|---|---|
| Random split | 92.0% | 93.1% |
| Train on slow, test on fast | 85.7% | 95.4% |
| Train on fast, test on slow | 62.5% | 92.9% |

### 4. Adapting to the road
The road changes every 15 s. The model names the road once a second, and the damper setting changes to match. It takes 2 to 3 s to notice a new road.

![Real road and predicted road](plots/adaptive.png)

Results with 5 ms delay and sensor noise:

| Suspension | Comfort, good roads | Comfort, poor road | Grip, poor road |
|---|---|---|---|
| Normal damper | 0.470 | 2.28 | 44.6% |
| Skyhook, fixed setting | 0.463 | **2.15** | 41.3% |
| Road-adaptive skyhook | **0.458** | 2.26 | **40.4%** |

### 5. Scissor jack suspension
Four bars form a diamond with a spring and damper across the middle. A screw tightens the spring when the car is loaded, and an upright helper spring stops the linkage collapsing.

My first version was a bent-leg linkage (`phase5_leg.py`). It was comfortable with a full car but sank and lost grip, which led to the jack.

![Force against squeeze](plots/jack.png)

Results with a full car:

| Suspension | Comfort, good roads | Comfort, poor road | Grip, poor road | Sits lower by |
|---|---|---|---|---|
| Normal | 0.404 | 1.69 | **34.5%** | 55 mm |
| Jack, screw tightened | **0.330** | **1.51** | 35.3% | **0 mm** |

## Limits of this work

- Everything is simulated, including the machine learning data. It has not been tested on a real car or with real road data.
- The quarter-car model leaves out body roll and pitch.
- The jack model ignores joint friction, the weight of the bars and travel limits.
- The jack results have no delay or sensor noise.
- The delay limit of 13 ms is for these car values and simple soft/hard switching.

## Files

| File | What it does |
|---|---|
| `phase1_passive.py` | Normal suspension over a speed bump |
| `phase2_road.py` | Makes rough roads |
| `phase2_ride.py` | Drives on each road and scores the ride |
| `phase2_dampers.py` | Compares different dampers |
| `phase3_skyhook.py` | Skyhook against normal dampers |
| `phase3_delay.py` | Effect of damper delay |
| `phase4_data.py` | Makes the training data (`road_data.csv`) |
| `phase4_train.py` | Trains and tests the road model |
| `phase4_unseen.py` | Tests it on speeds it has not seen |
| `phase5_adaptive.py` | Road-adaptive suspension |
| `phase5_real.py` | Same, with delay, sensor noise and a full car |
| `phase5_leg.py` | Bent-leg linkage |
| `phase5_jack.py` | Scissor jack suspension |

## How to run

```
pip install -r requirements.txt
python phase1_passive.py
```

Each file runs on its own. The `phase4_train.py`, `phase4_unseen.py`, `phase5_adaptive.py` and `phase5_real.py` files need `road_data.csv`, which is included.

## Next steps

- Check the model in Simulink
- Test the road detection on real vibration data from a phone
- Reduce the screw travel of the jack (88 mm now) and design the real part

## Author

Parth Sehgal, B.Tech Mechanical Engineering, IIT Jammu