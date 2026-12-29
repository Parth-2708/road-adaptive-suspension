import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

data = pd.read_csv("road_data.csv")      # read the table

# shaking grows with the square root of speed, so divide it out
data["body_fixed"] = data["body_rms"] / np.sqrt(data["speed"])      # body shaking without the effect of speed
data["wheel_fixed"] = data["wheel_rms"] / np.sqrt(data["speed"])    # wheel shaking without the effect of speed

# two sets of features to compare
old = ["speed", "c_soft", "body_rms", "wheel_rms"]
new = ["speed", "c_soft", "body_fixed", "wheel_fixed"]

# trains on one part of the data, tests on the other, gives accuracy in %
def test_model(train, test, features):
    model = RandomForestClassifier(n_estimators=200, random_state=1)
    model.fit(train[features], train["road"])
    return model.score(test[features], test["road"]) * 100

slow = data[data["speed"] < 70]      # drives below 70 km/h
fast = data[data["speed"] >= 70]     # drives at 70 km/h or more
print(f"slow drives = {len(slow)}, fast drives = {len(fast)}")

print("Train on slow, test on fast")
print(f"  old features: {test_model(slow, fast, old):.1f} %")
print(f"  new features: {test_model(slow, fast, new):.1f} %")

print("Train on fast, test on slow")
print(f"  old features: {test_model(fast, slow, old):.1f} %")
print(f"  new features: {test_model(fast, slow, new):.1f} %")

# normal test: 20 random splits, take the average
old_scores, new_scores = [], []
for i in range(20):
    test = data.sample(frac=0.2, random_state=i)    # random 20% for testing
    train = data.drop(test.index)                   # the rest for training
    old_scores.append(test_model(train, test, old))
    new_scores.append(test_model(train, test, new))

print("Random split, average of 20")
print(f"  old features: {np.mean(old_scores):.1f} %")
print(f"  new features: {np.mean(new_scores):.1f} %")