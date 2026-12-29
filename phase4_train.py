import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay

data = pd.read_csv("road_data.csv")      # read the table

X = data[["speed", "c_soft", "body_rms", "wheel_rms"]]    # features (what the model sees)
y = data["road"]                                          # label (the right answer)

# keep 20% of the drives hidden for testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1, stratify=y)

# train the model on the other 80%
model = RandomForestClassifier(n_estimators=200, random_state=1)    # 200 decision trees
model.fit(X_train, y_train)

# test it on the hidden drives
guess = model.predict(X_test)
print(f"Training drives = {len(X_train)}, test drives = {len(X_test)}")
print(f"Accuracy on training drives = {accuracy_score(y_train, model.predict(X_train)) * 100:.1f} %")
print(f"Accuracy on test drives     = {accuracy_score(y_test, guess) * 100:.1f} %")

# how useful each feature was
for name, value in zip(X.columns, model.feature_importances_):
    print(f"  {name}: {value * 100:.0f} %")

# table of right answers and guesses
ConfusionMatrixDisplay.from_predictions(y_test, guess, cmap="Blues")
plt.title("Right answer vs model's guess")
plt.show()