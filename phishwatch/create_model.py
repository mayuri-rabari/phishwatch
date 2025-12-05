import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import os

# Ensure folder exists
os.makedirs("model_stub", exist_ok=True)

# 8 features matching extractor
X = np.random.rand(500, 8)
y = np.random.randint(0, 2, size=500)

model = RandomForestClassifier(n_estimators=120, random_state=42)
model.fit(X, y)

joblib.dump(model, "model_stub/model.joblib")

print("SUCCESS: model_stub/model.joblib created!")
