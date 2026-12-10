import os
import cv2
import numpy as np
import joblib

from skimage.feature import hog
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

base_path = os.path.dirname(os.path.abspath(__file__))

categories = ["01-minor", "02-moderate", "03-severe"]

damage_scores = {
    0: 20,
    1: 55,
    2: 85
}


# Feature extraction function
def extract_features(folder):

    X = []
    y = []

    for label, category in enumerate(categories):

        path = os.path.join(base_path, folder, category)

        for image_name in os.listdir(path):

            image_path = os.path.join(path, image_name)

            img = cv2.imread(image_path)

            if img is None:
                continue

            img = cv2.resize(img, (64, 64))

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            features = hog(
                gray,
                orientations=9,
                pixels_per_cell=(8, 8),
                cells_per_block=(2, 2)
            )

            X.append(features)
            y.append(label)

    return np.array(X), np.array(y)


# Load datasets
X_train, y_train = extract_features("dataset/train")

X_valid, y_valid = extract_features("valid")

X_test, y_test = extract_features("test")


# Classification
classifier = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

classifier.fit(X_train, y_train)

predictions = classifier.predict(X_test)

print("\nCLASSIFICATION RESULTS")

print("Accuracy:", accuracy_score(y_test, predictions))

print(classification_report(
    y_test,
    predictions,
    labels=[0, 1, 2],
    target_names=["Minor", "Moderate", "Severe"],
    zero_division=0
))


# Regression targets
y_train_reg = np.array([damage_scores[i] for i in y_train])
y_test_reg = np.array([damage_scores[i] for i in y_test])


# Regression
regressor = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

regressor.fit(X_train, y_train_reg)

reg_predictions = regressor.predict(X_test)

print("\nREGRESSION RESULTS")

print("MAE:", mean_absolute_error(y_test_reg, reg_predictions))

print("MSE:", mean_squared_error(y_test_reg, reg_predictions))

print("RMSE:", np.sqrt(mean_squared_error(y_test_reg, reg_predictions)))

print("R2 Score:", r2_score(y_test_reg, reg_predictions))


# Save models
joblib.dump(classifier, os.path.join(base_path, "classifier.pkl"))

joblib.dump(regressor, os.path.join(base_path, "regressor.pkl"))

print("\nBoth models trained and saved successfully!")