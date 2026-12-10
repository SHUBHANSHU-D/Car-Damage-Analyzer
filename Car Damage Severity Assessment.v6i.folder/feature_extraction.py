import cv2
import os
import numpy as np
from skimage.feature import hog

base_path = os.path.dirname(os.path.abspath(__file__))

categories = ["01-minor", "02-moderate", "03-severe"]

X_train = []
y_train = []

for label, category in enumerate(categories):

    path = os.path.join(base_path, "dataset", "train", category)

    for image_name in os.listdir(path):

        image_path = os.path.join(path, image_name)

        img = cv2.imread(image_path)

        if img is None:
            continue

        # Resize
        img = cv2.resize(img, (64, 64))

        # Grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # HOG feature extraction
        features = hog(
            gray,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            feature_vector=True
        )

        X_train.append(features)
        y_train.append(label)

X_train = np.array(X_train)
y_train = np.array(y_train)

print("Feature matrix:", X_train.shape)
print("Labels:", y_train.shape)

np.save("X_train.npy", X_train)
np.save("y_train.npy", y_train)

print("Feature extraction completed!")