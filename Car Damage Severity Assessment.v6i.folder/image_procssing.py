import cv2
import os

# Get current script directory
base_path = os.path.dirname(os.path.abspath(__file__))

# Dataset path
path = os.path.join(
    base_path, "dataset", "train", "01-minor"
)

# Get first image
image_name = os.listdir(path)[0]

image_path = os.path.join(path, image_name)

# Read image
img = cv2.imread(image_path)

# Display image
cv2.imshow("Car Damage Image", img)

# Image properties
print("Image Shape:", img.shape)
print("Height:", img.shape[0])
print("Width:", img.shape[1])
print("Channels:", img.shape[2])

cv2.waitKey(0)
cv2.destroyAllWindows()

# Resize image
resized = cv2.resize(img, (128, 128))

# Convert to grayscale
gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

# Apply edge detection
edges = cv2.Canny(gray, 100, 200)

# Display all results
cv2.imshow("Original Image", img)
cv2.imshow("Resized Image", resized)
cv2.imshow("Grayscale Image", gray)
cv2.imshow("Edge Detection", edges)

cv2.waitKey(0)
cv2.destroyAllWindows()