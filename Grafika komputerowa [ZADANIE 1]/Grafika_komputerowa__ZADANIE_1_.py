import urllib.request

import cv2
import numpy as np
import matplotlib.pyplot as plt

URL = "https://commons.wikimedia.org/wiki/Special:FilePath/Citron.jpg?width=1000"

req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0 (image-processing-task)"})
with urllib.request.urlopen(req) as response:
    data = np.asarray(bytearray(response.read()), dtype=np.uint8)

img_bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
print("Dimensions of the original:", img_rgb.shape)

plt.figure(figsize=(8, 6))
plt.imshow(img_rgb)
plt.title("Original image")
plt.axis("off")
plt.show()


small_bgr = cv2.resize(img_bgr, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
print("Dimensions after reduction:", small_bgr.shape)
print("Grayscale dimensions:", gray.shape)


rotated = cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE)
print("Dimensions after rotation:", rotated.shape)


plt.figure(figsize=(6, 8))
plt.imshow(rotated, cmap="gray")
plt.title("Result: 50% resolution, grayscale, 90° rotation")
plt.axis("off")
plt.show()


print("Data type:", rotated.dtype)
print("Matrix shape:", rotated.shape)
print("Range of values:", rotated.min(), "-", rotated.max())
print(rotated)
print("Fragment 10x10:")
print(rotated[:10, :10])
