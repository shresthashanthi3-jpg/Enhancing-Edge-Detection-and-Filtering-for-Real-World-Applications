
import cv2
import numpy as np
import matplotlib.pyplot as plt

image = cv2.imread("images/image.jpg")

if image is None:
    print("Image not found!")
    exit()

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

print("1. Sobel Edge Detection")
print("2. Canny Edge Detection")
print("3. Laplacian Edge Detection")
print("4. Gaussian Filter")
print("5. Median Filter")

choice = int(input("Choose an option: "))

if choice == 1:
    x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    result = cv2.convertScaleAbs(x + y)

elif choice == 2:
    result = cv2.Canny(gray, 100, 200)

elif choice == 3:
    result = cv2.Laplacian(gray, cv2.CV_64F)
    result = cv2.convertScaleAbs(result)

elif choice == 4:
    result = cv2.GaussianBlur(gray, (5, 5), 0)

elif choice == 5:
    result = cv2.medianBlur(gray, 5)

else:
    print("Invalid choice!")
    exit()

plt.subplot(1, 2, 1)
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(result, cmap="gray")
plt.title("Processed Image")
plt.axis("off")

plt.show()

cv2.imwrite("images/processed_image.jpg", result)

print("Processed image saved successfully!")
