
import cv2
import numpy as np


# 1. Convert to Grayscale
def grayscale(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


# 2. Gaussian Blur
def gaussian_blur(image):
    return cv2.GaussianBlur(image, (5, 5), 0)


# 3. Median Blur
def median_blur(image):
    return cv2.medianBlur(image, 5)


# 4. Bilateral Filter
def bilateral_filter(image):
    return cv2.bilateralFilter(image, 9, 75, 75)


# 5. Sharpening
def sharpening(image):
    kernel = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0]
    ])

    return cv2.filter2D(image, -1, kernel)


# 6. Binary Threshold
def binary_threshold(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    ret, result = cv2.threshold(
        gray, 127, 255, cv2.THRESH_BINARY
    )

    return result


# 7. Inverse Threshold
def inverse_threshold(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    ret, result = cv2.threshold(
        gray, 127, 255, cv2.THRESH_BINARY_INV
    )

    return result


# 8. Adaptive Threshold
def adaptive_threshold(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    return cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,
        2
    )


# 9. InRange
def in_range(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    lower_bound = 50
    upper_bound = 100

    return cv2.inRange(
        gray, lower_bound, upper_bound
    )


# 10. Canny Edge Detection
def canny_edge(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    return cv2.Canny(gray, 100, 200)


# 11. Sobel Edge Detection
def sobel_edge(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    sobel_x = cv2.Sobel(
        gray, cv2.CV_64F, 1, 0, ksize=3
    )

    return cv2.convertScaleAbs(sobel_x)


# 12. Erosion
def erosion(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    _, binary = cv2.threshold(
        gray, 127, 255, cv2.THRESH_BINARY
    )

    kernel = np.ones((3, 3), np.uint8)

    return cv2.erode(binary, kernel, iterations=1)


# 13. Dilation
def dilation(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    _, binary = cv2.threshold(
        gray, 127, 255, cv2.THRESH_BINARY
    )

    kernel = np.ones((3, 3), np.uint8)

    return cv2.dilate(binary, kernel, iterations=1)


# 14. Opening
def opening(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    _, binary = cv2.threshold(
        gray, 127, 255, cv2.THRESH_BINARY
    )

    kernel = np.ones((3, 3), np.uint8)

    return cv2.morphologyEx(
        binary, cv2.MORPH_OPEN, kernel
    )


# 15. Closing
def closing(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    _, binary = cv2.threshold(
        gray, 127, 255, cv2.THRESH_BINARY
    )

    kernel = np.ones((3, 3), np.uint8)

    return cv2.morphologyEx(
        binary, cv2.MORPH_CLOSE, kernel
    )


# Select and execute preprocessing operation
def process_image(image, operation):

    operations = {
        "Grayscale": grayscale,
        "Gaussian Blur": gaussian_blur,
        "Median Blur": median_blur,
        "Bilateral Filter": bilateral_filter,
        "Sharpening": sharpening,
        "Binary Threshold": binary_threshold,
        "Inverse Threshold": inverse_threshold,
        "Adaptive Threshold": adaptive_threshold,
        "InRange": in_range,
        "Canny Edge": canny_edge,
        "Sobel Edge": sobel_edge,
        "Erosion": erosion,
        "Dilation": dilation,
        "Opening": opening,
        "Closing": closing
    }

    if operation not in operations:
        raise ValueError("Invalid preprocessing operation")

    return operations[operation](image)
