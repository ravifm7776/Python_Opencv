
import cv2
import numpy as np
from pathlib import Path

# ==========================================
# 1. DEFINE INPUT AND OUTPUT FOLDERS
# ==========================================

INPUT_FOLDER = Path("input_images")
OUTPUT_FOLDER = Path("output_images")

# Create output folder automatically
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

# Supported image formats
extensions = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff"]

image_paths = []

for ext in extensions:
    image_paths.extend(INPUT_FOLDER.glob(ext))

if not image_paths:
    print("No images found in input_images folder")

# ==========================================
# 2. IMAGE PREPROCESSING FUNCTION
# ==========================================

def preprocess_image(image_path):

    print("\nProcessing:", image_path.name)

    # Load original image
    img = cv2.imread(str(image_path))

    if img is None:
        print("Unable to load image:", image_path.name)
        return

    # Create separate output folder for each image
    image_output = OUTPUT_FOLDER / image_path.stem
    image_output.mkdir(parents=True, exist_ok=True)

    # --------------------------------------
    # STEP 1: ORIGINAL IMAGE
    # --------------------------------------

    cv2.imwrite(str(image_output / "01_original.jpg"), img)

    # --------------------------------------
    # STEP 2: RESIZE IMAGE
    # --------------------------------------

    resized = cv2.resize(img, (800, 600))

    cv2.imwrite(str(image_output / "02_resized.jpg"), resized)

    # --------------------------------------
    # STEP 3: GRAYSCALE CONVERSION
    # --------------------------------------

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    cv2.imwrite(str(image_output / "03_grayscale.jpg"), gray)

    # --------------------------------------
    # STEP 4: GAUSSIAN BLUR
    # --------------------------------------

    gaussian = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    cv2.imwrite(str(image_output / "04_gaussian_blur.jpg"), gaussian)

    # --------------------------------------
    # STEP 5: MEDIAN BLUR
    # --------------------------------------

    median = cv2.medianBlur(gray, 5)

    cv2.imwrite(str(image_output / "05_median_blur.jpg"), median)

    # --------------------------------------
    # STEP 6: BILATERAL FILTER
    # --------------------------------------

    bilateral = cv2.bilateralFilter(
        gray,
        9,
        75,
        75
    )

    cv2.imwrite(str(image_output / "06_bilateral_filter.jpg"), bilateral)

    # --------------------------------------
    # STEP 7: BINARY THRESHOLDING
    # --------------------------------------

    _, binary = cv2.threshold(
        gaussian,
        127,
        255,
        cv2.THRESH_BINARY
    )

    cv2.imwrite(str(image_output / "07_binary_threshold.jpg"), binary)

    # --------------------------------------
    # STEP 8: INVERSE THRESHOLDING
    # --------------------------------------

    _, inverse = cv2.threshold(
        gaussian,
        127,
        255,
        cv2.THRESH_BINARY_INV
    )

    cv2.imwrite(str(image_output / "08_inverse_threshold.jpg"), inverse)

    # --------------------------------------
    # STEP 9: OTSU THRESHOLDING
    # --------------------------------------

    _, otsu = cv2.threshold(
        gaussian,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    cv2.imwrite(str(image_output / "09_otsu_threshold.jpg"), otsu)

    # --------------------------------------
    # STEP 10: ADAPTIVE THRESHOLDING
    # --------------------------------------

    adaptive = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,
        2
    )

    cv2.imwrite(str(image_output / "10_adaptive_threshold.jpg"), adaptive)

    # --------------------------------------
    # STEP 11: CANNY EDGE DETECTION
    # --------------------------------------

    canny = cv2.Canny(
        gaussian,
        50,
        150
    )

    cv2.imwrite(str(image_output / "11_canny_edges.jpg"), canny)

    # --------------------------------------
    # STEP 12: SOBEL EDGE DETECTION
    # --------------------------------------

    sobel_x = cv2.Sobel(
        gaussian,
        cv2.CV_64F,
        1,
        0,
        ksize=3
    )

    sobel_y = cv2.Sobel(
        gaussian,
        cv2.CV_64F,
        0,
        1,
        ksize=3
    )

    sobel = cv2.magnitude(sobel_x, sobel_y)

    sobel = cv2.convertScaleAbs(sobel)

    cv2.imwrite(str(image_output / "12_sobel_edges.jpg"), sobel)

    # --------------------------------------
    # STEP 13: LAPLACIAN EDGE DETECTION
    # --------------------------------------

    laplacian = cv2.Laplacian(
        gaussian,
        cv2.CV_64F
    )

    laplacian = cv2.convertScaleAbs(laplacian)

    cv2.imwrite(str(image_output / "13_laplacian.jpg"), laplacian)

    # --------------------------------------
    # STEP 14: EROSION
    # --------------------------------------

    kernel = np.ones((3, 3), np.uint8)

    erosion = cv2.erode(
        binary,
        kernel,
        iterations=1
    )

    cv2.imwrite(str(image_output / "14_erosion.jpg"), erosion)

    # --------------------------------------
    # STEP 15: DILATION
    # --------------------------------------

    dilation = cv2.dilate(
        binary,
        kernel,
        iterations=1
    )

    cv2.imwrite(str(image_output / "15_dilation.jpg"), dilation)

    # --------------------------------------
    # STEP 16: OPENING
    # --------------------------------------

    opening = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        kernel
    )

    cv2.imwrite(str(image_output / "16_opening.jpg"), opening)

    # --------------------------------------
    # STEP 17: CLOSING
    # --------------------------------------

    closing = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        kernel
    )

    cv2.imwrite(str(image_output / "17_closing.jpg"), closing)

    # --------------------------------------
    # STEP 18: IMAGE ROTATION
    # --------------------------------------

    height, width = resized.shape[:2]

    center = (width // 2, height // 2)

    matrix = cv2.getRotationMatrix2D(
        center,
        90,
        1.0
    )

    rotated = cv2.warpAffine(
        resized,
        matrix,
        (width, height)
    )

    cv2.imwrite(str(image_output / "18_rotated.jpg"), rotated)

    # --------------------------------------
    # STEP 19: IMAGE CROPPING
    # --------------------------------------

    crop = resized[
        100:400,
        100:400
    ]

    cv2.imwrite(str(image_output / "19_cropped.jpg"), crop)

    # --------------------------------------
    # STEP 20: COLOR CHANNELS
    # --------------------------------------

    blue, green, red = cv2.split(resized)

    cv2.imwrite(str(image_output / "20_blue_channel.jpg"), blue)
    cv2.imwrite(str(image_output / "21_green_channel.jpg"), green)
    cv2.imwrite(str(image_output / "22_red_channel.jpg"), red)

    # --------------------------------------
    # STEP 21: COMPLETED
    # --------------------------------------

    print("Preprocessing completed:", image_path.name)
    print("Saved location:", image_output)


# ==========================================
# 3. PROCESS ALL IMAGES IN INPUT FOLDER
# ==========================================

for image_path in image_paths:

    try:
        preprocess_image(image_path)

    except Exception as error:
        print("Error processing", image_path.name, ":", error)


print("\n================================")
print("ALL IMAGE PROCESSING COMPLETED")
print("Check the output_images folder")
print("================================")
