import cv2
import numpy as np

# Load an Original Image
image = cv2.imread("image.jpg")
# cv2.imshow("Originalimg", image)

# Convert the Original Image to Grayscale
Grayimg=cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
# cv2.imshow("GrayImg", Grayimg)

# Thresholding the Grayscale Image
ret, thresh1 = cv2.threshold(Grayimg, 127, 255, cv2.THRESH_BINARY)
cv2.imshow("ThresholdImg", thresh1)

# Inverse Thresholding the Grayscale Image
ret, thresh2 = cv2.threshold(Grayimg, 127, 255, cv2.THRESH_BINARY_INV)
# cv2.imshow("InverseThresholdImg", thresh2)  
 
# Adaptive Thresholding the Grayscale Image
adaptive_thresh = cv2.adaptiveThreshold(Grayimg, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 2)
# cv2.imshow("AdaptiveThresholdImg", adaptive_thresh)         

# Otsu's Thresholding the Grayscale Image
ret, otsu_thresh = cv2.threshold(Grayimg, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
# cv2.imshow("OtsuThresholdImg", otsu_thresh)   

# dilation
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
dilated = cv2.dilate(thresh1, kernel, iterations=1)
# cv2.imshow("DilatedImg", dilated)

# erosion
eroded = cv2.erode(thresh1, kernel, iterations=1)
# cv2.imshow("ErodedImg", eroded)

# opening
opened = cv2.morphologyEx(thresh1, cv2.MORPH_OPEN, kernel)
# cv2.imshow("OpenedImg", opened)   

# closing
closed = cv2.morphologyEx(thresh1, cv2.MORPH_CLOSE, kernel)
# cv2.imshow("ClosedImg", closed)

#sharpening
sharpening_kernel = np.array([[0, -1, 0],[-1, 5,-1],[0, -1, 0]])
sharpened = cv2.filter2D(thresh1, -1, sharpening_kernel)
# cv2.imshow("SharpenedImg", sharpened)

# equalization  
equalized = cv2.equalizeHist(Grayimg)
# cv2.imshow("EqualizedImg", equalized)

# noise reduction
denoised = cv2.fastNlMeansDenoising(Grayimg, None, 10, 7, 21)
# cv2.imshow("DenoisedImg", denoised)

# normalization
normalized = cv2.normalize(Grayimg, None, 0, 255, cv2.NORM_MINMAX)                                          
# cv2.imshow("NormalizedImg", normalized)

# sobelx 
sobelx = cv2.Sobel(Grayimg, cv2.CV_64F, 1, 0, ksize=5)
# cv2.imshow("SobelX", sobelx)

# sobely
sobely = cv2.Sobel(Grayimg, cv2.CV_64F, 0, 1, ksize=5)
# cv2.imshow("SobelY", sobely)

# sobelxy 
sobelxy = cv2.Sobel(Grayimg, cv2.CV_64F, 1, 1, ksize=5)
# cv2.imshow("SobelXY", sobelxy)

# laplacian
laplacian = cv2.Laplacian(Grayimg, cv2.CV_64F)
# cv2.imshow("Laplacian", laplacian)

# canny edge detection              
canny = cv2.Canny(Grayimg, 100, 200)
# cv2.imshow("Canny", canny)

# gaussian blur
gaussian = cv2.GaussianBlur(Grayimg, (5, 5), 0)
# cv2.imshow("Gaussian", gaussian)

# median blur
median = cv2.medianBlur(Grayimg, 5)
# cv2.imshow("Median", median)

# bilateral filter
bilateral = cv2.bilateralFilter(Grayimg, 9, 75, 75)
# cv2.imshow("Bilateral", bilateral)

# flipx
flipped_x = cv2.flip(thresh1, 1)
# cv2.imshow("FlippedX", flipped_x)

# flipy
flipped_y = cv2.flip(thresh1, 0)
# cv2.imshow("FlippedY", flipped_y)

# flipxy
flipped_xy = cv2.flip(thresh1, -1)
# cv2.imshow("FlippedXY", flipped_xy)

# rotate
(h, w) = thresh1.shape[:2]
center = (w // 2, h // 2)
M = cv2.getRotationMatrix2D(center, 45, 1.0)
rotated = cv2.warpAffine(thresh1, M, (w, h))
# cv2.imshow("Rotated", rotated)

# resize
resized = cv2.resize(thresh1, (300, 300))       
# cv2.imshow("Resized", resized)

# crop
cropped = thresh1[50:200, 50:200]
# cv2.imshow("Cropped", cropped)

# invert
inverted = cv2.bitwise_not(thresh1)
# cv2.imshow("Inverted", inverted)  

# bitwise AND
bitwise_and = cv2.bitwise_and(thresh1, thresh2)     
# cv2.imshow("Bitwise AND", bitwise_and)

# bitwise OR
bitwise_or = cv2.bitwise_or(thresh1, thresh2)           
# cv2.imshow("Bitwise OR", bitwise_or)

# bitwise XOR
bitwise_xor = cv2.bitwise_xor(thresh1, thresh2)
# cv2.imshow("Bitwise XOR", bitwise_xor)

# bitwise NOT
bitwise_not = cv2.bitwise_not(thresh1)
# cv2.imshow("Bitwise NOT", bitwise_not)

# inrange
lower_bound = np.array(50)
upper_bound = np.array(100)
inrange = cv2.inRange(Grayimg, lower_bound, upper_bound)
cv2.imshow("In-Range", inrange)
cv2.waitKey(0)
cv2.destroyAllWindows()


# cv2.imwrite("output/Inverted.jpg", inverted)

