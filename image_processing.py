import cv2
import numpy as np


def extract_features(image_path):

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Invalid or unsupported image.")

    # 1. Resize image
    image = cv2.resize(image, (128, 128))

    # 2. Convert BGR to HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # 3. Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 4. Color segmentation
    saturation = hsv[:, :, 1]
    brightness = hsv[:, :, 2]
    hue = hsv[:, :, 0]

    valid_mask = (saturation > 40) & (brightness > 30)

    green_mask = valid_mask & (hue >= 25) & (hue <= 95)

    yellow_mask = valid_mask & (hue >= 15) & (hue < 35)

    brown_mask = valid_mask & (hue >= 5) & (hue < 25) & (brightness < 180)

    total_pixels = max(np.sum(valid_mask), 1)

    green_ratio = np.sum(green_mask) / total_pixels
    yellow_ratio = np.sum(yellow_mask) / total_pixels
    brown_ratio = np.sum(brown_mask) / total_pixels

    # 5. Color histogram
    histogram = cv2.calcHist(
        [hsv],
        [0, 1, 2],
        valid_mask.astype("uint8") * 255,
        [8, 8, 8],
        [0, 180, 0, 256, 0, 256],
    )

    histogram = cv2.normalize(histogram, histogram).flatten()

    # 6. Texture features
    gray_mean = np.mean(gray)
    gray_std = np.std(gray)

    laplacian = cv2.Laplacian(gray, cv2.CV_64F)

    texture = laplacian.var()

    # 7. Combine all features
    features = np.concatenate(
        [
            histogram,
            [green_ratio, yellow_ratio, brown_ratio, gray_mean, gray_std, texture],
        ]
    )

    return features
