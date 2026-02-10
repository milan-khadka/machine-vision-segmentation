import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# --------------------------------------------------
# Morphology parameter
# --------------------------------------------------
KERNEL_SIZE = 3   # small kernel keeps object shape accurate

# --------------------------------------------------
# Segmentation function
# --------------------------------------------------
def segment_image(image_path):

    # 1. Load image
    img = cv2.imread(image_path)
    if img is None:
        print("Could not load image")
        return None

    result = img.copy()

    # 2. Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # --------------------------------------------------
    # IMPROVEMENT 1: Contrast normalization
    # Expands intensity range to improve thresholding
    # --------------------------------------------------
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)

    # 3. Reduce noise (important for real images)
    gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # 4. Thresholding (Otsu – automatic global threshold)
    _, binary = cv2.threshold(
        gray_blur, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Ensure objects are white
    if np.mean(binary) > 127:
        binary = cv2.bitwise_not(binary)

    # 5. Morphology (OPEN then CLOSE)
    kernel = np.ones((KERNEL_SIZE, KERNEL_SIZE), np.uint8)
    binary_clean = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary_clean = cv2.morphologyEx(binary_clean, cv2.MORPH_CLOSE, kernel)

    # 6. Connected components
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary_clean, connectivity=4
    )

    print(f"Detected {num_labels - 1} objects before filtering")

    # --------------------------------------------------
    # IMPROVEMENT 2: Adaptive area threshold
    # Based on average object size in the image
    # --------------------------------------------------
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]   # ignore background
        MIN_AREA = 0.3 * np.mean(areas)
    else:
        MIN_AREA = 0

    obj_id = 1

    # 7. Loop through objects (skip background)
    for i in range(1, num_labels):
        x, y, w, h, area = stats[i]
        cx, cy = centroids[i]

        # Area filtering
        if area < MIN_AREA:
            continue

        cx, cy = int(cx), int(cy)

        # Bounding box
        cv2.rectangle(result, (x, y), (x + w, y + h),
                      (0, 255, 0), 2)

        # Centroid
        cv2.circle(result, (cx, cy), 4,
                   (0, 0, 255), -1)

        # Object ID
        cv2.putText(result, f"Obj {obj_id}",
                    (x, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 0, 0), 1)

        obj_id += 1

    # --------------------------------------------------
    # 8. Show all processing steps together (for report)
    # --------------------------------------------------
    plt.figure(figsize=(14, 6))

    # Histogram
    plt.subplot(2, 3, 1)
    plt.title("Grayscale Histogram")
    plt.hist(gray.ravel(), 256)
    plt.xlabel("Intensity")
    plt.ylabel("Pixels")

    # Grayscale
    plt.subplot(2, 3, 2)
    plt.title("Grayscale")
    plt.imshow(gray, cmap="gray")
    plt.axis("off")

    # Binary
    plt.subplot(2, 3, 3)
    plt.title("Binary Image")
    plt.imshow(binary, cmap="gray")
    plt.axis("off")

    # After morphology
    plt.subplot(2, 3, 4)
    plt.title("After Morphology")
    plt.imshow(binary_clean, cmap="gray")
    plt.axis("off")

    # Final detection
    plt.subplot(2, 3, 5)
    plt.title("Final Detection")
    plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
    plt.axis("off")

    plt.tight_layout()
    plt.show()

    return result


# --------------------------------------------------
# Main program (runs on all images)
# --------------------------------------------------
if __name__ == "__main__":

    image_folder = "images"

    for file in os.listdir(image_folder):
        if file.lower().endswith((".png", ".jpg", ".jpeg")):
            print("\nProcessing:", file)

            img_path = os.path.join(image_folder, file)
            output = segment_image(img_path)

            if output is not None:
                cv2.imwrite("result_" + file, output)
