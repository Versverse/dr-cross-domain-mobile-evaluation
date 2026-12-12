import cv2
import os
import numpy as np
import tqdm

# --- 1. Configure paths for your environment ---
SOURCE_CLASSIFIED_DIR = r"[source]/aptos2019_train_classified"  # <--- original images organized by class
TARGET_PREPROCESSED_DIR = r"[source]/aptos2019_train_preprocessed"  # <--- output directory for preprocessed images
IMAGE_SIZE = (224, 224)  # target size
CROP_THRESHOLD = 15  # brightness threshold for distinguishing the black background from the retinal region (adjustable)

# --- 2. Create the target directory and class subdirectories if needed ---
print(f"Ensuring target directory exists: {TARGET_PREPROCESSED_DIR}")
for subdir in ["0_No_DR", "1_Mild", "2_Moderate", "3_Severe", "4_Proliferate_DR"]:
    os.makedirs(os.path.join(TARGET_PREPROCESSED_DIR, subdir), exist_ok=True)


# --- 3. Define the core preprocessing function ---
def crop_and_preprocess_image(image_path, output_size, threshold=CROP_THRESHOLD):
    """
    Read an image, remove black borders, resize it, and enhance contrast with CLAHE.
    """
    # 1. Read the image in color
    img = cv2.imread(image_path)
    if img is None:
        print(f"Warning: Unable to read image {image_path}")
        return None

    try:
        # --- Step 1: Remove black borders (robust version) ---
        # a. Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # b. Apply a threshold: pixels below it become black (0), and pixels above it become white (255)
        #   This helps distinguish very dark retinal regions from the pure black background
        _, thresh = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)

        # c. Find contours
        #    cv2.RETR_EXTERNAL finds only the outermost contours
        #    cv2.CHAIN_APPROX_SIMPLE compresses contour points
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            print(f"Warning: No contour was found in {image_path}; the image may be completely black or the threshold may be too high. Skipping the crop.")
            img_cropped = img  # Use the original image for subsequent processing if no contour is found
        else:
            # d. Find the largest contour by area (usually the retinal region)
            largest_contour = max(contours, key=cv2.contourArea)

            # e. Compute the contour bounding box (x, y, width, height)
            x, y, w, h = cv2.boundingRect(largest_contour)

            # f. Crop the original color image
            #    To avoid distortion during resizing, crop a square centered on the bounding box
            center_x, center_y = x + w // 2, y + h // 2
            side = max(w, h)
            x1 = max(0, center_x - side // 2)
            y1 = max(0, center_y - side // 2)
            x2 = min(img.shape[1], center_x + side // 2)
            y2 = min(img.shape[0], center_y + side // 2)

            # Ensure the crop region is valid
            if y2 > y1 and x2 > x1:
                img_cropped = img[y1:y2, x1:x2]
            else:
                print(f"Warning: The crop region calculated for {image_path} is invalid. Skipping the crop.")
                img_cropped = img  # Use the original image

    except Exception as e:
        print(f"Error while cropping {image_path}: {e}. Skipping the crop.")
        img_cropped = img  # Use the original image for subsequent processing if an error occurs

    # --- Step 2: Resize the image ---
    try:
        img_resized = cv2.resize(img_cropped, output_size, interpolation=cv2.INTER_AREA)
    except Exception as e:
        print(f"Error while resizing {image_path}: {e}. Returning None.")
        return None  # A resize failure usually indicates a problem with the image

    # --- Step 3: Enhance contrast (CLAHE) ---
    try:
        # Convert the image to the LAB color space
        lab = cv2.cvtColor(img_resized, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        # Apply CLAHE to the L (lightness) channel
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        # Merge the channels and convert back to BGR
        limg = cv2.merge((cl, a, b))
        img_clahe = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
    except Exception as e:
        print(f"Error during CLAHE for {image_path}: {e}. Using the resized image instead.")
        img_clahe = img_resized  # If CLAHE fails, return at least the resized image

    # --- Step 4: Normalize (retain the 0–255 range for saving) ---
    img_processed = img_clahe

    return img_processed


# --- 4. Preprocess all images organized by class ---
print("Starting image preprocessing...")
total_files_processed = 0
total_files_skipped = 0

# Use os.walk to traverse all subdirectories and files
for root, dirs, files in os.walk(SOURCE_CLASSIFIED_DIR):
    # Get the current class subdirectory name (e.g., "0_No_DR")
    subdir = os.path.basename(root)

    # Process only the five target class folders
    if subdir in ["0_No_DR", "1_Mild", "2_Moderate", "3_Severe", "4_Proliferate_DR"]:

        target_subdir_path = os.path.join(TARGET_PREPROCESSED_DIR, subdir)
        # Ensure the target subdirectory exists (it may already have been created above)
        os.makedirs(target_subdir_path, exist_ok=True)

        print(f"\nProcessing folder: {subdir}")

        # Select image files
        image_files = [f for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

        if not image_files:
            print(f"  No image files were found in folder {subdir}.")
            continue

        # Use tqdm to display a progress bar
        for filename in tqdm.tqdm(image_files, desc=f"  {subdir}", unit="img"):
            source_file_path = os.path.join(root, filename)
            target_file_path = os.path.join(target_subdir_path, filename)

            # Skip processing if the target file already exists
            if os.path.exists(target_file_path):
                total_files_skipped += 1
                continue

            # Call the core preprocessing function
            processed_img = crop_and_preprocess_image(source_file_path, IMAGE_SIZE)

            # Save the image if preprocessing succeeded
            if processed_img is not None:
                try:
                    cv2.imwrite(target_file_path, processed_img)
                    total_files_processed += 1
                except Exception as e:
                    print(f"Error saving preprocessed image {target_file_path}: {e}")
            else:
                total_files_skipped += 1  # A failed image also counts as skipped

print("\n--- Image preprocessing complete ---")
print(f"Successfully processed and saved: {total_files_processed} images")
print(f"Skipped (already existed or processing failed): {total_files_skipped} images")
print(f"Preprocessed images saved to: {TARGET_PREPROCESSED_DIR}")