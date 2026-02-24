
import cv2
import numpy as np
import os
from ultralytics import YOLO

os.makedirs("outputs", exist_ok=True)

# Load model 
model = YOLO("yolov8n-seg.pt")   

def get_mask(results, class_name, shape):
    # Build a combined binary mask (0/255) for all instances of class_name
    h, w = shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    if results[0].masks is None:
        return mask
    ids = results[0].boxes.cls.cpu().numpy().astype(int)
    for i, cls_id in enumerate(ids):
        if results[0].names[cls_id] == class_name:
            m = results[0].masks.data[i].cpu().numpy()
            m = (m > 0.5).astype(np.uint8) * 255
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            mask = cv2.bitwise_or(mask, m)
    return mask


def get_foreground_mask(results, shape, feather=True):
    # Combine masks of ALL detected objects → foreground mask.
    h, w = shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    if results[0].masks is None:
        return mask
    for m in results[0].masks.data.cpu().numpy():
        m = (m > 0.5).astype(np.uint8) * 255
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        mask = cv2.bitwise_or(mask, m)
    if feather:
        mask = cv2.GaussianBlur(mask, (11, 11), 0)
    return mask


#  1A: Object Removal 
def remove_object(image_path, target_class=None,
                  output_path="outputs/object_removed.jpg"):
   
    img     = cv2.imread(image_path)
    results = model(img, conf=0.05)

    detected = list({results[0].names[int(c)]
                     for c in results[0].boxes.cls.cpu().numpy()})
    print(f"Detected: {detected}")

    if target_class is None:
        target_class = input("Class to remove: ").strip()

    mask        = get_mask(results, target_class, img.shape)
    img_removed = cv2.inpaint(img, mask, 7, cv2.INPAINT_TELEA)

    cv2.imwrite(output_path, img_removed)
    print(f"[1A] Saved → {output_path}")
    return img_removed


#  1B: Object Replacement 
def replace_object(image_path, replacement_path, target_class=None,
                   output_path="outputs/object_replaced.jpg"):
    
    img         = cv2.imread(image_path)
    replacement = cv2.imread(replacement_path, cv2.IMREAD_UNCHANGED)
    results     = model(img, conf=0.05)

    detected = list({results[0].names[int(c)]
                     for c in results[0].boxes.cls.cpu().numpy()})
    print(f"Detected: {detected}")

    if target_class is None:
        target_class = input("Class to replace: ").strip()

    # Find first bounding box for target class
    ids = results[0].boxes.cls.cpu().numpy().astype(int)
    box = next((results[0].boxes.xyxy[i].cpu().numpy().astype(int)
                for i, c in enumerate(ids)
                if results[0].names[c] == target_class), None)
    if box is None:
        print("Class not found."); return img

    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1

    rep_rgb  = cv2.resize(replacement[:,:,:3], (w, h))
    rep_mask = cv2.resize(replacement[:,:,3], (w, h)) if replacement.shape[2]==4 \
               else np.full((h, w), 255, np.uint8)

    # Clamp center inside image boundaries
    dh, dw = img.shape[:2]
    cx = max(w//2+1, min(dw-w//2-1, x1+w//2))
    cy = max(h//2+1, min(dh-h//2-1, y1+h//2))

    img_replaced = cv2.seamlessClone(rep_rgb, img.copy(), rep_mask, (cx, cy), cv2.NORMAL_CLONE)
    cv2.imwrite(output_path, img_replaced)
    print(f"[1B] Saved → {output_path}")
    return img_replaced


#  1C: Background Removal 
def remove_background(image_path, feather=True,
                      output_path="outputs/bg_removed.png"):
   
    img     = cv2.imread(image_path)
    results = model(img, conf=0.05)

    fg_mask = get_foreground_mask(results, img.shape, feather)

    rgba = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    rgba[:, :, 3] = fg_mask   # alpha = foreground mask

    cv2.imwrite(output_path, rgba)
    print(f"[1C] Saved → {output_path}")
    return rgba


#  1D: Background Replacement 
def replace_background(image_path, new_bg_path, feather=True,
                       output_path="outputs/bg_replaced.jpg"):
    
    img    = cv2.imread(image_path)
    new_bg = cv2.resize(cv2.imread(new_bg_path),
                        (img.shape[1], img.shape[0]))
    results = model(img, conf=0.05)

    fg_mask = get_foreground_mask(results, img.shape, feather)

    # Normalize mask to [0,1] for blending
    alpha = fg_mask.astype(np.float32) / 255.0
    alpha = np.stack([alpha] * 3, axis=2)

    result = (img * alpha + new_bg * (1 - alpha)).astype(np.uint8)
    cv2.imwrite(output_path, result)
    print(f"[1D] Saved → {output_path}")
    return result


#  Main 
if __name__ == "__main__":
    TEST_IMG = "inputs/test_image.jpeg"
    REPLACE  = "inputs/replacement_object.jpg"
    NEW_BG   = "inputs/new_background.jpg"

    for f in [TEST_IMG, REPLACE, NEW_BG]:
        if not os.path.exists(f):
            print(f"[WARNING] Missing: {f}")

    print("\n── 1A: Object Removal ──")
    remove_object(TEST_IMG)

    print("\n── 1B: Object Replacement ──")
    replace_object(TEST_IMG, REPLACE)

    print("\n── 1C: Background Removal ──")
    remove_background(TEST_IMG)

    print("\n── 1D: Background Replacement ──")
    replace_background(TEST_IMG, NEW_BG)

    print("\nDone! Check outputs/ folder.")
