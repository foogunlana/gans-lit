from ultralytics import YOLO
from deepface import DeepFace
import cv2, os

model = YOLO("yolo11n.pt")  # or yolo11s.pt for better accuracy

reference_img = "target_person.jpg"
input_dir = "images"
output_dir = "clean_crops"
os.makedirs(output_dir, exist_ok=True)

for filename in os.listdir(input_dir):
    path = os.path.join(input_dir, filename)
    img = cv2.imread(path)
    if img is None:
        continue

    results = model(img)

    for i, box in enumerate(results[0].boxes):
        cls = int(box.cls[0])
        conf = float(box.conf[0])

        # COCO class 0 = person
        if cls != 0 or conf < 0.4:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        crop = img[y1:y2, x1:x2]

        temp_crop = "temp_crop.jpg"
        cv2.imwrite(temp_crop, crop)

        try:
            match = DeepFace.verify(
                img1_path=reference_img,
                img2_path=temp_crop,
                enforce_detection=False
            )

            if match["verified"]:
                out_path = os.path.join(output_dir, f"{filename}_{i}.jpg")
                cv2.imwrite(out_path, crop)

        except Exception:
            pass