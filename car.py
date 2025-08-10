import cv2
import numpy as np
import os
import easyocr
from ultralytics import YOLO
import time
import re

# 등록된 번호판 리스트 불러오기
def load_known_plates(filepath):
    with open(filepath, 'r', encoding='cp949') as f:
        return set(line.strip() for line in f if line.strip())

known_plates_from_file = load_known_plates('ex.csv')
# print("[INFO] 등록된 번호판 예시:", list(known_plates_from_file)[:3])

# 모델 로드 (YOLOv8)
model = YOLO('yolov8s.pt')
ocr_reader = easyocr.Reader(['ko', 'en'])

# 상태 저장용 딕셔너리
trackers = {}
vehicle_still_frames = {}
already_saved = {}

# 저장 경로
output_dir = "car_detected"
os.makedirs(output_dir, exist_ok=True)

# 영상 로드 및 FPS 확인
cap = cv2.VideoCapture("data/car.mp4")
if not cap.isOpened():
    raise Exception("❌ 영상 파일을 열 수 없습니다. 경로 확인 필요")

fps = cap.get(cv2.CAP_PROP_FPS)
STILL_FRAME_THRESHOLD = int(fps * 2)
# print(f"[INFO] FPS: {fps}, 정지 프레임 기준: {STILL_FRAME_THRESHOLD}")

# 차량 감지 함수 (YOLOv8)
def detect_vehicles(frame):
    results = model(frame, verbose=False)
    boxes = []
    for r in results:
        if r.boxes is not None:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                if conf > 0.5 and cls == 2:  # car
                    w = x2 - x1
                    h = y2 - y1
                    boxes.append((x1, y1, w, h))
    return boxes

# 번호판 인식 + 필터링 + 박스 표시
def recognize_plate(plate_img, frame, offset=(0, 0)):
    start = time.time()  # ✅ 시작 시간

    results = ocr_reader.readtext(plate_img)
    elapsed = time.time() - start  # ✅ 걸린 시간

    print(f"[TIME] OCR 처리 시간: {elapsed:.3f}초")
    # print("[OCR 결과]", results)

    for bbox, text, conf in results:
        text = text.strip().replace(" ", "")
        if conf > 0.3 and re.match(r'^\d{2,3}[가-힣]\d{3,4}$', text):
            (tl, tr, br, bl) = bbox
            pts = np.array([
                [int(tl[0] + offset[0]), int(tl[1] + offset[1])],
                [int(tr[0] + offset[0]), int(tr[1] + offset[1])],
                [int(br[0] + offset[0]), int(br[1] + offset[1])],
                [int(bl[0] + offset[0]), int(bl[1] + offset[1])]
            ], np.int32)
            cv2.polylines(frame, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
            return text, bbox

    return None, None

# 메인 루프
frame_id = 0
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_id += 1
    vehicle_boxes = detect_vehicles(frame)

    for i, (x, y, w, h) in enumerate(vehicle_boxes):
        center = (x + w // 2, y + h // 2)
        key = f"v_{i}"

        # 차량 움직임 판단
        last_pos = trackers.get(key)
        if last_pos and np.linalg.norm(np.array(center) - np.array(last_pos)) < 5:
            vehicle_still_frames[key] = vehicle_still_frames.get(key, 0) + 1
        else:
            vehicle_still_frames[key] = 0

        # 차량 박스 표시
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 0), 2)

        if vehicle_still_frames[key] > STILL_FRAME_THRESHOLD and not already_saved.get(key, False):
            cv2.putText(frame, "STILL", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

            vehicle_crop = frame[y:y + h, x:x + w]
            h_vehicle = vehicle_crop.shape[0]

            # 중간~하단 40%만 OCR
            start_y = int(h_vehicle * 0.4)
            end_y = int(h_vehicle * 0.8)
            cropped_area = vehicle_crop[start_y:end_y, :]
            crop_offset = (x, y + start_y)

            cv2.imwrite(f"crop_debug_{frame_id}.jpg", cropped_area)

            plate_number, bbox = recognize_plate(cropped_area, frame, offset=crop_offset)

            if plate_number:
                cv2.putText(frame, plate_number, (x, y + h + 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

                if plate_number not in known_plates_from_file:
                    timestamp = time.strftime("%Y%m%d_%H%M%S")

                    # 🚨 차량 전체 + 빨간 박스
                    alert_frame = frame.copy()
                    cv2.rectangle(alert_frame, (x, y), (x + w, y + h), (0, 0, 255), 3)

                    filename = f"{output_dir}/{plate_number}_{timestamp}.jpg"
                    cv2.imwrite(filename, alert_frame)
                    print(f"[ALERT] 미등록 차량 감지: {plate_number} → 저장됨: {filename}")

            already_saved[key] = True

        trackers[key] = center

    # 영상 출력
    cv2.imshow("Vehicle Detection", frame)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()  
