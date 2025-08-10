from ultralytics import YOLO
import cv2
from datetime import datetime
from pathlib import Path

# 모델 로드
model = YOLO('yolov8s.pt')

# 감지할 클래스
target_classes = ['chair', 'couch']  # coco dataset 기준

# 영상 경로
video_path = "data/chair1.mp4"

# 저장 폴더
save_path = Path("trash_detected")
save_path.mkdir(exist_ok=True)

# 영상 열기
cap = cv2.VideoCapture(video_path)
frame_idx = 0
names = model.names  # 클래스 id → 이름 매핑

found = False

while cap.isOpened() and not found:
    ret, frame = cap.read()
    if not ret:
        break

    frame_idx += 1
    results = model(frame)[0]

    for box in results.boxes:
        cls_id = int(box.cls[0])
        class_name = names[cls_id]

        if class_name in target_classes:
            # 좌표
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            # 빨간 박스
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            # 라벨
            cv2.putText(frame, class_name, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            # 저장 파일명 (현재시간)
            now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
            file_path = save_path / f"{now_str}.jpg"
            cv2.imwrite(str(file_path), frame)
            print(f"[✔] 감지됨! 이미지 저장 완료: {file_path}")

            found = True
            break  # 박스 루프 탈출

cap.release()

if not found:
    print("❌ 영상에서 의자/소파를 찾지 못했습니다.")
