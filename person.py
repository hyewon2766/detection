from ultralytics import YOLO
import cv2
from pathlib import Path
from datetime import datetime

# YOLO 모델 로드
model = YOLO('yolov8s.pt')  # 사람 감지 모델

# 영상 경로
video_path = 'data/human.mp4'

# 저장 경로
save_path = Path("fallen_detected")
save_path.mkdir(exist_ok=True)

# 쓰러짐 판단 함수 (바운딩박스 비율 기반)
def is_fallen_bbox(xyxy, ratio_thresh=1.2):
    x1, y1, x2, y2 = xyxy
    w = x2 - x1
    h = y2 - y1
    if h == 0:
        return False
    ratio = w / h
    return ratio > ratio_thresh  # 가로/세로 비율이 임계값보다 크면 쓰러짐으로 판단

cap = cv2.VideoCapture(video_path)
frame_idx = 0
saved = False  # 저장 여부 플래그

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_idx += 1
    results = model(frame)[0]
    fallen_detected = False

    for box in results.boxes:
        if int(box.cls[0]) == 0:  # class 0: person
            xyxy = box.xyxy.cpu().numpy()[0]
            fallen = is_fallen_bbox(xyxy)

            x1, y1, x2, y2 = map(int, xyxy)
            color = (0, 0, 255) if fallen else (0, 255, 0)  # 빨강(쓰러짐), 초록(정상)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            label = "FALLEN" if fallen else "Normal"
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # 쓰러진 사람 있으면 플래그 True
            if fallen:
                fallen_detected = True

    # 쓰러진 사람 발견 시 한 번만 저장
    if fallen_detected and not saved:
        now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = save_path / f"{now_str}.jpg"
        cv2.imwrite(str(out_path), frame)
        print(f"[💾] 쓰러진 사람 이미지 저장: {out_path}")
        saved = True  # 다시 저장하지 않도록 설정

    # 화면 표시
    cv2.imshow("Fall Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
