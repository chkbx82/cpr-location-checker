import cv2
from ultralytics import YOLO

model = YOLO('./runs/detect/train2/weights/best.pt')

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("카메라를 열 수 없습니다.")
    exit()

print("감지 시작, (q)")

while True:
    ret, frame = cap.read()
    if not ret:
        print("프레임을 가져올 수 없습니다.")
        break

    results = model.predict(
        source=frame,
        conf=0.05,
        save=False,
        verbose=False
    )

    for result in results:
        nipple_centers = []
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            continue

        for i in range(len(boxes)):
            print("감지")
            x1, y1, x2, y2 = map(int, boxes.xyxy[i].tolist())
            conf = float(boxes.conf[i])
            cls_id = int(boxes.cls[i])
            class_name = result.names[cls_id]

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"{class_name} {conf:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            if class_name == "nipples":
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                nipple_centers.append((cx, cy))
        
        if len(nipple_centers) == 2:
            (x_a, y_a), (x_b, y_b) = nipple_centers

            mid_x = (x_a + x_b) // 2 + 45 
            mid_y = ((y_a + y_b) // 2) - 70  

            cv2.circle(
                frame,
                (mid_x, mid_y),
                6,
                (255, 0, 0), 
                -1
            )

            cv2.putText(
                frame,
                f"here.",
                (mid_x-2, mid_y - 13),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    cv2.imshow("CPR Location Checker", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
