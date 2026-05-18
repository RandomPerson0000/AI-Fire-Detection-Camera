# Test thử trên webcam máy tính
import time
from ultralytics import YOLO
import cv2
import torch

def main():
    # 1. Load model
    yolo_model = YOLO("D:\\Do an_python\\Do-an_python_negsamples(1class)\\Project1\\runs\\detect\\runs_indoor_fire_with_negatives_samples\\train\\fire_detection_fire_with_negatives_samples_on_pi5\\weights\\best.pt")
    print(f"Load model thành công!")
    print(f"Đang dùng: {'GPU' if torch.cuda.is_available() else 'CPU'}")
    
    #Kiểm tra tên class thực tế
    print(f"Các class trong model: {yolo_model.names}")

    # Tìm class ID của "Fire"
    fire_class_id = None
    for class_id, class_name in yolo_model.names.items():
        if class_name.lower() == "fire":
            fire_class_id = class_id
            break

    if fire_class_id is None:
        print("Không tìm thấy class 'Fire' trong model!")
        print("Vui lòng kiểm tra lại tên class ở trên và sửa code cho đúng.")
        return

    print(f"Class 'Fire' có ID: {fire_class_id}")

    # 2. Mở webcam
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Không mở được webcam!")
        return

    print("Webcam sẵn sàng!")
    print("Nhấn Q để thoát")

    # Biến tính FPS thực tế
    prev_time = time.time()
    fps = 0
    
    # 3. Vòng lặp detect
    while True:
        ret, frame = cap.read()

        if not ret:
            print("Không đọc được frame!")
            break

        # Detect - chỉ lấy class Flame
        results = yolo_model.predict(
            source=frame,
            device=0 if torch.cuda.is_available() else 'cpu',
            imgsz=1280,
            conf=0.5,
            classes=[fire_class_id],
            verbose=False
        )

        # Vẽ kết quả lên frame
        annotated_frame = results[0].plot()

        # Tính FPS thực tế
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
        prev_time = curr_time

        cv2.putText(
            annotated_frame,
            f"FPS: {fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1, (0, 255, 0), 2
        )

        flame_count = len(results[0].boxes)
        
        if flame_count > 0:
            cv2.putText(
                annotated_frame,
                f"FIRE DETECTED! ({flame_count})",
                (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 0, 255), 2
            )
            print(f"⚠️  Phát hiện {flame_count} ngọn lửa!")
        # Hiển thị frame
        cv2.imshow("Fire Detection - Webcam", annotated_frame)
        #Nhấn Q để exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Đã nhấn Q - Thoát chương trình")
            break
    #4. Giải phóng tài nguyên
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()