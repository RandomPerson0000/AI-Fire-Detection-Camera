import os
# Tắt giao diện đồ họa để chạy ngầm hoàn toàn
os.environ["QT_QPA_PLATFORM"] = "offscreen"

from ultralytics import YOLO
from picamera2 import Picamera2
import libcamera
import cv2
import time
from datetime import datetime


# ==========================================
# 1. KHỞI TẠO MODEL VÀ CAMERA
# ==========================================
print("Đang khởi động AI Model NCNN...")
# Thay đổi đường dẫn model nếu cần
model = YOLO("/home/pi5/do_an1/best_ncnn_model", task='detect')

print("Đang cấu hình Camera V3 (Dual Stream)...")
picam2 = Picamera2()
config = picam2.create_video_configuration(
    # Luồng chính (main): Độ phân giải kịch trần IMX708
    main={"format": 'RGB888', "size": (4608, 2592)},
    # Luồng phụ (lores): Kích thước chuẩn cho model của bạn
    lores={"format": 'RGB888', "size": (640, 640)}
)
picam2.configure(config)

# Tinh chỉnh phần cứng camera bắt nét lửa tốt nhất
picam2.set_controls({
    "AfMode": libcamera.controls.AfModeEnum.Continuous, # Bật tự động lấy nét
    "Sharpness": 1.5,   # Tăng độ nét viền
    "Contrast": 1.2     # Tăng tương phản
})

picam2.start()
time.sleep(2) # Đợi cảm biến ổn định ánh sáng và lấy nét
print("✅ Hệ thống đang chạy ngầm. Giám sát 24/7...")
print("Nhấn Ctrl+C để dừng.")

# ==========================================
# 2. VÒNG LẶP GIÁM SÁT CHÍNH
# ==========================================
COOLDOWN_TIME = 5.0 # Thời gian nghỉ giữa các lần chụp (giây)
last_save_time = 0

try:
    while True:
        # Lấy ảnh từ luồng phụ để AI quét (Picamera2 trả về RGB)
        lores_frame_rgb = picam2.capture_array("lores")
        
        # Đưa trực tiếp vào YOLO (Ultralytics tự xử lý RGB chuẩn)
        results = model.predict(
            source=lores_frame_rgb, 
            imgsz=640, 
            conf=0.3, 
            verbose=False # Tắt log rác
        )
        
        # Nếu AI phát hiện có lửa
        if len(results[0].boxes) > 0:
            current_time = time.time()
            
            # Kiểm tra thời gian cooldown để không spam thẻ nhớ
            if current_time - last_save_time > COOLDOWN_TIME:
                print("🔥 PHÁT HIỆN LỬA! Đang xử lý và lưu ảnh bằng chứng...")
                
                # BƯỚC 1: Chụp liền khung hình 11.9MP từ luồng chính
                main_frame_rgb = picam2.capture_array("main")
                
                # BƯỚC 2: FIX LỖI MÀU (Chuyển RGB của Camera sang BGR của OpenCV)
                # Đảm bảo lửa màu cam/đỏ chứ không bị ngược thành xanh dương nữa
                #main_frame_bgr = cv2.cvtColor(main_frame_rgb, cv2.COLOR_RGB2BGR)
                
                # BƯỚC 3: TÍNH TỶ LỆ PHÓNG TO
                # Từ 640x640 lên 4608x2592
                scale_x = 4608 / 640  # Tương đương x7.2
                scale_y = 2592 / 640  # Tương đương x4.05
                
                # BƯỚC 4: VẼ BOUNDING BOX LÊN ẢNH LỚN
                for box in results[0].boxes:
                    # Lấy tọa độ (x1, y1, x2, y2) trên ảnh nhỏ 640x640
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    
                    # Nhân tỷ lệ để có tọa độ trên ảnh 4608x2592
                    # Lệnh int() để làm tròn thành số nguyên (pixel)
                    X1 = int(x1 * scale_x)
                    X2 = int(x2 * scale_x)
                    Y1 = int(y1 * scale_y)
                    Y2 = int(y2 * scale_y)
                    
                    # Vẽ khung hình chữ nhật (Màu đỏ BGR: 0, 0, 255) - viền 15 pixel
                    cv2.rectangle(main_frame_rgb, (X1, Y1), (X2, Y2), (0, 0, 255), 15)
                    
                    # Thêm chữ "FIRE!" phía trên khung
                    cv2.putText(main_frame_rgb, "FIRE!", (X1, Y1 - 30), 
                                cv2.FONT_HERSHEY_SIMPLEX, 4.0, (0, 0, 255), 10)

                # BƯỚC 5: LƯU ẢNH
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"fire_alert_{timestamp}.jpg"
                save_path = os.path.join("/home/pi5/do_an1", filename)
                
                # Lưu file với chất lượng JPEG 100% (không nén suy hao)
                cv2.imwrite(save_path, main_frame_rgb, [cv2.IMWRITE_JPEG_QUALITY, 100])
                print(f"📸 Đã lưu ảnh thành công: {filename} (Đã fix màu và vẽ khung)")
                
                last_save_time = current_time

except KeyboardInterrupt:
    print("\nĐã nhận lệnh dừng từ người dùng.")
finally:
    picam2.stop()
    print("Camera đã được tắt an toàn.")
