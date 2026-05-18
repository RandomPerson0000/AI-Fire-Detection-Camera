import os
# Tắt giao diện đồ họa để chạy ngầm
os.environ["QT_QPA_PLATFORM"] = "offscreen"

from ultralytics import YOLO
from picamera2 import Picamera2
import libcamera
import cv2
import time
from datetime import datetime
import threading

# Import thư viện phần cứng
from gpiozero import LED, PWMOutputDevice

# ==========================================
# 1. KHỞI TẠO PHẦN CỨNG (CÒI PWM & ĐÈN)
# ==========================================
print("Đang khởi tạo phần cứng (GPIO)...")
den = LED(17) 
# Khai báo chân 27 là PWM, ép tần số hoạt động ở 2100Hz
coi = PWMOutputDevice(27, frequency=2100)

# Các biến để điều khiển luồng báo động chạy ngầm
is_alarming = False
stop_alarm_thread = False

def alarm_worker():
    """Luồng chạy ngầm để chớp đèn và kêu còi đồng bộ"""
    while not stop_alarm_thread:
        if is_alarming:
            den.on()
            coi.value = 0.5  # Duty cycle 50% -> Phát âm thanh to nhất ở 2100Hz
            time.sleep(0.2)  # Kêu trong 0.2 giây
            
            den.off()
            coi.value = 0.0  # Duty cycle 0% -> Tắt còi
            time.sleep(0.2)  # Im lặng 0.2 giây
        else:
            den.off()
            coi.value = 0.0
            time.sleep(0.1)  # Chờ nhẹ để tiết kiệm CPU khi an toàn

# Khởi động luồng báo động
alarm_thread = threading.Thread(target=alarm_worker, daemon=True)
alarm_thread.start()

# ==========================================
# 2. KHỞI TẠO MODEL VÀ CAMERA
# ==========================================
print("Đang khởi động AI Model NCNN...")
model = YOLO("/home/pi5/do_an1/best_ncnn_model", task='detect')

print("Đang cấu hình Camera V3 (Dual Stream)...")
picam2 = Picamera2()
config = picam2.create_video_configuration(
    main={"format": 'RGB888', "size": (4608, 2592)},
    lores={"format": 'RGB888', "size": (640, 640)}
)
picam2.configure(config)

picam2.set_controls({
    "AfMode": libcamera.controls.AfModeEnum.Continuous,
    "Sharpness": 1.5,
    "Contrast": 1.2
})

picam2.start()
time.sleep(2) 
print("✅ Hệ thống đang chạy ngầm. Giám sát 24/7...")
print("Nhấn Ctrl+C để dừng.")

# ==========================================
# 3. VÒNG LẶP GIÁM SÁT CHÍNH
# ==========================================
COOLDOWN_TIME = 5.0 
last_save_time = 0

try:
    while True:
        # Lấy ảnh cho AI (Mảng này đang là RGB)
        lores_frame_rgb = picam2.capture_array("lores")
        
        results = model.predict(
            source=lores_frame_rgb, 
            imgsz=640, 
            conf=0.3, 
            verbose=False 
        )
        
        # NẾU PHÁT HIỆN CÓ LỬA
        if len(results[0].boxes) > 0:
            
            # --- BẬT CẢNH BÁO ---
            if not is_alarming:
                print("🚨 CẢNH BÁO LỬA! Còi 2100Hz đang hú...")
                is_alarming = True # Luồng ngầm sẽ tự động bíp bíp
            
            # --- CHỤP ẢNH BẰNG CHỨNG ---
            current_time = time.time()
            if current_time - last_save_time > COOLDOWN_TIME:
                print("📸 Đang chụp ảnh 12MP bằng chứng...")
                
                # 1. Chụp ảnh lớn (Mảng màu RGB)
                main_frame_rgb = picam2.capture_array("main")
                
                # 2. Tính tỷ lệ phóng to (từ 640 lên 4608 và 2592)
                scale_x = 4608 / 640  
                scale_y = 2592 / 640  
                
                # 3. Vẽ khung đỏ lên ảnh lớn
                for box in results[0].boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    
                    X1 = int(x1 * scale_x)
                    X2 = int(x2 * scale_x)
                    Y1 = int(y1 * scale_y)
                    Y2 = int(y2 * scale_y)
                    
                    cv2.rectangle(main_frame_rgb, (X1, Y1), (X2, Y2), (0, 0, 255), 15)
                    cv2.putText(main_frame_rgb, "FIRE!", (X1, Y1 - 30), 
                                cv2.FONT_HERSHEY_SIMPLEX, 4.0, (0, 0, 255), 10)

                # 4. Lưu file bằng OpenCV
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"fire_alert_{timestamp}.jpg"
                save_path = os.path.join("/home/pi5/do_an1", filename)
                
                cv2.imwrite(save_path, main_frame_rgb, [cv2.IMWRITE_JPEG_QUALITY, 100])
                print(f"✅ Đã lưu ảnh thành công: {filename}")
                
                last_save_time = current_time

        # NẾU KHÔNG CÓ LỬA
        else:
            if is_alarming:
                print("✅ An toàn. Đã tắt cảnh báo.")
                is_alarming = False # Luồng ngầm sẽ tự động im lặng

except KeyboardInterrupt:
    print("\nĐã nhận lệnh dừng từ người dùng.")
finally:
    # Dọn dẹp sạch sẽ khi thoát
    stop_alarm_thread = True
    time.sleep(0.3) # Đợi luồng ngầm dừng hẳn
    den.off()
    coi.value = 0.0
    coi.close()
    picam2.stop()
    print("Hệ thống đã tắt an toàn.")
