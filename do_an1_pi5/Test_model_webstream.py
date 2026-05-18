import os
os.environ["QT_QPA_PLATFORM"] = "offscreen"

from ultralytics import YOLO
from picamera2 import Picamera2
import cv2
import time
from flask import Flask, Response

app = Flask(__name__)

# Load NCNN model 
# LƯU Ý QUAN TRỌNG: Truyền vào ĐƯỜNG DẪN TỚI THƯ MỤC, KHÔNG PHẢI FILE .bin hay .param
print("Đang load NCNN model...")
model = YOLO("/home/pi5/do_an1/best_ncnn_model", task='detect') 
print("Load model thành công!")

from picamera2 import Picamera2
import libcamera # Thêm thư viện này để tinh chỉnh control

picam2 = Picamera2()

# 1. Đặt độ phân giải Full HD (1920x1080) thay vì 4608x2592 để giữ FPS ổn định
config = picam2.create_preview_configuration(
    main={"format": 'RGB888', "size": (1920, 1080)}
)
picam2.configure(config)

# 2. Tinh chỉnh thông số (Max Setting cho chất lượng thu nhận)
# Module V3 có Autofocus, chúng ta phải bật nó lên!
picam2.set_controls({
    "AfMode": libcamera.controls.AfModeEnum.Continuous, # Bật tự động lấy nét liên tục
    "Sharpness": 1.5,   # Tăng độ sắc nét của viền vật thể (mặc định là 1.0)
    "Contrast": 1.2,    # Tăng độ tương phản để làm nổi bật ngọn lửa sáng trên nền tối
    "Saturation": 1.1   # Tăng nhẹ độ bão hòa màu để màu đỏ/vàng của lửa rực rỡ hơn
})

picam2.start()
# Warm-up
print("Warming up NCNN...")
for i in range(3):
    dummy = picam2.capture_array()
    dummy = cv2.cvtColor(dummy, cv2.COLOR_RGB2BGR)
    # Tạm bỏ device='cpu' vì Ultralytics tự động route NCNN chạy tối ưu nhất
    _ = model.predict(source=dummy, imgsz=640, 
                      conf=0.5, verbose=False)
print("Sẵn sàng! http://192.168.1.19:5000")

def generate_frames():
    prev_time = time.time()
    while True:
        frame = picam2.capture_array()
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        
        # Inference bằng NCNN
        results = model.predict(
            source=frame, 
            imgsz=640,  
            conf=0.5,   
            verbose=False
        )
        annotated = results[0].plot()
        
        # Tính và hiển thị FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if curr_time != prev_time else 0
        prev_time = curr_time
        cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        if len(results[0].boxes) > 0:
            cv2.putText(annotated, "FIRE!", (10, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            print(f"🔥 Phát hiện lửa! FPS: {fps:.1f}")
        
        _, buffer = cv2.imencode('.jpg', annotated, 
                                 [cv2.IMWRITE_JPEG_QUALITY, 70])
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

@app.route('/')
def index():
    return '''
    <html><body style="background:#111;color:#fff;text-align:center;margin:0;">
        <h2>🔥 Fire Detection - Pi 5 (NCNN)</h2>
        <img src="/video_feed" style="max-width:95%;border:2px solid #0f0;">
    </body></html>
    '''

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False, 
            threaded=False, use_reloader=False)
