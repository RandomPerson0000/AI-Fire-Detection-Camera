from picamera2 import Picamera2
import time

# Khởi tạo camera
picam2 = Picamera2()

# Cấu hình camera
config = picam2.create_still_configuration()
picam2.configure(config)

# Bắt đầu preview
picam2.start()

# Chụp ảnh sau 2 giây
time.sleep(2)
picam2.capture_file("test_photo.jpg")

# Dừng camera
picam2.stop()
print("Chụp ảnh thành công: test_photo.jpg")
