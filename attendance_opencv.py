import cv2
import face_recognition
import numpy as np
import requests
import base64
from datetime import datetime
import os
from pathlib import Path
import threading
import queue
import time

# ===== CẤU HÌNH =====
API_URL = 'http://localhost:5000/api'
THRESHOLD = 0.45  # Ngưỡng nhận diện (càng thấp càng nghiêm)
COOLDOWN_SECONDS = 5  # Thời gian chờ giữa các lần chấm công
CAMERA_INDEX = 0  # 0 = camera mặc định
RECOGNITION_INTERVAL = 1.5  # Nhận diện mỗi 1.5 giây (tăng lên để giảm lag)

# ===== TỐI ƯU HIỆU NĂNG =====
DISPLAY_WIDTH = 1280  # Độ phân giải hiển thị
DISPLAY_HEIGHT = 720
PROCESS_WIDTH = 320   # Độ phân giải xử lý (tăng lên để detect tốt hơn)
PROCESS_HEIGHT = 240
JPEG_QUALITY = 60     # Chất lượng JPEG gửi API (30-70)
SKIP_FRAMES = 2       # Bỏ qua N frames để tăng tốc
DEBUG_MODE = True     # Bật debug logging

# ===== BIẾN TOÀN CỤC =====
last_attendance = {}
recognition_state = {
    'current_name': None,
    'current_confidence': 0,
    'face_location': None,
    'last_recognition_time': 0,
    'is_processing': False
}
frame_queue = queue.Queue(maxsize=2)  # Buffer nhỏ để tránh lag

def image_to_base64(image):
    """Chuyển numpy array sang base64 - TỐI ƯU"""
    from io import BytesIO
    from PIL import Image
    
    # Chuyển BGR sang RGB
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb_image)
    
    # Encode sang JPEG với quality thấp
    buffer = BytesIO()
    pil_image.save(buffer, format='JPEG', quality=JPEG_QUALITY)
    img_bytes = buffer.getvalue()
    
    # Base64
    img_base64 = base64.b64encode(img_bytes).decode('utf-8')
    return f"data:image/jpeg;base64,{img_base64}"

def check_attendance(name):
    """Gọi API để chấm công"""
    try:
        # Kiểm tra cooldown phía client
        now = datetime.now()
        if name in last_attendance:
            elapsed = (now - last_attendance[name]).total_seconds()
            if elapsed < COOLDOWN_SECONDS:
                return False, f"Vui lòng chờ {int(COOLDOWN_SECONDS - elapsed)}s"
        
        # Gọi API
        response = requests.post(
            f'{API_URL}/attendance',
            json={'name': name, 'is_auto': True},
            timeout=2  # Giảm timeout
        )
        
        if response.status_code == 200:
            data = response.json()
            if data.get('success'):
                last_attendance[name] = now
                return True, "Chấm công thành công"
            else:
                return False, data.get('message', 'Lỗi không xác định')
        else:
            return False, f"Lỗi API: {response.status_code}"
            
    except requests.exceptions.Timeout:
        return False, "Timeout"
    except Exception as e:
        return False, str(e)

def recognize_face_worker():
    """Worker thread xử lý nhận diện - KHÔNG BLOCK UI"""
    global recognition_state
    
    while True:
        try:
            # Lấy frame từ queue
            if frame_queue.empty():
                time.sleep(0.1)
                continue
                
            frame = frame_queue.get()
            
            # Đánh dấu đang xử lý
            recognition_state['is_processing'] = True
            
            if DEBUG_MODE:
                print(f"🔍 Đang xử lý frame {PROCESS_WIDTH}x{PROCESS_HEIGHT}...")
            
            # Resize CỰC NHỎ để gửi nhanh
            small_frame = cv2.resize(frame, (PROCESS_WIDTH, PROCESS_HEIGHT))
            
            # Chuyển sang base64
            start_time = time.time()
            image_base64 = image_to_base64(small_frame)
            if DEBUG_MODE:
                print(f"  ⏱️  Base64 encode: {(time.time() - start_time)*1000:.0f}ms")
            
            # Gọi API
            start_time = time.time()
            response = requests.post(
                f'{API_URL}/recognize',
                json={
                    'image': image_base64,
                    'threshold': THRESHOLD
                },
                timeout=3  # Tăng timeout lên 3s
            )
            
            api_time = (time.time() - start_time) * 1000
            if DEBUG_MODE:
                print(f"  ⏱️  API call: {api_time:.0f}ms")
            
            if response.status_code == 200:
                data = response.json()
                
                if DEBUG_MODE:
                    print(f"  📦 API response: {data}")
                
                if data.get('name'):
                    recognition_state['current_name'] = data['name']
                    recognition_state['current_confidence'] = data.get('confidence', 0)
                    recognition_state['face_location'] = data.get('location')
                    
                    if DEBUG_MODE:
                        print(f"  ✅ Nhận diện: {data['name']} ({data.get('confidence', 0)*100:.1f}%)")
                    
                    # Tự động chấm công (trong background)
                    success, message = check_attendance(recognition_state['current_name'])
                    if success:
                        timestamp = datetime.now().strftime("%H:%M:%S")
                        matched = data.get('matched_photos', 0)
                        print(f"✅ [{timestamp}] Chấm công: {recognition_state['current_name']} "
                              f"(tin cậy: {recognition_state['current_confidence']*100:.1f}%, {matched} ảnh khớp)")
                else:
                    if DEBUG_MODE:
                        print(f"  ⚠️  Không nhận diện được: {data.get('message', 'Unknown')}")
                    recognition_state['current_name'] = None
                    recognition_state['current_confidence'] = 0
                    recognition_state['face_location'] = None
            else:
                if DEBUG_MODE:
                    print(f"  ❌ API lỗi: {response.status_code}")
            
            recognition_state['is_processing'] = False
            
        except requests.exceptions.Timeout:
            recognition_state['is_processing'] = False
            print("⏱️  API timeout - có thể backend đang quá tải")
        except Exception as e:
            recognition_state['is_processing'] = False
            print(f"❌ Lỗi nhận diện: {e}")
        
        # Chờ trước khi xử lý tiếp
        time.sleep(0.5)

def draw_results(frame):
    """Vẽ khung và tên lên frame - TỐI ƯU"""
    current_name = recognition_state.get('current_name')
    face_location = recognition_state.get('face_location')
    
    if current_name and face_location:
        # Scale tọa độ từ PROCESS_WIDTH x PROCESS_HEIGHT lên kích thước hiển thị
        height, width = frame.shape[:2]
        scale_x = width / PROCESS_WIDTH
        scale_y = height / PROCESS_HEIGHT
        
        top, right, bottom, left = face_location
        top = int(top * scale_y)
        right = int(right * scale_x)
        bottom = int(bottom * scale_y)
        left = int(left * scale_x)
        
        # Vẽ khung xanh lá
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        
        # Vẽ nền tên
        cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 255, 0), cv2.FILLED)
        
        # Vẽ tên
        font = cv2.FONT_HERSHEY_DUPLEX
        cv2.putText(frame, current_name, (left + 6, bottom - 6), 
                   font, 0.6, (255, 255, 255), 1)
    
    return frame

def main():
    """Hàm chính - TỐI ƯU"""
    global recognition_state
    
    print("=" * 60)
    print("🎯 HỆ THỐNG CHẤM CÔNG TỰ ĐỘNG - OPENCV (TỐI ƯU)")
    print("=" * 60)
    print()
    
    # Kiểm tra kết nối API
    print("🔍 Đang kiểm tra kết nối API...")
    try:
        response = requests.get(f'{API_URL}/health', timeout=3)
        if response.status_code == 200:
            data = response.json()
            print("✅ Kết nối API thành công")
            print(f"📊 {data.get('registered_employees', 0)} nhân viên, "
                  f"{data.get('total_photos', 0)} ảnh trong hệ thống")
        else:
            print("❌ API không phản hồi đúng")
            return
    except Exception as e:
        print(f"❌ Không kết nối được API: {e}")
        print("   Vui lòng kiểm tra backend đã chạy chưa!")
        return
    
    # Kiểm tra có nhân viên nào chưa
    try:
        response = requests.get(f'{API_URL}/employees', timeout=3)
        if response.status_code == 200:
            data = response.json()
            if data.get('total', 0) == 0:
                print("⚠️  Chưa có nhân viên nào trong hệ thống!")
                print("   Vui lòng đăng ký khuôn mặt trước khi sử dụng.")
                return
        else:
            print("⚠️  Không thể kiểm tra danh sách nhân viên")
    except Exception as e:
        print(f"⚠️  Lỗi kiểm tra employees: {e}")
    
    # Mở camera
    print(f"📷 Đang mở camera {CAMERA_INDEX}...")
    video_capture = cv2.VideoCapture(CAMERA_INDEX)
    
    if not video_capture.isOpened():
        print("❌ Không thể mở camera!")
        return
    
    # ✅ TỐI ƯU: Cấu hình camera để giảm lag
    video_capture.set(cv2.CAP_PROP_FRAME_WIDTH, DISPLAY_WIDTH)
    video_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, DISPLAY_HEIGHT)
    video_capture.set(cv2.CAP_PROP_FPS, 30)
    video_capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Buffer nhỏ = ít lag
    
    print("✅ Camera đã sẵn sàng")
    print()
    print("📋 HƯỚNG DẪN:")
    print("   • Đứng trước camera để chấm công tự động")
    print("   • Nhấn 'q' để thoát")
    print("   • Nhấn 'r' để làm mới trạng thái")
    print(f"   • Hiệu suất: {DISPLAY_WIDTH}x{DISPLAY_HEIGHT} hiển thị, "
          f"{PROCESS_WIDTH}x{PROCESS_HEIGHT} xử lý")
    print("=" * 60)
    print()
    
    # ✅ Khởi động worker thread cho nhận diện
    recognition_thread = threading.Thread(target=recognize_face_worker, daemon=True)
    recognition_thread.start()
    print("✅ Đã khởi động background recognition thread")
    
    frame_count = 0
    fps_start_time = time.time()
    fps = 0
    
    try:
        while True:
            ret, frame = video_capture.read()
            if not ret:
                print("❌ Không đọc được frame từ camera")
                break
            
            frame_count += 1
            
            # ✅ Bỏ qua frames để tăng tốc
            if frame_count % SKIP_FRAMES != 0:
                continue
            
            # ✅ Tính FPS
            if frame_count % 30 == 0:
                fps = 30 / (time.time() - fps_start_time)
                fps_start_time = time.time()
            
            # ✅ Gửi frame cho worker thread (không chờ)
            current_time = time.time()
            if (current_time - recognition_state['last_recognition_time'] >= RECOGNITION_INTERVAL 
                and not recognition_state['is_processing']):
                
                if not frame_queue.full():
                    frame_queue.put(frame.copy())
                    recognition_state['last_recognition_time'] = current_time
            
            # Vẽ kết quả
            frame = draw_results(frame)
            
            # Thêm text hướng dẫn
            cv2.putText(frame, "Nhan 'q' de thoat | 'r' de reset", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Hiển thị FPS
            cv2.putText(frame, f"FPS: {fps:.1f}", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
            # Hiển thị trạng thái nhận diện
            if recognition_state['current_name']:
                status_text = f"Nhan dien: {recognition_state['current_name']} ({recognition_state['current_confidence']*100:.1f}%)"
                cv2.putText(frame, status_text, (10, 90), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            else:
                status = "Dang xu ly..." if recognition_state['is_processing'] else "Dang quet..."
                cv2.putText(frame, status, (10, 90), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Hiển thị
            cv2.imshow('Cham cong tu dong - OpenCV', frame)
            
            # Xử lý phím
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\n👋 Đang thoát...")
                break
            elif key == ord('r'):
                print("\n🔄 Đã reset trạng thái")
                recognition_state['current_name'] = None
                recognition_state['current_confidence'] = 0
                recognition_state['face_location'] = None
                # Clear queue
                while not frame_queue.empty():
                    frame_queue.get()
    
    except KeyboardInterrupt:
        print("\n👋 Đang thoát...")
    
    # Dọn dẹp
    video_capture.release()
    cv2.destroyAllWindows()
    print("✅ Đã đóng camera")

if __name__ == "__main__":
    main()