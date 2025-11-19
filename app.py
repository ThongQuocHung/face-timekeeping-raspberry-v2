"""
Flask API Backend - HỖ TRỢ NHIỀU ẢNH CHO MỖI NHÂN VIÊN
Thay đổi chính:
- registered_faces[name] = [encoding1, encoding2, ...] thay vì encoding đơn
- Dùng compare_faces() với vote mechanism
- Thêm API để upload nhiều ảnh
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import face_recognition
import numpy as np
import base64
from io import BytesIO
from PIL import Image
import os
from datetime import datetime, timedelta
import pickle
import pandas as pd
import gc
from apscheduler.schedulers.background import BackgroundScheduler

app = Flask(__name__)
CORS(app)

# Đường dẫn lưu trữ
DATA_DIR = 'data'
PHOTOS_DIR = os.path.join(DATA_DIR, 'photos')
EMPLOYEES_CSV = os.path.join(DATA_DIR, 'employees.csv')
ATTENDANCE_CSV = os.path.join(DATA_DIR, 'attendance.csv')
ENCODINGS_FILE = os.path.join(DATA_DIR, 'face_encodings.pkl')

# ✅ Cache: Mỗi người có DANH SÁCH encodings
# registered_faces = {
#     'Nguyen Van A': [encoding1, encoding2, encoding3],
#     'Tran Thi B': [encoding4, encoding5]
# }
registered_faces = {}

def init_directories():
    """Tạo thư mục và file nếu chưa có"""
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(PHOTOS_DIR, exist_ok=True)
    
    if not os.path.exists(EMPLOYEES_CSV):
        df = pd.DataFrame(columns=['employee_id', 'name', 'photo_count', 'created_at'])
        df.to_csv(EMPLOYEES_CSV, index=False)
        print(f"✅ Đã tạo file: {EMPLOYEES_CSV}")
    
    if not os.path.exists(ATTENDANCE_CSV):
        df = pd.DataFrame(columns=['attendance_id', 'employee_id', 'timestamp', 'type', 'is_auto', 'is_deleted'])
        df.to_csv(ATTENDANCE_CSV, index=False)
        print(f"✅ Đã tạo file: {ATTENDANCE_CSV}")
    
    if not os.path.exists(ENCODINGS_FILE):
        with open(ENCODINGS_FILE, 'wb') as f:
            pickle.dump({}, f)
        print(f"✅ Đã tạo file: {ENCODINGS_FILE}")

def base64_to_image(base64_string):
    """Chuyển đổi base64 string sang numpy array"""
    if ',' in base64_string:
        base64_string = base64_string.split(',')[1]
    
    image_data = base64.b64decode(base64_string)
    image = Image.open(BytesIO(image_data))
    return np.array(image)

def load_face_encodings():
    """Load face encodings từ file pickle"""
    global registered_faces
    try:
        with open(ENCODINGS_FILE, 'rb') as f:
            registered_faces = pickle.load(f)
        
        total_photos = sum(len(encodings) for encodings in registered_faces.values())
        print(f"✅ Đã load {len(registered_faces)} nhân viên, {total_photos} ảnh")
    except Exception as e:
        print(f"❌ Lỗi load encodings: {e}")
        registered_faces = {}

def save_face_encodings():
    """Lưu face encodings vào file pickle"""
    try:
        with open(ENCODINGS_FILE, 'wb') as f:
            pickle.dump(registered_faces, f)
        total_photos = sum(len(encodings) for encodings in registered_faces.values())
        print(f"✅ Đã lưu {len(registered_faces)} nhân viên, {total_photos} ảnh")
    except Exception as e:
        print(f"❌ Lỗi lưu encodings: {e}")

def get_employees_df():
    """Đọc danh sách nhân viên từ CSV"""
    try:
        df = pd.read_csv(EMPLOYEES_CSV)
        if 'photo_count' not in df.columns:
            df['photo_count'] = 1
        return df
    except Exception as e:
        print(f"❌ Lỗi đọc employees.csv: {e}")
        return pd.DataFrame(columns=['employee_id', 'name', 'photo_count', 'created_at'])

def save_employees_df(df):
    """Lưu danh sách nhân viên vào CSV"""
    try:
        df.to_csv(EMPLOYEES_CSV, index=False)
        print(f"✅ Đã lưu {len(df)} nhân viên vào CSV")
    except Exception as e:
        print(f"❌ Lỗi lưu employees.csv: {e}")

def get_attendance_df():
    """Đọc lịch sử chấm công từ CSV"""
    try:
        df = pd.read_csv(ATTENDANCE_CSV)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        if 'is_deleted' not in df.columns:
            df['is_deleted'] = False
        return df
    except Exception as e:
        print(f"❌ Lỗi đọc attendance.csv: {e}")
        return pd.DataFrame(columns=['attendance_id', 'employee_id', 'timestamp', 'type', 'is_auto', 'is_deleted'])

def save_attendance_record(name, is_auto):
    """Lưu bản ghi chấm công vào CSV"""
    try:
        emp_df = get_employees_df()
        employee = emp_df[emp_df['name'] == name]
        if employee.empty:
            print(f"❌ Không tìm thấy nhân viên: {name}")
            return False
        employee_id = employee.iloc[0]['employee_id']
        
        att_df = get_attendance_df()
        if att_df.empty:
            attendance_id = 1
        else:
            attendance_id = att_df['attendance_id'].max() + 1
        
        new_record = pd.DataFrame([{
            'attendance_id': attendance_id,
            'employee_id': employee_id,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'type': 'presence',
            'is_auto': is_auto,
            'is_deleted': False
        }])
        df = pd.concat([att_df, new_record], ignore_index=True)
        df.to_csv(ATTENDANCE_CSV, index=False)
        print(f"✅ Đã lưu presence: {name} (ID: {employee_id})")
        return True
    except Exception as e:
        print(f"❌ Lỗi lưu attendance: {e}")
        return False

def process_daily_attendance():
    """Cronjob chạy vào 00h30 mỗi ngày"""
    try:
        print("\n" + "="*60)
        print(f"🕐 [{datetime.now()}] Bắt đầu xử lý chấm công cuối ngày...")
        
        df = get_attendance_df()
        if df.empty:
            print("❌ Không có dữ liệu chấm công")
            return
        
        yesterday = (datetime.now() - timedelta(days=1)).date()
        df['date'] = df['timestamp'].dt.date
        yesterday_records = df[(df['date'] == yesterday) & (df['is_deleted'] == False)]
        
        if yesterday_records.empty:
            print(f"❌ Không có records cho ngày {yesterday}")
            return
        
        processed_count = 0
        for employee_id, group in yesterday_records.groupby('employee_id'):
            group = group.sort_values('timestamp')
            
            if len(group) == 1:
                df.loc[group.index[0], 'type'] = 'checkin'
                print(f"  ⚠️  Nhân viên ID {employee_id}: Chỉ có check-in")
            else:
                df.loc[group.index[0], 'type'] = 'checkin'
                df.loc[group.index[-1], 'type'] = 'checkout'
                middle_indices = group.index[1:-1]
                df.loc[middle_indices, 'is_deleted'] = True
                print(f"  ✅ Nhân viên ID {employee_id}: Check-in + Check-out + xóa {len(middle_indices)} records")
            
            processed_count += 1
        
        df.to_csv(ATTENDANCE_CSV, index=False)
        print(f"✅ Đã xử lý {processed_count} nhân viên cho ngày {yesterday}")
        print("="*60 + "\n")
    except Exception as e:
        print(f"❌ Lỗi xử lý daily attendance: {e}")

@app.after_request
def after_request(response):
    gc.collect()
    return response

@app.route('/api/health', methods=['GET'])
def health_check():
    """Kiểm tra API hoạt động"""
    total_photos = sum(len(encodings) for encodings in registered_faces.values())
    return jsonify({
        'status': 'ok',
        'mode': 'offline',
        'registered_employees': len(registered_faces),
        'total_photos': total_photos
    })

@app.route('/api/recognize', methods=['POST'])
def recognize_face():
    """✅ Nhận diện khuôn mặt - DÙNG COMPARE_FACES + VOTE"""
    try:
        data = request.json
        image_base64 = data.get('image')
        threshold = data.get('threshold', 0.45)
        
        if not image_base64:
            return jsonify({'error': 'Thiếu ảnh'}), 400
        
        if len(registered_faces) == 0:
            return jsonify({'name': None, 'message': 'Chưa có nhân viên nào'})
        
        image = base64_to_image(image_base64)
        face_locations = face_recognition.face_locations(image)
        
        if len(face_locations) == 0:
            return jsonify({'name': None, 'message': 'Không phát hiện khuôn mặt'})
        
        face_encodings = face_recognition.face_encodings(image, face_locations)
        
        if len(face_encodings) == 0:
            return jsonify({'name': None, 'message': 'Không thể mã hóa khuôn mặt'})
        
        face_encoding = face_encodings[0]
        
        # ✅ Chuẩn bị list encodings và names để so sánh
        known_encodings = []
        known_names = []
        
        for name, encodings_list in registered_faces.items():
            for encoding in encodings_list:
                known_encodings.append(encoding)
                known_names.append(name)
        
        # ✅ So sánh với threshold
        matches = face_recognition.compare_faces(known_encodings, face_encoding, tolerance=threshold)
        
        # ✅ Kiểm tra có match nào không
        if True not in matches:
            return jsonify({
                'name': None,
                'message': 'Không nhận diện được (không có khuôn mặt khớp)'
            })
        
        # ✅ Vote mechanism: Đếm số lượng ảnh khớp cho mỗi người
        matched_idxs = [i for (i, b) in enumerate(matches) if b]
        counts = {}
        
        for i in matched_idxs:
            name = known_names[i]
            counts[name] = counts.get(name, 0) + 1
        
        # ✅ Chọn người có nhiều votes nhất
        best_match = max(counts, key=counts.get)
        
        # ✅ Tính confidence (trung bình distance của các ảnh khớp)
        distances = []
        for i in matched_idxs:
            if known_names[i] == best_match:
                dist = face_recognition.face_distance([known_encodings[i]], face_encoding)[0]
                distances.append(dist)
        
        avg_distance = sum(distances) / len(distances)
        confidence = 1 - avg_distance
        
        return jsonify({
            'name': best_match,
            'confidence': round(confidence, 3),
            'distance': round(avg_distance, 3),
            'location': face_locations[0],
            'matched_photos': counts[best_match],  # Số ảnh khớp
            'total_votes': counts  # Debug info
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/register', methods=['POST'])
def register_face():
    """✅ Đăng ký khuôn mặt - HỖ TRỢ NHIỀU ẢNH"""
    try:
        data = request.json
        name = data.get('name')
        image_base64 = data.get('image')
        
        if not name or not image_base64:
            return jsonify({'error': 'Thiếu tên hoặc ảnh'}), 400
        
        image = base64_to_image(image_base64)
        face_locations = face_recognition.face_locations(image)
        
        if len(face_locations) == 0:
            return jsonify({'error': 'Không phát hiện khuôn mặt'}), 400
        
        if len(face_locations) > 1:
            return jsonify({'error': 'Phát hiện nhiều hơn 1 khuôn mặt'}), 400
        
        face_encodings = face_recognition.face_encodings(image, face_locations)
        
        if len(face_encodings) == 0:
            return jsonify({'error': 'Không thể mã hóa khuôn mặt'}), 400
        
        face_encoding = face_encodings[0]
        
        # ✅ Lưu ảnh
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        photo_filename = f"{name.replace(' ', '_')}_{timestamp}.jpg"
        photo_path = os.path.join(PHOTOS_DIR, photo_filename)
        
        if ',' in image_base64:
            image_base64 = image_base64.split(',')[1]
        image_data = base64.b64decode(image_base64)
        with open(photo_path, 'wb') as f:
            f.write(image_data)
        
        df = get_employees_df()
        
        # ✅ Kiểm tra tên đã tồn tại chưa
        if name in df['name'].values:
            # Người đã tồn tại → Thêm ảnh mới
            registered_faces[name].append(face_encoding)
            
            # Cập nhật photo_count
            df.loc[df['name'] == name, 'photo_count'] = len(registered_faces[name])
            save_employees_df(df)
            save_face_encodings()
            
            return jsonify({
                'success': True,
                'message': f'Đã thêm ảnh thứ {len(registered_faces[name])} cho {name}',
                'photo_count': len(registered_faces[name]),
                'is_new_employee': False
            })
        else:
            # Nhân viên mới
            if df.empty:
                employee_id = 1
            else:
                employee_id = df['employee_id'].max() + 1
            
            new_employee = pd.DataFrame([{
                'employee_id': employee_id,
                'name': name,
                'photo_count': 1,
                'created_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }])
            df = pd.concat([df, new_employee], ignore_index=True)
            save_employees_df(df)
            
            # Lưu encoding (list)
            registered_faces[name] = [face_encoding]
            save_face_encodings()
            
            return jsonify({
                'success': True,
                'message': f'Đã đăng ký thành công: {name}',
                'employee_id': int(employee_id),
                'photo_count': 1,
                'is_new_employee': True
            })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/employees', methods=['GET'])
def get_employees():
    """Lấy danh sách nhân viên + số ảnh"""
    df = get_employees_df()
    employees = []
    for _, row in df.iterrows():
        name = row['name']
        photo_count = len(registered_faces.get(name, []))
        employees.append({
            'name': name,
            'photo_count': photo_count
        })
    
    return jsonify({
        'employees': employees,
        'total': len(df)
    })

@app.route('/api/employees/<name>', methods=['DELETE'])
def delete_employee(name):
    """Xóa nhân viên + tất cả ảnh"""
    try:
        df = get_employees_df()
        
        if name not in df['name'].values:
            return jsonify({'error': 'Nhân viên không tồn tại'}), 404
        
        # Xóa tất cả ảnh của người này
        for filename in os.listdir(PHOTOS_DIR):
            if filename.startswith(name.replace(' ', '_')):
                os.remove(os.path.join(PHOTOS_DIR, filename))
                print(f"✅ Đã xóa: {filename}")
        
        # Xóa khỏi CSV
        df = df[df['name'] != name]
        save_employees_df(df)
        
        # Xóa khỏi memory
        if name in registered_faces:
            del registered_faces[name]
            save_face_encodings()
        
        return jsonify({
            'success': True,
            'message': f'Đã xóa: {name}',
            'remaining': len(registered_faces)
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/attendance', methods=['POST'])
def check_attendance():
    """Chấm công"""
    try:
        data = request.json
        name = data.get('name')
        is_auto = data.get('is_auto', False)
        cooldown_seconds = 5
        
        if not name:
            return jsonify({'error': 'Thiếu tên nhân viên'}), 400
        
        emp_df = get_employees_df()
        employee = emp_df[emp_df['name'] == name]
        if employee.empty:
            return jsonify({'error': 'Nhân viên không tồn tại'}), 404
        employee_id = employee.iloc[0]['employee_id']
        
        df = get_attendance_df()
        
        if not df.empty:
            today = datetime.now().date()
            df['date'] = df['timestamp'].dt.date
            today_records = df[(df['employee_id'] == employee_id) & 
                              (df['date'] == today) & 
                              (df['is_deleted'] == False)]
            
            if not today_records.empty:
                last_record = today_records.iloc[-1]
                last_time = pd.to_datetime(last_record['timestamp'])
                time_diff = datetime.now() - last_time
                
                if time_diff < timedelta(seconds=cooldown_seconds):
                    remaining = cooldown_seconds - int(time_diff.total_seconds())
                    return jsonify({
                        'success': False,
                        'message': f'Đã ghi nhận! Vui lòng chờ {remaining} giây nữa'
                    }), 400
        
        success = save_attendance_record(name, is_auto)
        
        if success:
            return jsonify({
                'success': True,
                'message': f'Đã ghi nhận: {name}'
            })
        else:
            return jsonify({'error': 'Lỗi khi lưu chấm công'}), 500
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/attendance/today', methods=['GET'])
def get_today_attendance():
    """Lấy lịch sử chấm công hôm nay"""
    try:
        df = get_attendance_df()
        today = datetime.now().date()
        
        if not df.empty:
            df['date'] = df['timestamp'].dt.date
            today_records = df[(df['date'] == today) & 
                              (df['is_deleted'] == False) & 
                              (df['type'].isin(['checkin', 'checkout']))]
            
            emp_df = get_employees_df()
            
            records = []
            for _, row in today_records.iterrows():
                employee = emp_df[emp_df['employee_id'] == row['employee_id']]
                name = employee.iloc[0]['name'] if not employee.empty else 'Unknown'
                
                records.append({
                    'name': name,
                    'timestamp': row['timestamp'].strftime('%Y-%m-%d %H:%M:%S'),
                    'type': row['type'],
                    'is_auto': row['is_auto']
                })
            
            return jsonify({
                'records': records,
                'total': len(records)
            })
        else:
            return jsonify({'records': [], 'total': 0})
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Lấy thống kê"""
    try:
        emp_df = get_employees_df()
        att_df = get_attendance_df()
        
        total_employees = len(emp_df)
        
        att_df_active = att_df[att_df['is_deleted'] == False] if not att_df.empty else att_df
        total_records = len(att_df_active)
        
        today_attendance = 0
        if not att_df_active.empty:
            today = datetime.now().date()
            att_df_active['date'] = att_df_active['timestamp'].dt.date
            today_records = att_df_active[(att_df_active['date'] == today) & 
                                          (att_df_active['type'] == 'checkin')]
            today_attendance = today_records['employee_id'].nunique()
        
        total_photos = sum(len(encodings) for encodings in registered_faces.values())
        
        return jsonify({
            'total_employees': total_employees,
            'today_attendance': today_attendance,
            'total_records': total_records,
            'total_photos': total_photos
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/reload', methods=['POST'])
def reload_faces():
    """Tải lại face encodings"""
    try:
        load_face_encodings()
        return jsonify({
            'success': True,
            'total': len(registered_faces)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/process-daily', methods=['POST'])
def manual_process_daily():
    """API test daily processing"""
    try:
        process_daily_attendance()
        return jsonify({
            'success': True,
            'message': 'Đã xử lý xong'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("=" * 60)
    print("🚀 FACE RECOGNITION SYSTEM - MULTIPLE PHOTOS SUPPORT")
    print("=" * 60)
    print("📂 Đang khởi tạo...")
    init_directories()
    
    print("📦 Đang load face encodings...")
    load_face_encodings()
    
    scheduler = BackgroundScheduler()
    scheduler.add_job(
        func=process_daily_attendance,
        trigger="cron",
        hour=0,
        minute=30,
        id='daily_attendance_processor'
    )
    scheduler.start()
    print("⏰ Đã khởi động cronjob")
    
    print("✅ Hệ thống sẵn sàng!")
    total_photos = sum(len(encodings) for encodings in registered_faces.values())
    print(f"📊 {len(registered_faces)} nhân viên, {total_photos} ảnh")
    print(f"🌐 Server: http://localhost:5000")
    print("=" * 60)
    
    try:
        port = int(os.environ.get('PORT', 5000))
        app.run(host='0.0.0.0', port=port, debug=False)
    except (KeyboardInterrupt, SystemExit):
        scheduler.shutdown()
        print("\n👋 Đã tắt server")