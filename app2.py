"""
Flask API Backend cho Face Recognition - OFFLINE VERSION với Odoo Sync
Chạy trên Raspberry Pi hoặc máy tính cá nhân
Không cần internet, dữ liệu lưu trong CSV và tự động đồng bộ lên Odoo

Cài đặt:
pip install flask flask-cors face_recognition opencv-python pillow pandas apscheduler requests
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
import requests
import json

# =====================================================
# CẤU HÌNH
# =====================================================
app = Flask(__name__)
CORS(app)

# Đường dẫn lưu trữ
DATA_DIR = 'data'
PHOTOS_DIR = os.path.join(DATA_DIR, 'photos')
EMPLOYEES_CSV = os.path.join(DATA_DIR, 'employees.csv')
ATTENDANCE_CSV = os.path.join(DATA_DIR, 'attendance.csv')
ENCODINGS_FILE = os.path.join(DATA_DIR, 'face_encodings.pkl')

# CẤU HÌNH ODOO
ODOO_URL = 'http://localhost:8069'  # ← THAY BẰNG URL ODOO CỦA BẠN
ODOO_API_KEY = 'your-secret-key-here-123456'    # ← THAY BẰNG API KEY CỦA BẠN
SYNC_TO_ODOO = True                  # ← BẬT/TẮT ĐỒNG BỘ

# Cache khuôn mặt trong memory
registered_faces = {}

# =====================================================
# HÀM ĐỒNG BỘ ODOO
# =====================================================

def sync_employee_to_odoo(employee_id, name, photo_path, created_at):
    """Đồng bộ nhân viên lên Odoo"""
    if not SYNC_TO_ODOO:
        return True
    
    try:
        url = f"{ODOO_URL}/api/face/employee/sync"
        payload = {
            "api_key": ODOO_API_KEY,
            "employee": {
                "employee_id": int(employee_id),
                "name": name,
                "photo_path": photo_path,
                "created_at": created_at
            }
        }
        
        headers = {'Content-Type': 'application/json'}
        response = requests.post(url, json=payload, headers=headers, timeout=5)
        
        if response.status_code == 200:
            result = response.json()
            if result.get('status') == 'success':
                print(f"✅ Đã đồng bộ nhân viên lên Odoo: {name}")
                return True
            else:
                print(f"⚠️  Odoo sync warning: {result.get('message')}")
                return False
        else:
            print(f"❌ Odoo sync failed: HTTP {response.status_code}")
            return False
            
    except requests.exceptions.Timeout:
        print("⚠️  Odoo sync timeout (không ảnh hưởng local)")
        return False
    except Exception as e:
        print(f"⚠️  Odoo sync error: {e}")
        return False

def sync_attendance_to_odoo(attendance_id, employee_id, timestamp, att_type, is_auto, is_deleted):
    """Đồng bộ chấm công lên Odoo"""
    if not SYNC_TO_ODOO:
        return True
    
    try:
        url = f"{ODOO_URL}/api/face/attendance/sync"
        payload = {
            "api_key": ODOO_API_KEY,
            "attendance": {
                "attendance_id": int(attendance_id),
                "employee_id": int(employee_id),
                "timestamp": timestamp,
                "type": att_type,
                "is_auto": is_auto,
                "is_deleted": is_deleted
            }
        }
        
        headers = {'Content-Type': 'application/json'}
        response = requests.post(url, json=payload, headers=headers, timeout=5)
        
        if response.status_code == 200:
            result = response.json()
            if result.get('status') == 'success':
                print(f"✅ Đã đồng bộ chấm công lên Odoo: ID {attendance_id}")
                return True
            else:
                print(f"⚠️  Odoo sync warning: {result.get('message')}")
                return False
        else:
            print(f"❌ Odoo sync failed: HTTP {response.status_code}")
            return False
            
    except requests.exceptions.Timeout:
        print("⚠️  Odoo sync timeout (không ảnh hưởng local)")
        return False
    except Exception as e:
        print(f"⚠️  Odoo sync error: {e}")
        return False

def sync_batch_attendance_to_odoo():
    """
    Đồng bộ hàng loạt chấm công của ngày hôm qua lên Odoo
    Gọi sau khi process_daily_attendance() hoàn thành
    """
    if not SYNC_TO_ODOO:
        return True
    
    try:
        df = get_attendance_df()
        yesterday = (datetime.now() - timedelta(days=1)).date()
        
        df['date'] = df['timestamp'].dt.date
        yesterday_records = df[df['date'] == yesterday]
        
        if yesterday_records.empty:
            print("ℹ️  Không có records nào để đồng bộ")
            return True
        
        # Chuyển đổi sang list of dicts
        attendances = []
        for _, row in yesterday_records.iterrows():
            attendances.append({
                "attendance_id": int(row['attendance_id']),
                "employee_id": int(row['employee_id']),
                "timestamp": row['timestamp'].strftime('%Y-%m-%d %H:%M:%S'),
                "type": row['type'],
                "is_auto": bool(row['is_auto']),
                "is_deleted": bool(row['is_deleted'])
            })
        
        url = f"{ODOO_URL}/api/face/attendance/sync_batch"
        payload = {
            "api_key": ODOO_API_KEY,
            "attendances": attendances
        }
        
        headers = {'Content-Type': 'application/json'}
        response = requests.post(url, json=payload, headers=headers, timeout=30)
        
        if response.status_code == 200:
            result = response.json()
            if result.get('status') == 'success':
                data = result.get('data', {})
                print(f"✅ Đã đồng bộ hàng loạt: {data.get('success')} thành công, {data.get('failed')} failed")
                return True
            else:
                print(f"⚠️  Odoo batch sync warning: {result.get('message')}")
                return False
        else:
            print(f"❌ Odoo batch sync failed: HTTP {response.status_code}")
            return False
            
    except Exception as e:
        print(f"⚠️  Odoo batch sync error: {e}")
        return False

# =====================================================
# HÀM TIỆN ÍCH
# =====================================================

def init_directories():
    """Tạo thư mục và file nếu chưa có"""
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(PHOTOS_DIR, exist_ok=True)
    
    # Tạo file employees.csv nếu chưa có
    if not os.path.exists(EMPLOYEES_CSV):
        df = pd.DataFrame(columns=['employee_id', 'name', 'photo_path', 'created_at'])
        df.to_csv(EMPLOYEES_CSV, index=False)
        print(f"✅ Đã tạo file: {EMPLOYEES_CSV}")
    
    # Tạo file attendance.csv nếu chưa có
    if not os.path.exists(ATTENDANCE_CSV):
        df = pd.DataFrame(columns=['attendance_id', 'employee_id', 'timestamp', 'type', 'is_auto', 'is_deleted'])
        df.to_csv(ATTENDANCE_CSV, index=False)
        print(f"✅ Đã tạo file: {ATTENDANCE_CSV}")
    
    # Tạo file encodings nếu chưa có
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
        print(f"✅ Đã load {len(registered_faces)} nhân viên từ {ENCODINGS_FILE}")
    except Exception as e:
        print(f"❌ Lỗi load encodings: {e}")
        registered_faces = {}

def save_face_encodings():
    """Lưu face encodings vào file pickle"""
    try:
        with open(ENCODINGS_FILE, 'wb') as f:
            pickle.dump(registered_faces, f)
        print(f"✅ Đã lưu {len(registered_faces)} face encodings")
    except Exception as e:
        print(f"❌ Lỗi lưu encodings: {e}")

def get_employees_df():
    """Đọc danh sách nhân viên từ CSV"""
    try:
        return pd.read_csv(EMPLOYEES_CSV)
    except Exception as e:
        print(f"❌ Lỗi đọc employees.csv: {e}")
        return pd.DataFrame(columns=['employee_id', 'name', 'photo_path', 'created_at'])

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
        # Nếu chưa có cột is_deleted thì thêm vào
        if 'is_deleted' not in df.columns:
            df['is_deleted'] = False
        return df
    except Exception as e:
        print(f"❌ Lỗi đọc attendance.csv: {e}")
        return pd.DataFrame(columns=['attendance_id', 'employee_id', 'timestamp', 'type', 'is_auto', 'is_deleted'])

def save_attendance_record(name, is_auto):
    """Lưu bản ghi chấm công vào CSV - CÓ SYNC ODOO"""
    try:
        # 1. Lấy employee_id từ name
        emp_df = get_employees_df()
        employee = emp_df[emp_df['name'] == name]
        if employee.empty:
            print(f"❌ Không tìm thấy nhân viên: {name}")
            return False
        employee_id = employee.iloc[0]['employee_id']
        
        # 2. Tạo attendance_id mới
        att_df = get_attendance_df()
        if att_df.empty:
            attendance_id = 1
        else:
            attendance_id = att_df['attendance_id'].max() + 1
        
        # 3. Lưu record với type = 'presence'
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        new_record = pd.DataFrame([{
            'attendance_id': attendance_id,
            'employee_id': employee_id,
            'timestamp': timestamp,
            'type': 'presence',
            'is_auto': is_auto,
            'is_deleted': False
        }])
        df = pd.concat([att_df, new_record], ignore_index=True)
        df.to_csv(ATTENDANCE_CSV, index=False)
        
        # 4. ĐỒNG BỘ LÊN ODOO
        sync_attendance_to_odoo(
            attendance_id=attendance_id,
            employee_id=employee_id,
            timestamp=timestamp,
            att_type='presence',
            is_auto=is_auto,
            is_deleted=False
        )
        
        print(f"✅ Đã lưu presence: {name} (ID: {employee_id})")
        return True
    except Exception as e:
        print(f"❌ Lỗi lưu attendance: {e}")
        return False

def process_daily_attendance():
    """
    Cronjob chạy vào 00h30 mỗi ngày - CÓ SYNC ODOO
    Xử lý attendance của ngày hôm qua và đồng bộ lên Odoo
    """
    try:
        print("\n" + "="*60)
        print(f"🕐 [{datetime.now()}] Bắt đầu xử lý chấm công cuối ngày...")
        
        df = get_attendance_df()
        
        if df.empty:
            print("❌ Không có dữ liệu chấm công để xử lý")
            return
        
        # Lấy ngày hôm qua
        yesterday = (datetime.now() - timedelta(days=1)).date()
        
        # Lọc records của ngày hôm qua và chưa bị xóa
        df['date'] = df['timestamp'].dt.date
        yesterday_records = df[(df['date'] == yesterday) & (df['is_deleted'] == False)]
        
        if yesterday_records.empty:
            print(f"❌ Không có records nào cho ngày {yesterday}")
            return
        
        # Group by employee_id
        processed_count = 0
        for employee_id, group in yesterday_records.groupby('employee_id'):
            # Sắp xếp theo thời gian
            group = group.sort_values('timestamp')
            
            if len(group) == 1:
                # Chỉ có 1 record → Check-in (không có checkout)
                df.loc[group.index[0], 'type'] = 'checkin'
                print(f"  ⚠️  Nhân viên ID {employee_id}: Chỉ có check-in, không có checkout")
            else:
                # Có nhiều records
                # Record đầu tiên → Check-in
                df.loc[group.index[0], 'type'] = 'checkin'
                
                # Record cuối cùng → Check-out
                df.loc[group.index[-1], 'type'] = 'checkout'
                
                # Các records ở giữa → Đánh dấu xóa
                middle_indices = group.index[1:-1]
                df.loc[middle_indices, 'is_deleted'] = True
                
                print(f"  ✅ Nhân viên ID {employee_id}: Check-in + Check-out + xóa {len(middle_indices)} records trung gian")
            
            processed_count += 1
        
        # Lưu lại file
        df.to_csv(ATTENDANCE_CSV, index=False)
        print(f"✅ Đã xử lý xong {processed_count} nhân viên cho ngày {yesterday}")
        
        # ĐỒNG BỘ HÀNG LOẠT LÊN ODOO
        print("\n📤 Bắt đầu đồng bộ lên Odoo...")
        sync_batch_attendance_to_odoo()
        
        print("="*60 + "\n")
        
    except Exception as e:
        print(f"❌ Lỗi khi xử lý daily attendance: {e}")

# =====================================================
# API ENDPOINTS
# =====================================================

@app.after_request
def after_request(response):
    gc.collect()
    return response

@app.route('/api/health', methods=['GET'])
def health_check():
    """Kiểm tra API hoạt động"""
    return jsonify({
        'status': 'ok',
        'mode': 'offline',
        'registered_employees': len(registered_faces),
        'odoo_sync_enabled': SYNC_TO_ODOO
    })

@app.route('/api/detect', methods=['POST'])
def detect_face():
    """Phát hiện khuôn mặt trong ảnh"""
    try:
        data = request.json
        image_base64 = data.get('image')
        
        if not image_base64:
            return jsonify({'error': 'Thiếu ảnh'}), 400
        
        image = base64_to_image(image_base64)
        face_locations = face_recognition.face_locations(image)
        
        return jsonify({
            'faces_detected': len(face_locations),
            'locations': face_locations
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/recognize', methods=['POST'])
def recognize_face():
    """Nhận diện khuôn mặt"""
    try:
        data = request.json
        image_base64 = data.get('image')
        threshold = data.get('threshold', 0.6)
        
        if not image_base64:
            return jsonify({'error': 'Thiếu ảnh'}), 400
        
        image = base64_to_image(image_base64)
        face_locations = face_recognition.face_locations(image)
        
        if len(face_locations) == 0:
            return jsonify({'name': None, 'message': 'Không phát hiện khuôn mặt'})
        
        face_encodings = face_recognition.face_encodings(image, face_locations)
        
        if len(face_encodings) == 0:
            return jsonify({'name': None, 'message': 'Không thể mã hóa khuôn mặt'})
        
        face_encoding = face_encodings[0]
        best_match = None
        min_distance = threshold
        
        for name, known_encoding in registered_faces.items():
            distance = face_recognition.face_distance([known_encoding], face_encoding)[0]
            if distance < min_distance:
                min_distance = distance
                best_match = name
        
        if best_match:
            confidence = 1 - min_distance
            return jsonify({
                'name': best_match,
                'confidence': round(confidence, 3),
                'distance': round(min_distance, 3),
                'location': face_locations[0]
            })
        else:
            return jsonify({
                'name': None,
                'message': 'Không nhận diện được',
                'min_distance': round(min_distance, 3)
            })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/register', methods=['POST'])
def register_face():
    """Đăng ký khuôn mặt mới - CÓ SYNC ODOO"""
    try:
        data = request.json
        name = data.get('name')
        image_base64 = data.get('image')
        
        if not name or not image_base64:
            return jsonify({'error': 'Thiếu tên hoặc ảnh'}), 400
        
        # Kiểm tra tên đã tồn tại chưa
        df = get_employees_df()
        if name in df['name'].values:
            return jsonify({'error': f'Nhân viên {name} đã tồn tại'}), 400
        
        image = base64_to_image(image_base64)
        face_locations = face_recognition.face_locations(image)
        
        if len(face_locations) == 0:
            return jsonify({'error': 'Không phát hiện khuôn mặt trong ảnh'}), 400
        
        if len(face_locations) > 1:
            return jsonify({'error': 'Phát hiện nhiều hơn 1 khuôn mặt. Vui lòng chỉ có 1 người trong ảnh'}), 400
        
        face_encodings = face_recognition.face_encodings(image, face_locations)
        
        if len(face_encodings) == 0:
            return jsonify({'error': 'Không thể mã hóa khuôn mặt'}), 400
        
        face_encoding = face_encodings[0]
        
        # Lưu ảnh vào thư mục photos
        photo_filename = f"{name.replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        photo_path = os.path.join(PHOTOS_DIR, photo_filename)
        
        # Chuyển base64 về ảnh và lưu
        if ',' in image_base64:
            image_base64 = image_base64.split(',')[1]
        image_data = base64.b64decode(image_base64)
        with open(photo_path, 'wb') as f:
            f.write(image_data)
        
        # Tạo employee_id mới
        if df.empty:
            employee_id = 1
        else:
            employee_id = df['employee_id'].max() + 1
        
        # Lưu vào CSV
        created_at = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        new_employee = pd.DataFrame([{
            'employee_id': employee_id,
            'name': name,
            'photo_path': photo_path,
            'created_at': created_at
        }])
        df = pd.concat([df, new_employee], ignore_index=True)
        save_employees_df(df)
        
        # Lưu face encoding vào memory và file
        registered_faces[name] = face_encoding
        save_face_encodings()
        
        # ĐỒNG BỘ LÊN ODOO
        sync_employee_to_odoo(
            employee_id=employee_id,
            name=name,
            photo_path=photo_path,
            created_at=created_at
        )
        
        return jsonify({
            'success': True,
            'message': f'Đã đăng ký thành công: {name}',
            'employee_id': int(employee_id),
            'total_employees': len(registered_faces)
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/employees', methods=['GET'])
def get_employees():
    """Lấy danh sách nhân viên"""
    df = get_employees_df()
    return jsonify({
        'employees': df['name'].tolist(),
        'total': len(df)
    })

@app.route('/api/employees/<name>', methods=['DELETE'])
def delete_employee(name):
    """Xóa nhân viên"""
    try:
        df = get_employees_df()
        
        if name not in df['name'].values:
            return jsonify({'error': 'Nhân viên không tồn tại'}), 404
        
        # Xóa ảnh (nếu có)
        employee_row = df[df['name'] == name].iloc[0]
        photo_path = employee_row.get('photo_path', '')
        if photo_path and os.path.exists(photo_path):
            os.remove(photo_path)
            print(f"✅ Đã xóa ảnh: {photo_path}")
        
        # Xóa khỏi CSV
        df = df[df['name'] != name]
        save_employees_df(df)
        
        # Xóa khỏi memory và file encodings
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
    """Chấm công - Lưu presence record mỗi 5 giây"""
    try:
        data = request.json
        name = data.get('name')
        is_auto = data.get('is_auto', False)
        cooldown_seconds = 5
        
        if not name:
            return jsonify({'error': 'Thiếu tên nhân viên'}), 400
        
        # 1. Lấy employee_id từ name
        emp_df = get_employees_df()
        employee = emp_df[emp_df['name'] == name]
        if employee.empty:
            return jsonify({'error': 'Nhân viên không tồn tại'}), 404
        employee_id = employee.iloc[0]['employee_id']
        
        # 2. Kiểm tra cooldown 5 giây
        df = get_attendance_df()
        
        if not df.empty:
            # Lọc records của nhân viên này trong ngày hôm nay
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
        
        # Lưu bản ghi presence (có sync Odoo bên trong)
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
    """Lấy lịch sử chấm công hôm nay (chỉ hiển thị checkin/checkout)"""
    try:
        df = get_attendance_df()
        today = datetime.now().date()
        
        if not df.empty:
            df['date'] = df['timestamp'].dt.date
            # Lọc: ngày hôm nay, chưa bị xóa, và type là checkin/checkout
            today_records = df[(df['date'] == today) & 
                              (df['is_deleted'] == False) & 
                              (df['type'].isin(['checkin', 'checkout']))]
            
            # Lấy thông tin nhân viên
            emp_df = get_employees_df()
            
            records = []
            for _, row in today_records.iterrows():
                # Lấy name từ employee_id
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
        
        # Lọc records chưa bị xóa
        att_df_active = att_df[att_df['is_deleted'] == False] if not att_df.empty else att_df
        total_records = len(att_df_active)
        
        # Đếm số người đã có check-in hôm nay
        today_attendance = 0
        if not att_df_active.empty:
            today = datetime.now().date()
            att_df_active['date'] = att_df_active['timestamp'].dt.date
            today_records = att_df_active[(att_df_active['date'] == today) & 
                                          (att_df_active['type'] == 'checkin')]
            today_attendance = today_records['employee_id'].nunique()
        
        return jsonify({
            'total_employees': total_employees,
            'today_attendance': today_attendance,
            'total_records': total_records
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/reload', methods=['POST'])
def reload_faces():
    """Tải lại face encodings từ file"""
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
    """API để chạy process_daily_attendance thủ công (để test)"""
    try:
        process_daily_attendance()
        return jsonify({
            'success': True,
            'message': 'Đã xử lý xong attendance cuối ngày'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# =====================================================
# API ENDPOINTS MỚI: ĐỒNG BỘ THỦ CÔNG
# =====================================================

@app.route('/api/sync/employees', methods=['POST'])
def sync_all_employees():
    """Đồng bộ tất cả nhân viên lên Odoo (thủ công)"""
    try:
        df = get_employees_df()
        
        if df.empty:
            return jsonify({'message': 'Không có nhân viên để đồng bộ'}), 200
        
        success_count = 0
        failed_count = 0
        
        for _, row in df.iterrows():
            result = sync_employee_to_odoo(
                employee_id=row['employee_id'],
                name=row['name'],
                photo_path=row['photo_path'],
                created_at=row['created_at']
            )
            
            if result:
                success_count += 1
            else:
                failed_count += 1
        
        return jsonify({
            'success': True,
            'message': f'Đã đồng bộ {success_count} nhân viên, {failed_count} failed',
            'total': len(df),
            'synced': success_count,
            'failed': failed_count
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/sync/attendance', methods=['POST'])
def sync_all_attendance():
    """Đồng bộ tất cả chấm công lên Odoo (thủ công)"""
    try:
        df = get_attendance_df()
        
        if df.empty:
            return jsonify({'message': 'Không có chấm công để đồng bộ'}), 200
        
        # Lấy ngày cần sync (mặc định: hôm nay + hôm qua)
        data = request.json or {}
        days = data.get('days', 2)  # Số ngày gần đây cần sync
        
        today = datetime.now().date()
        from_date = today - timedelta(days=days-1)
        
        df['date'] = df['timestamp'].dt.date
        recent_records = df[df['date'] >= from_date]
        
        if recent_records.empty:
            return jsonify({'message': f'Không có records nào trong {days} ngày gần đây'}), 200
        
        # Chuyển sang format cho batch sync
        attendances = []
        for _, row in recent_records.iterrows():
            attendances.append({
                "attendance_id": int(row['attendance_id']),
                "employee_id": int(row['employee_id']),
                "timestamp": row['timestamp'].strftime('%Y-%m-%d %H:%M:%S'),
                "type": row['type'],
                "is_auto": bool(row['is_auto']),
                "is_deleted": bool(row['is_deleted'])
            })
        
        # Gửi batch
        url = f"{ODOO_URL}/api/face/attendance/sync_batch"
        payload = {
            "api_key": ODOO_API_KEY,
            "attendances": attendances
        }
        
        headers = {'Content-Type': 'application/json'}
        response = requests.post(url, json=payload, headers=headers, timeout=30)
        
        if response.status_code == 200:
            result = response.json()
            return jsonify({
                'success': True,
                'message': f'Đã đồng bộ attendance',
                'odoo_response': result
            })
        else:
            return jsonify({
                'success': False,
                'error': f'Odoo HTTP {response.status_code}'
            }), 500
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/sync/test', methods=['GET'])
def test_odoo_connection():
    """Test kết nối với Odoo"""
    try:
        url = f"{ODOO_URL}/api/face/health"
        response = requests.get(url, timeout=5)
        
        if response.status_code == 200:
            return jsonify({
                'success': True,
                'message': 'Kết nối Odoo thành công',
                'odoo_response': response.json()
            })
        else:
            return jsonify({
                'success': False,
                'message': f'Odoo HTTP {response.status_code}'
            }), 500
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

# =====================================================
# MAIN
# =====================================================

if __name__ == '__main__':
    print("=" * 60)
    print("🚀 FACE RECOGNITION SYSTEM - OFFLINE MODE + ODOO SYNC")
    print("=" * 60)
    print("📂 Đang khởi tạo thư mục và file...")
    init_directories()
    
    print("📦 Đang load face encodings...")
    load_face_encodings()
    
    # Khởi động scheduler để chạy cronjob
    scheduler = BackgroundScheduler()
    # Chạy vào 00:30 mỗi ngày
    scheduler.add_job(
        func=process_daily_attendance,
        trigger="cron",
        hour=0,
        minute=30,
        id='daily_attendance_processor'
    )
    scheduler.start()
    print("⏰ Đã khởi động cronjob: Xử lý chấm công vào 00:30 mỗi ngày")
    
    # Hiển thị cấu hình Odoo
    print(f"\n🔗 CẤU HÌNH ODOO:")
    print(f"   - URL: {ODOO_URL}")
    print(f"   - Đồng bộ: {'BẬT ✅' if SYNC_TO_ODOO else 'TẮT ❌'}")
    
    print(f"\n✅ Hệ thống sẵn sàng!")
    print(f"📊 Số nhân viên đã đăng ký: {len(registered_faces)}")
    print(f"🌐 Server đang chạy tại: http://localhost:5000")
    print("=" * 60)
    print("\n📌 API ENDPOINTS:")
    print("   - POST /api/register          - Đăng ký nhân viên mới")
    print("   - POST /api/recognize         - Nhận diện khuôn mặt")
    print("   - POST /api/attendance        - Chấm công")
    print("   - GET  /api/attendance/today  - Xem chấm công hôm nay")
    print("   - GET  /api/employees         - Danh sách nhân viên")
    print("   - POST /api/sync/employees    - Đồng bộ nhân viên lên Odoo")
    print("   - POST /api/sync/attendance   - Đồng bộ chấm công lên Odoo")
    print("   - GET  /api/sync/test         - Test kết nối Odoo")
    print("=" * 60 + "\n")
    
    try:
        port = int(os.environ.get('PORT', 5000))
        app.run(host='0.0.0.0', port=port, debug=False)
    except (KeyboardInterrupt, SystemExit):
        scheduler.shutdown()
        print("\n👋 Đã tắt scheduler và server")