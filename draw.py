import pandas as pd
import cv2
import os
import numpy as np

# --- CẤU HÌNH ĐƯỜNG DẪN ---
# Hãy thay đổi đường dẫn dưới đây thành đường dẫn thực tế trên máy của bạn
image_folder = 'public/test/images'       # Thư mục chứa ảnh gốc
output_folder = 'visible/8.669'  # Thư mục để lưu ảnh đã vẽ box
submission_file = 'vin_car_detection/8.69.csv'         # Đường dẫn đến file csv của bạn

# Tạo thư mục đầu ra nếu chưa tồn tại
os.makedirs(output_folder, exist_ok=True)

# Đọc file submission
df = pd.read_csv(submission_file)

print(f"Đang xử lý {len(df)} ảnh...")

count = 0
for index, row in df.iterrows():
    image_id = row['image_id']
    pred_str = row['prediction_string']
    
    # Đường dẫn đầy đủ đến ảnh gốc
    img_path = os.path.join(image_folder, image_id)
    
    # Kiểm tra xem ảnh có tồn tại không
    if not os.path.exists(img_path):
        # Nếu không tìm thấy ảnh, bỏ qua (hoặc in ra cảnh báo nếu muốn)
        continue
        
    # Đọc ảnh
    img = cv2.imread(img_path)
    if img is None:
        print(f"Không thể đọc ảnh: {img_path}")
        continue
    
    # Vẽ box nếu có prediction string (không rỗng và không phải NaN)
    if isinstance(pred_str, str) and len(pred_str.strip()) > 0:
        parts = pred_str.strip().split()
        
        # Dữ liệu dạng: score xmin ymin xmax ymax score ...
        # Lặp qua từng nhóm 5 phần tử
        for i in range(0, len(parts), 5):
            try:
                score = float(parts[i])
                xmin = int(float(parts[i+1]))
                ymin = int(float(parts[i+2]))
                xmax = int(float(parts[i+3]))
                ymax = int(float(parts[i+4]))
                
                # Vẽ hình chữ nhật (màu xanh lá cây, độ dày 2)
                cv2.rectangle(img, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
                
                # Thêm nhãn điểm số (score)
                label = f"{score:.2f}"
                (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                
                # Vẽ nền cho chữ để dễ đọc hơn
                cv2.rectangle(img, (xmin, ymin - 20), (xmin + w, ymin), (0, 255, 0), -1)
                cv2.putText(img, label, (xmin, ymin - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
                
            except IndexError:
                print(f"Lỗi định dạng chuỗi prediction tại ảnh {image_id}")
                break
            except ValueError:
                print(f"Lỗi giá trị số tại ảnh {image_id}")
                break

    # Lưu ảnh vào thư mục đầu ra
    save_path = os.path.join(output_folder, image_id)
    cv2.imwrite(save_path, img)
    count += 1

print(f"Hoàn tất! Đã xử lý và lưu {count} ảnh vào thư mục '{output_folder}'.")