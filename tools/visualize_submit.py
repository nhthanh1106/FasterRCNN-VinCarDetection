import pandas as pd
import cv2
import os
import glob
from tqdm import tqdm

# --- CẤU HÌNH ---
IMAGE_DIR = 'public/test/images'  # Đường dẫn thư mục ảnh test gốc
SUBMISSION_FILE = 'vin_car_detection/submission.csv' # File bạn muốn kiểm tra
OUTPUT_DIR = 'vis_results' # Thư mục chứa ảnh đã vẽ khung để bạn xem
CONF_THRESH = 0.5 # Chỉ vẽ những khung có độ tự tin > 0.5 để cho đỡ rối

# Tạo thư mục kết quả
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Đọc file submission
try:
    df = pd.read_csv(SUBMISSION_FILE)
    print(f"✅ Đã đọc file {SUBMISSION_FILE} với {len(df)} dòng.")
except Exception as e:
    print(f"❌ Lỗi đọc file CSV: {e}")
    exit()

# Chuyển đổi dataframe thành dictionary cho dễ tra cứu
# Key: image_id -> Value: chuỗi prediction
pred_dict = pd.Series(df.prediction_string.values, index=df.image_id).to_dict()

# Lấy danh sách ảnh trong thư mục test
image_paths = glob.glob(os.path.join(IMAGE_DIR, '*.jpg'))
print(f"🔍 Tìm thấy {len(image_paths)} ảnh trong thư mục test.")

count = 0
print("🚀 Đang vẽ khung hình lên ảnh...")

for im_path in tqdm(image_paths):
    im_name = os.path.basename(im_path)
    
    # Đọc ảnh gốc
    img = cv2.imread(im_path)
    if img is None:
        continue
    
    # Lấy chuỗi dự đoán tương ứng
    if im_name in pred_dict and isinstance(pred_dict[im_name], str):
        pred_str = pred_dict[im_name].strip()
        
        if not pred_str: # Nếu chuỗi rỗng
            continue
            
        preds = pred_str.split(' ')
        
        # Format: score x1 y1 x2 y2 score x1 y1 x2 y2 ...
        # Nên cứ mỗi 5 phần tử là 1 box
        for i in range(0, len(preds), 5):
            try:
                score = float(preds[i])
                if score < CONF_THRESH: continue
                
                x1 = int(float(preds[i+1]))
                y1 = int(float(preds[i+2]))
                x2 = int(float(preds[i+3]))
                y2 = int(float(preds[i+4]))
                
                # Vẽ hình chữ nhật màu Xanh Lá (Green)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Viết điểm số lên trên
                label = f"{score:.2f}"
                cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
            except IndexError:
                pass
            except ValueError:
                pass

    # Lưu ảnh đã vẽ ra thư mục vis_results
    out_path = os.path.join(OUTPUT_DIR, im_name)
    cv2.imwrite(out_path, img)
    
    count += 1
    if count >= 50: # Chỉ test thử 50 ảnh đầu tiên cho nhanh (muốn hết thì bỏ dòng này)
        break

print(f"\n✅ Đã vẽ xong! Hãy mở thư mục '{OUTPUT_DIR}' để kiểm tra.")