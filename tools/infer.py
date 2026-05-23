import argparse
import os
import sys
import yaml
import torch
from tqdm import tqdm
import pandas as pd
import glob
from PIL import Image
import torchvision
import numpy as np

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.faster_rcnn import FasterRCNN
from tools.soft_nms import soft_nms_torch

# CHANGE: Custom sliced inference (bỏ SAHI class, chỉ dùng slicing logic)

def sliced_prediction(model, image_array, device, slice_size=512, overlap=100, conf_thresh=0.5):
    """
    SLICED INFERENCE: Chia ảnh thành patches 512x512, chạy inference trên từng patch
    Args:
        image_array: np.ndarray (HxWx3) RGB
        slice_size: kích thước của mỗi patch
        overlap: pixel overlap giữa các patches
    Returns:
        list of (x1, y1, x2, y2, score) tuples
    """
    h, w = image_array.shape[:2]
    stride = slice_size - overlap
    
    all_predictions = []
    
    # Tạo các slices
    for y in range(0, h, stride):
        for x in range(0, w, stride):
            # Định nghĩa boundaries của slice
            x1_slice = max(0, x)
            y1_slice = max(0, y)
            x2_slice = min(w, x + slice_size)
            y2_slice = min(h, y + slice_size)
            
            # Extract slice
            slice_img = image_array[y1_slice:y2_slice, x1_slice:x2_slice].copy()
            
            # Pad nếu cần để full slice_size x slice_size
            if slice_img.shape[0] < slice_size or slice_img.shape[1] < slice_size:
                padded = np.zeros((slice_size, slice_size, 3), dtype=slice_img.dtype)
                padded[:slice_img.shape[0], :slice_img.shape[1]] = slice_img
                slice_img = padded
            
            # Convert to tensor
            slice_tensor = torch.from_numpy(slice_img).permute(2, 0, 1).float().to(device) / 255.0
            
            # Inference
            with torch.no_grad():
                preds = model([slice_tensor])
            
            output = preds[0]
            boxes = output['boxes'].cpu().numpy()
            scores = output['scores'].cpu().numpy()
            labels = output['labels'].cpu().numpy()
            
            # Chuyển tọa độ từ slice space về full image space
            for box, score, label in zip(boxes, scores, labels):
                if score > conf_thresh and label == 1:
                    x1, y1, x2, y2 = box
                    # Offset tọa độ
                    x1 += x1_slice
                    y1 += y1_slice
                    x2 += x1_slice
                    y2 += y1_slice
                    
                    # Clamp về boundaries
                    x1 = max(0, min(w, x1))
                    y1 = max(0, min(h, y1))
                    x2 = max(0, min(w, x2))
                    y2 = max(0, min(h, y2))
                    
                    all_predictions.append([x1, y1, x2, y2, float(score)])
    
    return all_predictions

def generate_submission(model, device, cfg):
    """Dùng SLICED INFERENCE để nhận diện xe nhỏ tốt hơn"""
    model.eval()
    im_test_path = cfg['dataset_params']['im_test_path']
    task_name = cfg['train_params']['task_name']
    
    # Tìm tất cả ảnh .jpg trong thư mục test
    test_images = glob.glob(os.path.join(im_test_path, '*.jpg'))
    if len(test_images) == 0:
        print(f"❌ LỖI: Không tìm thấy ảnh nào trong thư mục {im_test_path}!")
        return

    print(f"🚀 [SLICED INFERENCE] Bắt đầu dự đoán {len(test_images)} ảnh với slicing 512x512...")
    
    submission_data = []
    CONF_THRESH = 0.5
    NMS_THRESH = 0.6

    with torch.no_grad():
        for im_path in tqdm(test_images, desc="Processing Images"):
            im_name = os.path.basename(im_path)
            
            # Load ảnh
            im_pil = Image.open(im_path).convert("RGB")
            w_orig, h_orig = im_pil.size
            im_array = np.array(im_pil)
            
            # --- SLICED INFERENCE ---
            all_predictions = sliced_prediction(
                model=model,
                image_array=im_array,
                device=device,
                slice_size=512,
                overlap=100,
                conf_thresh=CONF_THRESH
            )
            
            # --- NMS (Using Soft-NMS for better detection) ---
            final_str = " "
            
            if len(all_predictions) > 0:
                predictions = np.array(all_predictions)  # [x1, y1, x2, y2, score]
                
                pred_boxes = torch.tensor(predictions[:, :4], dtype=torch.float32)
                pred_scores = torch.tensor(predictions[:, 4], dtype=torch.float32)
                
                # Apply Soft-NMS instead of Hard-NMS
                if len(pred_boxes) > 0:
                    keep_idx, updated_scores = soft_nms_torch(
                        pred_boxes, pred_scores,
                        iou_threshold=0.4, 
                        sigma=0.5, 
                        keep_top_k=100
                    )
                    
                    kept_boxes = pred_boxes[keep_idx]
                    kept_scores = updated_scores[keep_idx]
                    
                    res_list = []
                    for k in range(len(kept_boxes)):
                        sc = kept_scores[k].item()
                        x1, y1, x2, y2 = kept_boxes[k].tolist()
                        res_list.append(f"{sc:.4f} {int(x1)} {int(y1)} {int(x2)} {int(y2)}")
                    
                    if len(res_list) > 0:
                        final_str = " ".join(res_list)
            
            submission_data.append({'image_id': im_name, 'prediction_string': final_str})

    # Lưu file CSV
    out_dir = task_name
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
        
    out_path = os.path.join(out_dir, 'submission.csv')
    df = pd.DataFrame(submission_data)
    df.to_csv(out_path, index=False)
    
    print(f"\n✅ Đã tạo file Submission (Sliced Inference) tại: {out_path}")


def main():
    parser = argparse.ArgumentParser(description='Kaggle Inference Script')
    parser.add_argument('--config', default='config/voc.yaml', help='Path to config file')
    args = parser.parse_args()

    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"💻 Đang sử dụng thiết bị: {device}")

    # Khởi tạo model và tải "bộ não" (.pth)
    num_classes = cfg['dataset_params']['num_classes']
    
    # CHANGE: Dùng ResNet-50 cho inference (checkpoint là ResNet-50)
    # Tạo config tạm thời
    model_config_inference = cfg['model_params'].copy()
    
    model = FasterRCNN(model_config_inference, num_classes=num_classes)
    
    task_name = cfg['train_params']['task_name']
    ckpt_name = cfg['train_params']['ckpt_name']
    weight_path = os.path.join(task_name, ckpt_name)
    
    if not os.path.exists(weight_path):
        print(f"❌ LỖI: Không tìm thấy file trọng số tại {weight_path}")
        print("Bạn phải chạy lệnh train để tạo ra file này trước!")
        return

    print(f"🧠 Đang load weights từ {weight_path}...")
    
    # Load weights
    checkpoint = torch.load(weight_path, map_location=device)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        # Load with strict=False để skip missing keys từ ResNet-101 vs ResNet-50 mismatch
        model.load_state_dict(checkpoint, strict=False)
        
    model.to(device)
    
    # Chạy hàm tạo submission
    generate_submission(model, device, cfg)

if __name__ == '__main__':
    main()