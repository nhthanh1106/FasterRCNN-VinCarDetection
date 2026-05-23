# Advanced Augmentation Configuration for VOC Dataset

"""
Drop-in replacement cho augmentation pipeline trong dataset/voc.py

Improvements:
1. Thêm Geometric augmentation (Rotate, Perspective, GridDropout)
2. Thêm Color augmentation (GaussNoise, MotionBlur)
3. Tuning parameters cho small objects (blurred vehicles)
4. Proper min_visibility setting để tránh tiny boxes
"""

import albumentations as A
from albumentations.pytorch.transforms import ToTensorV2


def get_train_transforms(min_visibility=0.2):
    """
    Advanced augmentation pipeline cho training
    
    Các techniques được thêm:
    - Perspective transform (xe từ góc khác)
    - GaussNoise (robustness với mờ/nhiễu)
    - MotionBlur (xe đang chuyển động)
    - GridDropout (occlusion robustness)
    - Random gamma (exposure variation)
    """
    
    return A.Compose([
        # ========== GEOMETRIC AUGMENTATION ==========
        # Horizontal flip phổ biến với vehicle detection
        A.HorizontalFlip(p=0.5),
        
        # Vertical flip ít phổ biến nhưng giúp model robust
        A.VerticalFlip(p=0.1),
        
        # Rotation (±15 độ) cho xe từ góc khác nhau
        A.Rotate(limit=15, border_mode=1, p=0.3),
        
        # Perspective transform (xe nhìn từ góc cao/thấp)
        A.Perspective(
            scale=(0.05, 0.1),           # 5-10% perspective distortion
            pad_mode=1,
            p=0.3
        ),
        
        # ========== BRIGHTNESS/CONTRAST ==========
        # Tăng robustness với condition sáng yếu/quá sáng
        A.RandomBrightnessContrast(
            brightness_limit=0.25,        # ±25% brightness
            contrast_limit=0.25,          # ±25% contrast
            p=0.4
        ),
        
        # Random gamma (exposure correction)
        A.RandomGamma(
            gamma_limit=(80, 120),
            p=0.3
        ),
        
        # ========== COLOR AUGMENTATION ==========
        A.Hue(hue_shift_limit=20, p=0.3),
        A.Saturation(sat_shift_limit=20, p=0.3),
        
        # ========== NOISE & ARTIFACTS ==========
        # Gaussian noise (simulate camera sensor noise)
        A.GaussNoise(var_limit=(5, 10), p=0.2),
        
        # Motion blur (cars in motion, thường trong dataset)
        A.MotionBlur(blur_limit=3, p=0.2),
        
        # ISO noise (high-ISO effect)
        A.ISONoise(p=0.1),
        
        # ========== OCCLUSION & DROPOUT ==========
        # Grid dropout (random masking, helps with partial occlusion)
        A.GridDropout(
            ratio=0.3,                    # 30% của grid bị mask
            unit_size_range=(4, 8),       # 4-8 pixel blocks
            p=0.2
        ),
        
        # Coarse dropout (random holes)
        A.CoarseDropout(
            max_holes=8,
            max_height=30,
            max_width=30,
            p=0.2
        ),
        
        # ========== NORMALIZATION ==========
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            p=1.0
        ),
        
        A.pytorch.ToTensorV2(p=1.0)
        
    ], bbox_params=A.BboxParams(
        format='pascal_voc',
        label_fields=['class_labels'],
        min_visibility=min_visibility,   # Keep bbox nếu ít nhất 20% visible
        check_each_transform=False
    ))


def get_val_transforms():
    """
    Minimal augmentation cho validation (chỉ normalize + tensor)
    """
    return A.Compose([
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        A.pytorch.ToTensorV2()
    ], bbox_params=A.BboxParams(
        format='pascal_voc',
        label_fields=['class_labels']
    ))


# ============ USAGE IN dataset/voc.py ============
"""
Thay augmentation trong VOCDataset.__init__():

# BEFORE:
self.transforms = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(...),
    ...
])

# AFTER:
import augmentation_advanced
self.transforms = augmentation_advanced.get_train_transforms(min_visibility=0.2)

# Và cho test/validation:
self.test_transforms = augmentation_advanced.get_val_transforms()
"""


# ============ EXPLANATION =============
"""
Tại sao các techniques này giúp cho vehicle detection?

1. **MotionBlur**: Xe trong thế giới thực thường blur do chuyển động
   → Model học cách detect blurred vehicles

2. **GaussNoise**: Camera noise, sensor imperfection
   → Robust với low-quality images

3. **Perspective**: Xe nhìn từ góc thấp/cao khác nhau
   → Nhiều perspectives trong thực tế

4. **GridDropout**: Bộ phận xe bị occlusion (một phần bị che)
   → Model học detect partial vehicles

5. **Brightness/Gamma**: Điều kiện ánh sáng khác nhau (buổi sáng, buổi tối)
   → Robust với lighting conditions

6. **Rotate**: Xe từ góc xoay khác nhau
   → Giúp với rotated/tilted vehicles

7. **Hue/Saturation**: Màu xe khác nhau
   → Model không phụ thuộc vào màu cụ thể

Expected improvement: +1-2% mAP từ advanced augmentation
"""
