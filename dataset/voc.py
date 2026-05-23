import glob
import os
import random
import pandas as pd
import numpy as np
from PIL import Image
import cv2

import torch
import torchvision
from tqdm import tqdm
from torch.utils.data.dataset import Dataset
import albumentations as A
from albumentations.pytorch.transforms import ToTensorV2

def custom_collate_fn(batch):
    images = []
    targets = []
    filenames = []
    
    for im, target, fname in batch:
        images.append(im)
        targets.append(target)
        filenames.append(fname)
    
    images = torch.stack(images, dim=0)
    return images, targets, filenames

def load_images_and_anns(im_dir, ann_file, negative_ratio=0.5):
    im_infos = []
    processed_ids = set()

    # 1. LOAD ẢNH CÓ XE
    print(f"Loading annotations from {ann_file}...")
    df = pd.read_csv(ann_file)
    grouped = df.groupby('image_id')

    for img_id, group in tqdm(grouped, desc='Loading annotated images'):
        im_info = {}
        im_info['img_id'] = img_id
        im_info['filename'] = os.path.join(im_dir, img_id)

        if not os.path.exists(im_info['filename']):
            continue
        
        # Đọc ảnh để lấy size (dùng PIL cho nhẹ lúc init)
        try:
            im = Image.open(im_info['filename'])
            width, height = im.size
            im_info['width'] = width
            im_info['height'] = height
        except Exception as e:
            print(f'Error loading image {img_id}: {e}')
            continue

        im_info['detections'] = []
        for _, row in group.iterrows():
            detection = {}
            # Đảm bảo format đúng x1, y1, x2, y2
            detection['bbox'] = [row['x_min'], row['y_min'], row['x_max'], row['y_max']] 
            detection['label'] = 1 
            im_info['detections'].append(detection)
        
        im_infos.append(im_info)
        processed_ids.add(img_id)

    # 2. LOAD ẢNH NỀN (NEGATIVE SAMPLES) - CHỈ LẤY MỘT PHẦN
    print("Scanning for background images (Negative Samples)...")
    all_images = glob.glob(os.path.join(im_dir, '*.jpg'))
    
    # Lọc ra background images
    background_images = [img for img in all_images if os.path.basename(img) not in processed_ids]
    
    # Shuffle và chỉ lấy một phần (default 50%)
    random.shuffle(background_images)
    selected_negatives = background_images[:int(len(background_images) * negative_ratio)]
    
    negative_count = 0
    for img_path in tqdm(selected_negatives, desc='Loading background images'):
        img_id = os.path.basename(img_path)
        im_info = {}
        im_info['img_id'] = img_id
        im_info['filename'] = img_path
        try:
            im = Image.open(img_path)
            width, height = im.size
            im_info['width'] = width
            im_info['height'] = height
        except:
            continue
        im_info['detections'] = [] 
        im_infos.append(im_info)
        negative_count += 1

    print(f"Done! Loaded {len(processed_ids)} annotated images and {negative_count} background images.")
    return im_infos

class VOCDataset(Dataset):
    def __init__(self, split, im_dir, ann_dir, negative_ratio=0.5):
        self.split = split
        self.images_info = load_images_and_anns(im_dir, ann_dir, negative_ratio)
        self.idx2label = {0: 'background', 1: 'vin_car'}
        
        # === ADVANCED AUGMENTATION PIPELINE ===
        # Optimized for small/blurry vehicle detection (Kaggle competition)
        if self.split == 'train':
            self.transforms = A.Compose([
                # ========== GEOMETRIC AUGMENTATION ==========
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.1),
                A.Rotate(limit=15, border_mode=1, p=0.3),
                A.Perspective(scale=(0.05, 0.1), p=0.3),
                
                # ========== BRIGHTNESS/CONTRAST ==========
                A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.4),
                A.RandomGamma(gamma_limit=(80, 120), p=0.3),
                
                # ========== COLOR AUGMENTATION ==========
                A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=20, val_shift_limit=0, p=0.3),
                
                # ========== NOISE & ARTIFACTS ==========
                A.GaussNoise(var_limit=(5, 10), p=0.2),
                A.MotionBlur(blur_limit=3, p=0.2),      # Car motion blur
                A.ISONoise(p=0.1),
                
                # ========== OCCLUSION & DROPOUT ==========
                A.GridDropout(ratio=0.3, unit_size_range=(4, 8), p=0.2),
                A.CoarseDropout(max_holes=8, max_height=30, max_width=30, p=0.2),
                
                # ========== RESIZE ==========
                A.SmallestMaxSize(max_size=1024, p=1.0),
                A.RandomCrop(width=768, height=768, p=0.3),
                A.Resize(1024, 1024),
                
                # ========== NORMALIZATION ==========
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(p=1.0)
            ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels'], 
                                       min_visibility=0.2, check_each_transform=False))
        else:
            self.transforms = A.Compose([
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                A.pytorch.ToTensorV2(p=1.0)
            ], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels']))

    def __len__(self):
        return len(self.images_info)

    def __getitem__(self, index):
        im_info = self.images_info[index]
        
        # Dùng OpenCV hoặc convert PIL sang Numpy cho Albumentations
        image = cv2.imread(im_info['filename'])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        boxes = []
        labels = []
        for det in im_info['detections']:
            boxes.append(det['bbox'])
            labels.append(det['label'])
            
        # Xử lý Augmentation
        if len(boxes) > 0:
            transformed = self.transforms(image=image, bboxes=boxes, labels=labels)
            im_tensor = transformed['image'] / 255.0 # Normalize 0-1
            target_boxes = torch.as_tensor(transformed['bboxes'], dtype=torch.float32)
            target_labels = torch.as_tensor(transformed['labels'], dtype=torch.int64)
            
            # Ensure shape (n, 4) khi empty hoặc shape lỗi
            if len(target_boxes) == 0:
                target_boxes = torch.zeros((0, 4), dtype=torch.float32)
                target_labels = torch.zeros((0,), dtype=torch.int64)
            elif target_boxes.dim() == 1:
                target_boxes = target_boxes.reshape(-1, 4)
        else:
            # Xử lý riêng cho ảnh Negative (không có box)
            # Augment ảnh mà không cần bbox params
            if self.split == 'train':
                image_aug = A.Compose([
                    # ========== GEOMETRIC ==========
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.1),
                    A.Rotate(limit=15, border_mode=1, p=0.3),
                    A.Perspective(scale=(0.05, 0.1), p=0.3),
                    
                    # ========== COLOR ==========
                    A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.4),
                    A.RandomGamma(gamma_limit=(80, 120), p=0.3),
                    A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=20, val_shift_limit=0, p=0.3),
                    
                    # ========== NOISE ==========
                    A.GaussNoise(var_limit=(5, 10), p=0.2),
                    A.MotionBlur(blur_limit=3, p=0.2),
                    A.ISONoise(p=0.1),
                    
                    # ========== OCCLUSION ==========
                    A.GridDropout(ratio=0.3, unit_size_range=(4, 8), p=0.2),
                    A.CoarseDropout(max_holes=8, max_height=30, max_width=30, p=0.2),
                    
                    # ========== RESIZE ==========
                    A.SmallestMaxSize(max_size=1024, p=1.0),
                    A.RandomCrop(width=768, height=768, p=0.3),
                    A.Resize(1024, 1024),
                    
                    # ========== NORMALIZE ==========
                    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ])(image=image)['image']
            else:
                image_aug = A.Compose([
                    A.SmallestMaxSize(max_size=1024, p=1.0),
                    A.Resize(1024, 1024),
                    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ])(image=image)['image']
            
            # Chuyển về tensor
            im_tensor = torch.from_numpy(image_aug.astype(np.float32).transpose(2, 0, 1)) / 255.0
            target_boxes = torch.zeros((0, 4), dtype=torch.float32)
            target_labels = torch.zeros((0,), dtype=torch.int64)

        targets = {}
        targets['boxes'] = target_boxes
        targets['labels'] = target_labels
        
        return im_tensor, targets, im_info['filename']