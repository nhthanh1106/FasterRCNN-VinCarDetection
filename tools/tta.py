"""
Test-Time Augmentation (TTA) module
Áp dụng augmentation trên test images để cải thiện detection độ chính xác

Techniques:
- Multi-scale testing (0.8x, 1.0x, 1.2x)
- Horizontal flip
- Rotation (±15 degrees)
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2


def apply_multi_scale_tta(model, image_tensor, device, scales=[0.8, 1.0, 1.2], 
                          flip=True, roi_pool_size=7):
    """
    Multi-scale Test-Time Augmentation
    
    Args:
        model: FasterRCNN model
        image_tensor: torch.Tensor (C, H, W) trong range [0, 1]
        device: torch.device
        scales: list of scale factors to test
        flip: whether to apply horizontal flip
    
    Returns:
        boxes: (N, 4) filtered boxes
        scores: (N,) filtered scores
        labels: (N,) class labels
    """
    model.eval()
    
    all_boxes = []
    all_scores = []
    all_labels = []
    
    h_orig, w_orig = image_tensor.shape[1], image_tensor.shape[2]
    
    with torch.no_grad():
        # Original image predictions
        preds = model([image_tensor.to(device)])
        pred = preds[0]
        all_boxes.append(pred['boxes'].cpu())
        all_scores.append(pred['scores'].cpu())
        all_labels.append(pred['labels'].cpu())
        
        # Multi-scale testing
        for scale in scales:
            if scale == 1.0:
                continue  # Đã test ở trên
            
            # Resize
            new_h = int(h_orig * scale)
            new_w = int(w_orig * scale)
            
            scaled = F.interpolate(
                image_tensor.unsqueeze(0),
                size=(new_h, new_w),
                mode='bilinear',
                align_corners=False
            ).squeeze(0)
            
            # Forward pass
            preds = model([scaled.to(device)])
            pred = preds[0]
            boxes = pred['boxes'].cpu()
            scores = pred['scores'].cpu()
            labels = pred['labels'].cpu()
            
            # Unscale boxes back to original size
            boxes = boxes / scale
            
            all_boxes.append(boxes)
            all_scores.append(scores)
            all_labels.append(labels)
            
            # Horizontal flip
            if flip:
                flipped = torch.flip(scaled, dims=[-1])
                preds = model([flipped.to(device)])
                pred = preds[0]
                boxes = pred['boxes'].cpu()
                scores = pred['scores'].cpu()
                labels = pred['labels'].cpu()
                
                # Unscale + unflip
                boxes = boxes / scale
                boxes[:, 0] = w_orig - boxes[:, 0]  # Flip x1
                boxes[:, 2] = w_orig - boxes[:, 2]  # Flip x2
                boxes[:, [0, 2]] = boxes[:, [2, 0]]  # Swap to maintain x1 < x2
                
                all_boxes.append(boxes)
                all_scores.append(scores)
                all_labels.append(labels)
    
    # Merge all predictions
    if all_boxes:
        all_boxes = torch.cat(all_boxes, dim=0)
        all_scores = torch.cat(all_scores, dim=0)
        all_labels = torch.cat(all_labels, dim=0)
    else:
        return torch.tensor([]), torch.tensor([]), torch.tensor([])
    
    return all_boxes, all_scores, all_labels


def apply_rotation_tta(model, image_tensor, device, angles=[-15, 0, 15]):
    """
    Rotation-based TTA - Hữu ích cho xe từ góc khác nhau
    
    Args:
        model: FasterRCNN model
        image_tensor: torch.Tensor (C, H, W)
        device: torch.device
        angles: list of rotation angles in degrees
    
    Returns:
        boxes, scores, labels
    """
    model.eval()
    
    all_boxes = []
    all_scores = []
    all_labels = []
    
    h_orig, w_orig = image_tensor.shape[1], image_tensor.shape[2]
    image_np = (image_tensor.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    
    with torch.no_grad():
        for angle in angles:
            if angle == 0:
                # Original
                preds = model([image_tensor.to(device)])
                pred = preds[0]
                all_boxes.append(pred['boxes'].cpu())
                all_scores.append(pred['scores'].cpu())
                all_labels.append(pred['labels'].cpu())
            else:
                # Rotate image
                center = (w_orig / 2, h_orig / 2)
                matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
                rotated = cv2.warpAffine(image_np, matrix, (w_orig, h_orig))
                
                rotated_tensor = torch.from_numpy(rotated).permute(2, 0, 1).float() / 255.0
                
                # Predict
                preds = model([rotated_tensor.to(device)])
                pred = preds[0]
                boxes = pred['boxes'].cpu()
                scores = pred['scores'].cpu()
                labels = pred['labels'].cpu()
                
                # Rotate boxes back
                boxes_rotated = []
                for box in boxes:
                    x1, y1, x2, y2 = box
                    # Rotate 4 corners
                    corners = np.array([
                        [x1, y1], [x2, y1], [x2, y2], [x1, y2]
                    ], dtype=np.float32)
                    
                    # Apply rotation transformation
                    m_inv = cv2.invertAffineTransform(matrix)
                    corners_rotated = cv2.transform(corners.reshape(1, -1, 2), m_inv)[0]
                    
                    # Get new bounding box
                    x_coords = corners_rotated[:, 0]
                    y_coords = corners_rotated[:, 1]
                    new_x1, new_x2 = x_coords.min(), x_coords.max()
                    new_y1, new_y2 = y_coords.min(), y_coords.max()
                    
                    boxes_rotated.append([new_x1, new_y1, new_x2, new_y2])
                
                boxes = torch.tensor(boxes_rotated, dtype=torch.float32)
                
                all_boxes.append(boxes)
                all_scores.append(scores)
                all_labels.append(labels)
    
    if all_boxes:
        all_boxes = torch.cat(all_boxes, dim=0)
        all_scores = torch.cat(all_scores, dim=0)
        all_labels = torch.cat(all_labels, dim=0)
    else:
        return torch.tensor([]), torch.tensor([]), torch.tensor([])
    
    return all_boxes, all_scores, all_labels


def ensemble_tta_predictions(all_boxes, all_scores, nms_threshold=0.4, 
                             ensemble_method='mean'):
    """
    Merge predictions từ TTA variants bằng weighted average + NMS
    
    Args:
        all_boxes: list of box tensors
        all_scores: list of score tensors
        nms_threshold: NMS threshold
        ensemble_method: 'mean', 'max', or 'weighted_mean'
    
    Returns:
        final_boxes, final_scores
    """
    import torchvision
    
    # Concatenate
    boxes = torch.cat(all_boxes, dim=0)
    scores = torch.cat(all_scores, dim=0)
    
    # Apply simple NMS first to remove obvious duplicates
    keep = torchvision.ops.nms(boxes, scores, nms_threshold)
    boxes = boxes[keep]
    scores = scores[keep]
    
    return boxes, scores
