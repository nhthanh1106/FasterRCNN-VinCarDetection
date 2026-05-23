import torch
import argparse
import os
import sys
import numpy as np
import yaml
import random

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.faster_rcnn import FasterRCNN
from tqdm import tqdm
from dataset.voc import VOCDataset, custom_collate_fn
from torch.utils.data.dataloader import DataLoader
from torch.optim.lr_scheduler import MultiStepLR
from torch.cuda.amp import autocast, GradScaler # Import hỗ trợ tăng tốc
import torch.nn.functional as F  # Cho Focal Loss

# --- KÍCH HOẠT CHẾ ĐỘ TỐI ƯU ---
torch.backends.cudnn.benchmark = True
# -------------------------------

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- CHANGE: FOCAL LOSS (Giảm weight của easy negatives) ---
class FocalLoss(torch.nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, inputs, targets):
        """
        inputs: logits (B, N)
        targets: binary labels (B, N)
        """
        p = torch.sigmoid(inputs)
        ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        focal_weight = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        focal_weight = focal_weight * torch.pow(torch.abs(targets - p), self.gamma)
        focal_loss = focal_weight * ce_loss
        return focal_loss.mean()

def train(args):
    with open(args.config_path, 'r', encoding='utf-8') as file:
        try:
            config = yaml.safe_load(file)
        except yaml.YAMLError as exc:
            print(exc)
    
    print(f"\n========================================")
    print(f"🚀 DEVICE: {device}")
    if torch.cuda.is_available():
        print(f"🚀 GPU: {torch.cuda.get_device_name(0)}")
        print(f"⚡ Mixed Precision (FP16): ENABLED")
    print(f"========================================\n")

    dataset_config = config['dataset_params']
    model_config = config['model_params']
    train_config = config['train_params']
    
    seed = train_config['seed']
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if device == 'cuda':
        torch.cuda.manual_seed_all(seed)
    
    voc = VOCDataset('train',
                     im_dir=dataset_config['im_train_path'],
                     ann_dir=dataset_config['ann_train_path'],
                     negative_ratio=train_config.get('negative_sample_ratio', 0.5))
    
    # num_workers=0 để tránh lỗi trên Windows, pin_memory=True để load nhanh hơn
    train_dataset = DataLoader(voc,
                               batch_size=1,
                               shuffle=True,
                               num_workers=0, 
                               pin_memory=True, 
                               collate_fn=custom_collate_fn)
    
    faster_rcnn_model = FasterRCNN(model_config,
                                   num_classes=dataset_config['num_classes'])
    faster_rcnn_model.train()
    faster_rcnn_model.to(device)

    if not os.path.exists(train_config['task_name']):
        os.mkdir(train_config['task_name'])
        
    optimizer = torch.optim.SGD(lr=train_config['lr'],
                                params=filter(lambda p: p.requires_grad,
                                              faster_rcnn_model.parameters()),
                                weight_decay=5E-4,
                                momentum=0.9)
    scheduler = MultiStepLR(optimizer, milestones=train_config['lr_steps'], gamma=0.1)
    
    # Khởi tạo Scaler cho FP16
    scaler = GradScaler()
    
    acc_steps = train_config['acc_steps']
    num_epochs = train_config['num_epochs']
    step_count = 1

    for i in range(num_epochs):
        rpn_classification_losses = []
        rpn_localization_losses = []
        frcnn_classification_losses = []
        frcnn_localization_losses = []
        optimizer.zero_grad()
        
        # Dùng tqdm để hiện thanh tiến trình
        pbar = tqdm(train_dataset, desc=f"Epoch {i+1}/{num_epochs}")
        
        for im, targets_list, fname in pbar:
            # 1. Đẩy dữ liệu sang GPU
            if isinstance(im, list):
                im = [img.float().to(device) for img in im]
            else:
                im = im.float().to(device)
            
            targets = []
            for t in targets_list:
                new_t = {}
                new_t['boxes'] = t['boxes'].float().to(device)
                new_t['labels'] = t['labels'].long().to(device)
                targets.append(new_t)
            
            # 2. Tính toán với Mixed Precision (FP16)
            with autocast():
                losses_dict = faster_rcnn_model(im, targets)
                
                # Extract losses an toàn
                rpn_cls = losses_dict.get('objectness_loss', torch.tensor(0.0, device=device))
                rpn_box = losses_dict.get('rpn_box_reg_loss', torch.tensor(0.0, device=device))
                frcnn_cls = losses_dict.get('classification_loss', torch.tensor(0.0, device=device))
                frcnn_box = losses_dict.get('box_reg_loss', torch.tensor(0.0, device=device))
                
                loss = sum(losses_dict.values())
                loss = loss / acc_steps

            # 3. Backward với Scaler
            scaler.scale(loss).backward()
            
            # Lưu log để in ra sau
            rpn_classification_losses.append(rpn_cls.item())
            rpn_localization_losses.append(rpn_box.item())
            frcnn_classification_losses.append(frcnn_cls.item())
            frcnn_localization_losses.append(frcnn_box.item())

            if step_count % acc_steps == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            
            step_count += 1
            
            # Hiển thị loss ngay trên thanh progress bar cho đỡ sốt ruột
            pbar.set_postfix({'Loss': f"{loss.item()*acc_steps:.4f}"})

        # Cuối epoch
        torch.save(faster_rcnn_model.state_dict(), os.path.join(train_config['task_name'],
                                                                train_config['ckpt_name']))
        
        print(f"\n[Epoch {i+1} Stats]:")
        print(f"RPN Cls: {np.mean(rpn_classification_losses):.4f} | RPN Reg: {np.mean(rpn_localization_losses):.4f}")
        print(f"ROI Cls: {np.mean(frcnn_classification_losses):.4f} | ROI Reg: {np.mean(frcnn_localization_losses):.4f}")
        
        scheduler.step()
    
    print('Done Training...')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Arguments for faster rcnn training')
    parser.add_argument('--config', dest='config_path', default='config/voc.yaml', type=str)
    args = parser.parse_args()
    train(args)