import torch
import torchvision
from torch import nn
from collections import OrderedDict
from torchvision.ops import roi_pool
from torchvision.models.detection.image_list import ImageList
from torchvision.models.detection.transform import GeneralizedRCNNTransform
from torchvision.models.detection.rpn import AnchorGenerator, RPNHead, RegionProposalNetwork
from torchvision.models.detection.roi_heads import RoIHeads
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
# Import backbone mới
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone

class FasterRCNN(nn.Module):
    def __init__(self, model_params, num_classes):
        super(FasterRCNN, self).__init__()
        
        # --- CHANGE: SỬ DỤNG RESNET101 (BACKBONE MẠNH NHẤT) + FPN ---
        # Trainable_layers=4: Train 4 block cuối, đóng băng 1 block đầu (ResNet-101 khó quá fit)
        self.backbone = resnet_fpn_backbone('resnet101', weights='DEFAULT', trainable_layers=4)
        self.backbone.out_channels = 256 # FPN output channel chuẩn

        # --- CHANGE: CẤU HÌNH ANCHOR CHO SMALL OBJECTS ---
        # FPN có 5 tầng (level), mỗi tầng phụ trách 1 kích thước, bắt đầu từ 8 để nhẫn diện xe cực nhỏ
        anchor_sizes = ((8,), (16,), (32,), (64,), (128,))
        aspect_ratios = ((0.5, 1.0, 2.0),) * len(anchor_sizes) 

        self.rpn = RegionProposalNetwork(
            anchor_generator=AnchorGenerator(
                sizes=anchor_sizes,
                aspect_ratios=aspect_ratios
            ),
            head=RPNHead(
                in_channels=self.backbone.out_channels,
                num_anchors=3 # 3 tỉ lệ khung hình mỗi điểm
            ),
            fg_iou_thresh=model_params['rpn_fg_threshold'],
            bg_iou_thresh=model_params['rpn_bg_threshold'],
            batch_size_per_image=model_params['rpn_batch_size'],
            positive_fraction=model_params['rpn_pos_fraction'],
            pre_nms_top_n={'training': model_params['rpn_train_prenms_topk'], 'testing': model_params['rpn_test_prenms_topk']},
            post_nms_top_n={'training': model_params['rpn_train_topk'], 'testing': model_params['rpn_test_topk']},
            nms_thresh=model_params['rpn_nms_threshold'],
        )

        # --- CHANGE: ROI ALIGN ĐA TẦNG (MULTI-SCALE) ---
        self.roi_heads = RoIHeads(
            box_roi_pool=torchvision.ops.MultiScaleRoIAlign(
                featmap_names=['0', '1', '2', '3'], # Lấy feature từ các tầng FPN
                output_size=model_params['roi_pool_size'],
                sampling_ratio=2
            ),
            box_head=nn.Sequential(
                nn.Flatten(),
                # Input size = 256 channels * 7 * 7
                nn.Linear(self.backbone.out_channels * model_params['roi_pool_size'] ** 2, model_params['fc_inner_dim']),
                nn.ReLU(),
                nn.Linear(model_params['fc_inner_dim'], model_params['fc_inner_dim']),
                nn.ReLU()
            ),
            box_predictor=FastRCNNPredictor(
                in_channels=model_params['fc_inner_dim'],
                num_classes=num_classes
            ),
            fg_iou_thresh=model_params['roi_iou_threshold'],
            bg_iou_thresh=model_params['roi_low_bg_iou'],
            batch_size_per_image=model_params['roi_batch_size'],
            positive_fraction=model_params['roi_pos_fraction'],
            bbox_reg_weights=None,
            score_thresh=model_params['roi_score_threshold'],
            nms_thresh=model_params['roi_nms_threshold'],
            detections_per_img=100
        )
        
        # --- CHANGE: RESIZE ẢNH LỚN HƠN ---
        self.transform = GeneralizedRCNNTransform(
            min_size=model_params['min_im_size'], # 800
            max_size=model_params['max_im_size'],
            image_mean=[0.485, 0.456, 0.406],
            image_std=[0.229, 0.224, 0.225]
        )

    def forward(self, images, targets=None):
        if isinstance(images, torch.Tensor) and images.dim() == 4:
            images = list(images.unbind(0))
            
        if isinstance(targets, dict):
            targets = [targets]

        if self.training and targets is None:
            raise ValueError("In training mode, targets should be passed")
            
        original_image_sizes = []
        for img in images:
            val = img.shape[-2:]
            assert len(val) == 2
            original_image_sizes.append((val[0], val[1]))

        images, targets = self.transform(images, targets)
        
        # Fix lỗi Negative Sample (ảnh không xe)
        if self.training and targets is not None:
             for target in targets:
                 if target['boxes'].shape[0] == 0:
                     device = target['boxes'].device
                     # Tạo box giả siêu nhỏ để tránh lỗi NaN loss
                     target['boxes'] = torch.tensor([[0.0, 0.0, 0.1, 0.1]], dtype=torch.float32, device=device)
                     target['labels'] = torch.tensor([0], dtype=torch.int64, device=device)

        features = self.backbone(images.tensors)
        # ResNet FPN trả về dict sẵn, không cần OrderedDict thủ công như VGG
            
        proposals, proposal_losses = self.rpn(images, features, targets)
        detections, detector_losses = self.roi_heads(features, proposals, images.image_sizes, targets)
        
        losses = {}
        losses.update(detector_losses)
        losses.update(proposal_losses)

        if self.training:
            return losses
        
        detections = self.transform.postprocess(detections, images.image_sizes, original_image_sizes)
        return detections