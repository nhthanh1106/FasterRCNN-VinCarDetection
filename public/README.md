# VinFast Car Detection Challenge

## Dataset Structure
- `train/images`: Training images
- `train/labels`: YOLO format labels (class 0: vin_car)
- `test/images`: Test images (labels held out)
- `train_labels.csv`: Bounding box annotations in CSV format
- `vinfast_1class.yaml`: Configuration for YOLO training

## Classes
- 0: vin_car

## Submission Format
CSV file with columns: `image_id`, `PredictionString`
`PredictionString` format: `class_id score x_min y_min x_max y_max ...`
