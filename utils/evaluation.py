import numpy as np
import torch
from collections import defaultdict
import os


def evaluate_model(model, data, iou_thresholds=[0.5, 0.75]):
    """
    评估模型性能，计算mAP
    :param model: 模型
    :param data: 数据
    :param iou_thresholds: IoU阈值列表
    :return: 评估指标字典
    """
    if not data:
        return {'mAP50': 0.0, 'mAP75': 0.0, 'mAP50_95': 0.0, 'average_precision': 0.0}
    
    print(f"Evaluating model on {len(data)} samples...")
    
    # 收集所有预测结果和真实标签
    all_predictions = []
    all_ground_truths = []
    
    # 统计信息
    total_gt_boxes = 0
    total_pred_boxes = 0
    
    for idx, item in enumerate(data):
        image_path = item['image']
        
        # 获取真实标签
        gt_labels = item.get('labels', [])
        gt_boxes = []
        for label in gt_labels:
            if isinstance(label, str):
                parts = label.strip().split()
                class_id = int(parts[0])
                # 标签已经是YOLO格式（0-9），直接使用
                x_center, y_center, width, height = map(float, parts[1:5])
                gt_boxes.append({
                    'class_id': class_id,
                    'bbox': [x_center, y_center, width, height]
                })
        
        # 打印前5个样本的标签信息
        if idx < 5:
            print(f"  Sample {idx}: {image_path}")
            print(f"    GT boxes: {len(gt_boxes)}")
            for gt in gt_boxes[:3]:  # 只打印前3个
                print(f"      Class {gt['class_id']}: {gt['bbox']}")
        
        all_ground_truths.append({
            'image_id': image_path,
            'boxes': gt_boxes
        })
        total_gt_boxes += len(gt_boxes)
        
        # 获取模型预测
        try:
            from utils.data_utils import preprocess_image
            import cv2
            image = preprocess_image(image_path)
            
            # 调试：检查模型状态
            if hasattr(model, 'model') and hasattr(model.model, 'model'):
                state_dict = model.model.model.state_dict()
                for key in state_dict.keys():
                    if 'model.22.cv3' in key and key.endswith('.2.weight'):
                        nc = state_dict[key].shape[0]
                        print(f"  Model class count: {nc}")
                        break
            
            # 尝试使用更低的置信度阈值，直接传入图像路径
            results = model.predict(image_path, conf=0.01)  # 极低的置信度阈值
            
            # 打印预测结果信息
            print(f"  Predict results length: {len(results) if results else 0}")
            
            # YOLOv8 predict 返回的是 Results 对象列表
            pred_boxes = []
            if results and len(results) > 0:
                result = results[0]  # 取第一个结果
                print(f"  Result has {len(result.boxes)} boxes")
                if len(result.boxes) > 0:
                    if idx < 5:  # 只打印前5个样本
                        print(f"    Predicted {len(result.boxes)} boxes")
                for box in result.boxes:
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    # 使用YOLO格式的归一化坐标 (x_center, y_center, width, height)
                    x_center, y_center, width, height = box.xywhn[0].cpu().numpy()
                    pred_boxes.append({
                        'class_id': class_id,
                        'bbox': [x_center, y_center, width, height],
                        'confidence': confidence
                    })
                    # 打印前几个预测
                    if len(pred_boxes) <= 3:
                        print(f"    Prediction {len(pred_boxes)}: class={class_id}, conf={confidence:.4f}, bbox={[x_center, y_center, width, height]}")
            else:
                print(f"  No results returned from predict")
            
            all_predictions.append({
                'image_id': image_path,
                'boxes': pred_boxes
            })
            total_pred_boxes += len(pred_boxes)
        except Exception as e:
            print(f"Error predicting {image_path}: {e}")
            import traceback
            traceback.print_exc()
            all_predictions.append({
                'image_id': image_path,
                'boxes': []
            })
    
    # 打印统计信息
    print(f"\nEvaluation Statistics:")
    print(f"  Total Ground Truth boxes: {total_gt_boxes}")
    print(f"  Total Predicted boxes: {total_pred_boxes}")
    print(f"  Images with GT: {sum(1 for gt in all_ground_truths if gt['boxes'])}")
    print(f"  Images with Predictions: {sum(1 for pred in all_predictions if pred['boxes'])}")
    
    # 统计预测类别分布
    pred_classes = {}
    gt_classes = {}
    for pred in all_predictions:
        for box in pred['boxes']:
            pred_classes[box['class_id']] = pred_classes.get(box['class_id'], 0) + 1
    for gt in all_ground_truths:
        for box in gt['boxes']:
            gt_classes[box['class_id']] = gt_classes.get(box['class_id'], 0) + 1
    print(f"  Predicted class distribution: {pred_classes}")
    print(f"  Ground truth class distribution: {gt_classes}")
    
    # 计算mAP
    metrics = calculate_map(all_predictions, all_ground_truths, iou_thresholds)
    
    return metrics


def calculate_iou(box1, box2):
    """
    计算两个边界框的IoU
    :param box1: [x_center, y_center, width, height]
    :param box2: [x_center, y_center, width, height]
    :return: IoU值
    """
    # 检查坐标是否在有效范围内（0-1）
    def check_box(box, name):
        for i, v in enumerate(box):
            if v < 0 or v > 1:
                print(f"    Warning: {name}[{i}] = {v} is out of range [0, 1]")
    
    check_box(box1, "box1")
    check_box(box2, "box2")
    
    # 转换为[x1, y1, x2, y2]格式
    b1_x1 = box1[0] - box1[2] / 2
    b1_y1 = box1[1] - box1[3] / 2
    b1_x2 = box1[0] + box1[2] / 2
    b1_y2 = box1[1] + box1[3] / 2
    
    b2_x1 = box2[0] - box2[2] / 2
    b2_y1 = box2[1] - box2[3] / 2
    b2_x2 = box2[0] + box2[2] / 2
    b2_y2 = box2[1] + box2[3] / 2
    
    # 计算交集
    x1 = max(b1_x1, b2_x1)
    y1 = max(b1_y1, b2_y1)
    x2 = min(b1_x2, b2_x2)
    y2 = min(b1_y2, b2_y2)
    
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    
    # 计算并集
    area1 = box1[2] * box1[3]
    area2 = box2[2] * box2[3]
    union = area1 + area2 - intersection
    
    if union == 0:
        return 0.0
    
    return intersection / union


def calculate_ap(recalls, precisions):
    """
    计算AP（Average Precision）
    使用11点插值法
    """
    # 确保是numpy数组
    recalls = np.array(recalls)
    precisions = np.array(precisions)
    
    # 检查是否为空
    if len(recalls) == 0 or len(precisions) == 0:
        return 0.0
    
    # 11点插值
    ap = 0.0
    for t in np.arange(0, 1.1, 0.1):
        if np.sum(recalls >= t) == 0:
            p = 0
        else:
            p = np.max(precisions[recalls >= t])
        ap += p / 11
    
    return ap


def calculate_map(predictions, ground_truths, iou_thresholds=[0.5, 0.75]):
    """
    计算mAP
    :param predictions: 预测结果列表
    :param ground_truths: 真实标签列表
    :param iou_thresholds: IoU阈值列表
    :return: 评估指标字典
    """
    # 收集所有类别
    all_classes = set()
    for gt in ground_truths:
        for box in gt['boxes']:
            all_classes.add(box['class_id'])
    
    print(f"  Classes found: {all_classes}")
    print(f"  IoU thresholds: {iou_thresholds}")
    
    if not all_classes:
        print("  Warning: No classes found in ground truth!")
        return {'mAP50': 0.0, 'mAP75': 0.0, 'mAP50_95': 0.0, 'average_precision': 0.0}
    
    # 计算每个IoU阈值下的mAP
    maps = {}
    
    for iou_thresh in iou_thresholds:
        aps = []
        
        for class_id in all_classes:
            # 收集该类别的所有预测和真实标签
            class_predictions = []
            class_ground_truths = {}
            
            for pred in predictions:
                image_id = pred['image_id']
                for box in pred['boxes']:
                    if box['class_id'] == class_id:
                        class_predictions.append({
                            'image_id': image_id,
                            'bbox': box['bbox'],
                            'confidence': box.get('confidence', 1.0)
                        })
            
            for gt in ground_truths:
                image_id = gt['image_id']
                boxes = [box['bbox'] for box in gt['boxes'] if box['class_id'] == class_id]
                if boxes:
                    class_ground_truths[image_id] = boxes
            
            print(f"  Class {class_id}: {len(class_predictions)} predictions, {sum(len(boxes) for boxes in class_ground_truths.values())} ground truths")
            
            if not class_predictions or not class_ground_truths:
                print(f"    Skipping class {class_id} (no predictions or ground truths)")
                continue
            
            # 按置信度排序预测结果
            class_predictions.sort(key=lambda x: x['confidence'], reverse=True)
            
            # 计算TP和FP
            tp = np.zeros(len(class_predictions))
            fp = np.zeros(len(class_predictions))
            
            # 记录每个图像的已匹配真实框
            matched_gt = defaultdict(list)
            
            for i, pred in enumerate(class_predictions):
                image_id = pred['image_id']
                pred_box = pred['bbox']
                
                if image_id not in class_ground_truths:
                    fp[i] = 1
                    continue
                
                gt_boxes = class_ground_truths[image_id]
                ious = [calculate_iou(pred_box, gt_box) for gt_box in gt_boxes]
                max_iou = max(ious) if ious else 0
                max_idx = ious.index(max_iou) if ious else -1
                
                # 打印前几个预测的IoU信息（用于调试）
                if i < 3 and class_id == list(all_classes)[0]:
                    print(f"      Pred {i}: IoU={max_iou:.4f}, conf={pred.get('confidence', 1.0):.4f}")
                    print(f"        Pred box: {pred_box}")
                    if gt_boxes:
                        print(f"        GT box 0: {gt_boxes[0]}")
                
                if max_iou >= iou_thresh and max_idx not in matched_gt[image_id]:
                    tp[i] = 1
                    matched_gt[image_id].append(max_idx)
                else:
                    fp[i] = 1
            
            # 计算累计TP和FP
            tp_cumsum = np.cumsum(tp)
            fp_cumsum = np.cumsum(fp)
            
            # 计算召回率和精确率
            n_gt = sum(len(boxes) for boxes in class_ground_truths.values())
            recalls = tp_cumsum / n_gt if n_gt > 0 else np.zeros_like(tp_cumsum)
            precisions = tp_cumsum / (tp_cumsum + fp_cumsum)
            
            # 计算AP
            ap = calculate_ap(recalls, precisions)
            aps.append(ap)
            print(f"    AP@{iou_thresh}: {ap:.4f}")
        
        # 计算mAP
        map_value = np.mean(aps) if aps else 0.0
        maps[f'mAP{int(iou_thresh*100)}'] = map_value
        print(f"  mAP@{iou_thresh}: {map_value:.4f} (from {len(aps)} classes)")
    
    # 计算mAP50-95（COCO标准）
    if len(iou_thresholds) > 1:
        maps['mAP50_95'] = np.mean([maps.get(f'mAP{int(t*100)}', 0.0) for t in iou_thresholds])
    else:
        maps['mAP50_95'] = maps.get('mAP50', 0.0)
    
    # 计算平均精度（用于兼容性）
    maps['average_precision'] = (maps.get('mAP50', 0.0) + maps.get('mAP75', 0.0)) / 2
    
    return maps


def save_evaluation_results(metrics, round_num, save_dir='results/evaluation'):
    """
    保存评估结果到文件
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    # 保存到文本文件
    result_file = os.path.join(save_dir, f'evaluation_round_{round_num}.txt')
    with open(result_file, 'w') as f:
        f.write(f"Round {round_num} Evaluation Results\n")
        f.write("=" * 50 + "\n")
        for key, value in metrics.items():
            f.write(f"{key}: {value:.4f}\n")
    
    print(f"Evaluation results saved to {result_file}")
