import matplotlib.pyplot as plt
import numpy as np
import os
from datetime import datetime

# COCO类别ID到BDD100K类别ID的映射（用于YOLOv8输出转换）
COCO_TO_BDD100K = {
    0: 0,   # person -> pedestrian
    1: 1,   # bicycle -> bicycle
    2: 2,   # car -> car
    3: 3,   # motorcycle -> motorcycle
    5: 5,   # bus -> bus
    6: 6,   # train -> train
    7: 7,   # truck -> truck
    9: 9,   # traffic light -> traffic light
    11: 10, # stop sign -> traffic sign
    12: 10, # parking meter -> traffic sign
}


class TrainingVisualizer:
    """训练过程可视化器"""
    
    def __init__(self, save_dir='results/visualization'):
        self.save_dir = save_dir
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        
        # 存储训练历史
        self.history = {
            'rounds': [],
            'mAP50': [],
            'mAP75': [],
            'mAP50_95': [],
            'client_contributions': [],
            'pretrain_accuracy': [],
            'posttrain_accuracy': []
        }
    
    def add_round_metrics(self, round_num, metrics, client_contributions=None):
        """
        添加每轮的评估指标
        
        Args:
            round_num: 轮次
            metrics: 评估指标字典
            client_contributions: 客户端贡献列表
        """
        self.history['rounds'].append(round_num)
        self.history['mAP50'].append(metrics.get('mAP50', 0.0))
        self.history['mAP75'].append(metrics.get('mAP75', 0.0))
        self.history['mAP50_95'].append(metrics.get('mAP50_95', 0.0))
        
        if client_contributions:
            self.history['client_contributions'].append(client_contributions)
    
    def add_pretrain_metrics(self, pre_accuracy, post_accuracy):
        """添加预训练指标"""
        self.history['pretrain_accuracy'].append(pre_accuracy)
        self.history['posttrain_accuracy'].append(post_accuracy)
    
    def plot_map_curves(self, save_name='map_curves.png'):
        """
        绘制mAP曲线
        """
        if not self.history['rounds']:
            print("No data to plot")
            return
        
        plt.figure(figsize=(12, 6))
        
        plt.subplot(1, 2, 1)
        plt.plot(self.history['rounds'], self.history['mAP50'], 
                marker='o', linewidth=2, label='mAP@0.5')
        plt.plot(self.history['rounds'], self.history['mAP75'], 
                marker='s', linewidth=2, label='mAP@0.75')
        plt.plot(self.history['rounds'], self.history['mAP50_95'], 
                marker='^', linewidth=2, label='mAP@0.5:0.95')
        
        plt.xlabel('Round', fontsize=12)
        plt.ylabel('mAP', fontsize=12)
        plt.title('mAP Curves over Training Rounds', fontsize=14)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        # 绘制mAP对比柱状图
        x = np.arange(len(self.history['rounds']))
        width = 0.25
        
        plt.bar(x - width, self.history['mAP50'], width, label='mAP@0.5', alpha=0.8)
        plt.bar(x, self.history['mAP75'], width, label='mAP@0.75', alpha=0.8)
        plt.bar(x + width, self.history['mAP50_95'], width, label='mAP@0.5:0.95', alpha=0.8)
        
        plt.xlabel('Round', fontsize=12)
        plt.ylabel('mAP', fontsize=12)
        plt.title('mAP Comparison by Round', fontsize=14)
        plt.xticks(x, self.history['rounds'])
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"mAP curves saved to {save_path}")
        plt.close()
    
    def plot_client_contributions(self, save_name='client_contributions.png'):
        """
        绘制客户端贡献热力图
        """
        if not self.history['client_contributions']:
            print("No client contribution data to plot")
            return
        
        # 准备数据
        n_rounds = len(self.history['client_contributions'])
        n_clients = len(self.history['client_contributions'][0])
        
        contribution_matrix = np.array(self.history['client_contributions'])
        
        plt.figure(figsize=(10, 6))
        
        # 热力图
        plt.subplot(1, 2, 1)
        im = plt.imshow(contribution_matrix.T, cmap='YlOrRd', aspect='auto')
        plt.colorbar(im, label='Contribution Score')
        plt.xlabel('Round', fontsize=12)
        plt.ylabel('Client ID', fontsize=12)
        plt.title('Client Contributions Heatmap', fontsize=14)
        plt.yticks(range(n_clients), [f'Client {i}' for i in range(n_clients)])
        plt.xticks(range(n_rounds), self.history['rounds'])
        
        # 折线图
        plt.subplot(1, 2, 2)
        for i in range(n_clients):
            plt.plot(self.history['rounds'], contribution_matrix[:, i], 
                    marker='o', linewidth=2, label=f'Client {i}')
        
        plt.xlabel('Round', fontsize=12)
        plt.ylabel('Contribution Score', fontsize=12)
        plt.title('Client Contributions over Rounds', fontsize=14)
        plt.legend(fontsize=9)
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Client contributions plot saved to {save_path}")
        plt.close()
    
    def plot_training_summary(self, save_name='training_summary.png'):
        """
        绘制训练总结图
        """
        fig = plt.figure(figsize=(15, 10))
        
        # 1. mAP曲线
        ax1 = plt.subplot(2, 3, 1)
        if self.history['rounds']:
            ax1.plot(self.history['rounds'], self.history['mAP50'], 
                    marker='o', linewidth=2, label='mAP@0.5', color='#2E86AB')
            ax1.plot(self.history['rounds'], self.history['mAP75'], 
                    marker='s', linewidth=2, label='mAP@0.75', color='#A23B72')
            ax1.plot(self.history['rounds'], self.history['mAP50_95'], 
                    marker='^', linewidth=2, label='mAP@0.5:0.95', color='#F18F01')
            ax1.set_xlabel('Round')
            ax1.set_ylabel('mAP')
            ax1.set_title('mAP Curves')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
        
        # 2. mAP提升对比
        ax2 = plt.subplot(2, 3, 2)
        if len(self.history['mAP50']) >= 2:
            map50_improvement = [(self.history['mAP50'][i] - self.history['mAP50'][i-1]) 
                                for i in range(1, len(self.history['mAP50']))]
            rounds_improvement = self.history['rounds'][1:]
            ax2.bar(rounds_improvement, map50_improvement, color='#06A77D', alpha=0.7)
            ax2.set_xlabel('Round')
            ax2.set_ylabel('mAP@0.5 Improvement')
            ax2.set_title('mAP Improvement per Round')
            ax2.grid(True, alpha=0.3, axis='y')
        
        # 3. 预训练效果
        ax3 = plt.subplot(2, 3, 3)
        if self.history['pretrain_accuracy']:
            categories = ['Pre-training', 'Post-training']
            values = [self.history['pretrain_accuracy'][-1], 
                     self.history['posttrain_accuracy'][-1]]
            colors = ['#E63946', '#06A77D']
            ax3.bar(categories, values, color=colors, alpha=0.8)
            ax3.set_ylabel('Accuracy')
            ax3.set_title('Pre-training Effect')
            ax3.grid(True, alpha=0.3, axis='y')
        
        # 4. 最终mAP雷达图
        ax4 = plt.subplot(2, 3, 4, projection='polar')
        if self.history['rounds']:
            categories = ['mAP@0.5', 'mAP@0.75', 'mAP@0.5:0.95']
            values = [self.history['mAP50'][-1], 
                     self.history['mAP75'][-1], 
                     self.history['mAP50_95'][-1]]
            angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
            values += values[:1]
            angles += angles[:1]
            
            ax4.plot(angles, values, 'o-', linewidth=2, color='#2E86AB')
            ax4.fill(angles, values, alpha=0.25, color='#2E86AB')
            ax4.set_xticks(angles[:-1])
            ax4.set_xticklabels(categories)
            ax4.set_ylim(0, 1)
            ax4.set_title('Final mAP Radar Chart', pad=20)
        
        # 5. 训练统计信息
        ax5 = plt.subplot(2, 3, 5)
        ax5.axis('off')
        if self.history['rounds']:
            stats_text = f"""
Training Statistics:

Total Rounds: {len(self.history['rounds'])}

Final Metrics:
  mAP@0.5: {self.history['mAP50'][-1]:.4f}
  mAP@0.75: {self.history['mAP75'][-1]:.4f}
  mAP@0.5:0.95: {self.history['mAP50_95'][-1]:.4f}

Best mAP@0.5: {max(self.history['mAP50']):.4f}
Best Round: {self.history['rounds'][np.argmax(self.history['mAP50'])]}

Average mAP@0.5: {np.mean(self.history['mAP50']):.4f}
            """
            ax5.text(0.1, 0.9, stats_text, transform=ax5.transAxes,
                    fontsize=11, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        # 6. 时间戳
        ax6 = plt.subplot(2, 3, 6)
        ax6.axis('off')
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ax6.text(0.5, 0.5, f"Training Completed\n{timestamp}",
                transform=ax6.transAxes, fontsize=14,
                horizontalalignment='center', verticalalignment='center',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
        
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, save_name)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training summary saved to {save_path}")
        plt.close()
    
    def save_training_history(self, save_name='training_history.txt'):
        """
        保存训练历史到文本文件
        """
        save_path = os.path.join(self.save_dir, save_name)
        with open(save_path, 'w') as f:
            f.write("Training History\n")
            f.write("=" * 80 + "\n\n")
            
            for i, round_num in enumerate(self.history['rounds']):
                f.write(f"Round {round_num}:\n")
                f.write(f"  mAP@0.5: {self.history['mAP50'][i]:.4f}\n")
                f.write(f"  mAP@0.75: {self.history['mAP75'][i]:.4f}\n")
                f.write(f"  mAP@0.5:0.95: {self.history['mAP50_95'][i]:.4f}\n")
                
                if i < len(self.history['client_contributions']):
                    contributions = self.history['client_contributions'][i]
                    f.write(f"  Client Contributions: {contributions}\n")
                f.write("\n")
            
            if self.history['pretrain_accuracy']:
                f.write("Pre-training:\n")
                f.write(f"  Pre-training Accuracy: {self.history['pretrain_accuracy'][-1]:.4f}\n")
                f.write(f"  Post-training Accuracy: {self.history['posttrain_accuracy'][-1]:.4f}\n")
        
        print(f"Training history saved to {save_path}")
    
    def generate_all_plots(self):
        """
        生成所有可视化图表
        """
        print("\nGenerating visualization plots...")
        self.plot_map_curves()
        self.plot_client_contributions()
        self.plot_training_summary()
        self.save_training_history()
        print("All visualization plots generated!")


def visualize_detection_results(image, predictions, ground_truth=None, save_path=None, conf_threshold=0.3):
    """
    可视化单张图片的检测结果
    
    Args:
        image: 原始图像
        predictions: 预测结果 [{'class_id': int, 'bbox': [...], 'confidence': float}]
        ground_truth: 真实标签（可选）
        save_path: 保存路径（可选）
        conf_threshold: 置信度阈值，低于此值的预测框不显示
    """
    import cv2
    
    # 复制图像避免修改原图
    vis_image = image.copy()
    h, w = vis_image.shape[:2]
    
    # 过滤低置信度的预测
    filtered_predictions = [pred for pred in predictions if pred.get('confidence', 0) >= conf_threshold]
    
    # 如果过滤后没有预测框，显示提示
    if len(filtered_predictions) == 0:
        cv2.putText(vis_image, "No detections above threshold", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    # 绘制预测框（绿色）
    for pred in filtered_predictions:
        bbox = pred['bbox']
        class_id = pred['class_id']
        conf = pred.get('confidence', 1.0)
        
        # 转换为像素坐标
        x_center = int(bbox[0] * w)
        y_center = int(bbox[1] * h)
        width = int(bbox[2] * w)
        height = int(bbox[3] * h)
        
        x1 = int(x_center - width / 2)
        y1 = int(y_center - height / 2)
        x2 = int(x_center + width / 2)
        y2 = int(y_center + height / 2)
        
        # 确保坐标在图像范围内
        x1 = max(0, min(x1, w-1))
        y1 = max(0, min(y1, h-1))
        x2 = max(0, min(x2, w-1))
        y2 = max(0, min(y2, h-1))
        
        cv2.rectangle(vis_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"Class {class_id}: {conf:.2f}"
        cv2.putText(vis_image, label, (x1, y1 - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # 绘制真实框（红色）
    if ground_truth:
        for gt in ground_truth:
            bbox = gt['bbox']
            class_id = gt['class_id']
            
            x_center = int(bbox[0] * w)
            y_center = int(bbox[1] * h)
            width = int(bbox[2] * w)
            height = int(bbox[3] * h)
            
            x1 = int(x_center - width / 2)
            y1 = int(y_center - height / 2)
            x2 = int(x_center + width / 2)
            y2 = int(y_center + height / 2)
            
            cv2.rectangle(vis_image, (x1, y1), (x2, y2), (0, 0, 255), 2)
            label = f"GT Class {class_id}"
            cv2.putText(vis_image, label, (x1, y2 + 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    
    if save_path:
        cv2.imwrite(save_path, vis_image)
        print(f"Visualization saved to {save_path}")
    
    return vis_image


def visualize_round_results(model, data, round_num, num_samples=3):
    """
    可视化每轮联邦学习的检测结果
    
    Args:
        model: 当前轮次的模型
        data: 测试数据列表，每个元素包含 'image' 路径和 'labels' 标签
        round_num: 当前轮次
        num_samples: 可视化的样本数量（默认3个）
    """
    import cv2
    import random
    import os
    from utils.data_utils import preprocess_image
    
    # 创建保存目录
    vis_dir = f'results/visualization/round_{round_num}'
    if not os.path.exists(vis_dir):
        os.makedirs(vis_dir)
    
    print(f"Generating {num_samples} detection visualizations for round {round_num}...")
    
    # 设置随机种子以确保可重复性，但每轮使用不同的种子
    random.seed(42 + round_num)
    
    # 随机选择样本
    sample_indices = random.sample(range(len(data)), min(num_samples, len(data)))
    print(f"  Selected sample indices: {sample_indices}")
    
    for idx, sample_idx in enumerate(sample_indices):
        item = data[sample_idx]
        image_path = item['image']
        
        # 加载图像
        image = cv2.imread(image_path)
        if image is None:
            print(f"  Warning: Could not load image {image_path}")
            continue
        
        # 获取真实标签
        gt_labels = item.get('labels', [])
        gt_boxes = []
        print(f"  Processing {image_path}")
        print(f"    Ground truth labels found: {len(gt_labels)}")
        for label in gt_labels:
            if isinstance(label, str):
                parts = label.strip().split()
                class_id = int(parts[0])
                # BDD100K类别映射到0-9（YOLO格式）
                # BDD100K: 1=pedestrian, 2=rider, 3=car, 4=truck, 5=bus, 6=train, 7=motorcycle, 8=bicycle, 9=traffic light, 10=traffic sign
                # YOLO: 0=pedestrian, 1=rider, 2=car, 3=truck, 4=bus, 5=train, 6=motorcycle, 7=bicycle, 8=traffic light, 9=traffic sign
                bdd_to_yolo = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6, 8: 7, 9: 8, 10: 9}
                class_id = bdd_to_yolo.get(class_id, class_id)
                x_center, y_center, width, height = map(float, parts[1:5])
                gt_boxes.append({
                    'class_id': class_id,
                    'bbox': [x_center, y_center, width, height]
                })
                print(f"    GT Box: Class {class_id}, bbox=[{x_center:.3f}, {y_center:.3f}, {width:.3f}, {height:.3f}]")
        
        # 获取模型预测
        try:
            # 预处理图像
            img_processed = preprocess_image(image_path)
            results = model.predict(img_processed)
            
            pred_boxes = []
            # YOLOv8 predict 返回 Results 对象列表
            if results and len(results) > 0:
                result = results[0]  # 取第一个结果
                if hasattr(result, 'boxes') and len(result.boxes) > 0:
                    for box in result.boxes:
                        class_id = int(box.cls[0])
                        confidence = float(box.conf[0])
                        
                        # 降低置信度阈值以显示更多预测
                        if confidence < 0.3:
                            continue
                        
                        # 直接使用模型预测的类别ID（0-9）
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        # 转换为YOLO格式（归一化）
                        img_h, img_w = image.shape[:2]
                        x_center = ((x1 + x2) / 2) / img_w
                        y_center = ((y1 + y2) / 2) / img_h
                        width = (x2 - x1) / img_w
                        height = (y2 - y1) / img_h
                        pred_boxes.append({
                            'class_id': class_id,
                            'bbox': [x_center, y_center, width, height],
                            'confidence': confidence
                        })
                        print(f"    Pred Box: Class {class_id}, Confidence: {confidence:.3f}, bbox=[{x_center:.3f}, {y_center:.3f}, {width:.3f}, {height:.3f}]")
            
            # 可视化检测结果
            save_path = os.path.join(vis_dir, f'sample_{idx}.jpg')
            print(f"    Predictions: {len(pred_boxes)}, Ground Truth: {len(gt_boxes)}")
            if len(pred_boxes) > 0:
                print(f"    Sample predictions: {pred_boxes[:2]}")  # 打印前2个预测
            visualize_detection_results(image, pred_boxes, gt_boxes, save_path)
            print(f"    Saved: {save_path}")
            
        except Exception as e:
            print(f"  Error processing {image_path}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print(f"All visualizations saved to {vis_dir}")
