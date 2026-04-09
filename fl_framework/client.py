import numpy as np
from tqdm import tqdm
import torch
import copy

# COCO类别ID到BDD100K类别ID的映射（用于YOLOv8输出转换）
# YOLOv8使用COCO的80类，但BDD100K只有10类
COCO_TO_BDD100K = {
    0: 0,   # person -> pedestrian
    1: 1,   # bicycle -> bicycle
    2: 2,   # car -> car
    3: 3,   # motorcycle -> motorcycle
    4: 4,   # airplane -> (ignore)
    5: 5,   # bus -> bus
    6: 6,   # train -> train
    7: 7,   # truck -> truck
    8: 8,   # boat -> (ignore)
    9: 9,   # traffic light -> traffic light
    10: 10, # fire hydrant -> (ignore)
    11: 10, # stop sign -> traffic sign
    12: 10, # parking meter -> traffic sign
    13: 10, # bench -> (ignore)
    # ... 其他类别映射到相应的BDD100K类别或忽略
}

class Client:
    def __init__(self, client_id, model, data):
        self.client_id = client_id
        # 学生模型（用于训练）
        self.model = model
        # 教师模型（用于生成伪标签）
        # 注意：不要直接使用 copy.deepcopy，因为 YOLO 对象可能包含不能被深拷贝的状态
        # 而是创建一个新的 YOLOv8 对象，然后加载 model 的状态字典
        from models.yolov8 import YOLOv8
        self.teacher_model = YOLOv8()
        self.teacher_model.load_state_dict(model.state_dict(), strict=False)
        print(f"  Teacher model created with {len(self.teacher_model.state_dict())} parameters")
        # EMA衰减系数
        self.ema_decay = 0.999
        self.data = data
    
    def set_model(self, model):
        # 始终复制模型，避免多个客户端共享同一个模型对象
        try:
            # 获取当前模型和传入模型的类别数
            # 通过检测头的输出维度来推断类别数
            def get_model_nc(m):
                try:
                    if hasattr(m, 'model') and hasattr(m.model, 'model'):
                        state_dict = m.model.model.state_dict()
                        for key in state_dict.keys():
                            if 'model.22.cv3' in key and key.endswith('.2.weight'):
                                return state_dict[key].shape[0]
                except:
                    pass
                return 80
            
            current_nc = get_model_nc(self.model)
            new_nc = get_model_nc(model)
            
            print(f"  Current model classes: {current_nc}, New model models: {new_nc}")
            
            # 使用state_dict复制模型，避免deepcopy的线程锁问题
            from models.yolov8 import YOLOv8
            new_model = YOLOv8()
            new_model.load_state_dict(model.state_dict(), strict=False)
            self.model = new_model
            
            # 同样复制教师模型
            teacher_model = YOLOv8()
            teacher_model.load_state_dict(model.state_dict(), strict=False)
            self.teacher_model = teacher_model
            
            print(f"  Model copied successfully with {new_nc} classes")
        except Exception as e:
            print(f"Error copying model: {e}")
            import traceback
            traceback.print_exc()
            print("Continuing with original model...")
    
    def get_model(self):
        return self.model
    
    def update_teacher_model(self):
        # 使用EMA策略更新教师模型参数
        # θ_t = α * θ_t-1 + (1-α) * θ_s
        try:
            with torch.no_grad():
                for teacher_param, student_param in zip(
                    self.teacher_model.parameters(), 
                    self.model.parameters()
                ):
                    # 检查参数形状是否匹配
                    if teacher_param.shape == student_param.shape:
                        teacher_param.data.mul_(self.ema_decay).add_(
                            student_param.data, alpha=1 - self.ema_decay
                        )
        except RuntimeError as e:
            # 如果参数不匹配，重新初始化教师模型
            print(f"Warning: EMA update failed due to shape mismatch: {e}")
            print("Re-initializing teacher model from student model...")
            # 创建新的 YOLOv8 对象，然后加载 model 的状态字典
            from models.yolov8 import YOLOv8
            self.teacher_model = YOLOv8()
            self.teacher_model.load_state_dict(self.model.state_dict(), strict=False)
    
    def train(self, labeled_epochs=5, unlabeled_epochs=3):
        # 半监督学习训练 - 师生架构
        # 根据论文，客户端主要使用无标签数据进行训练
        labeled_data, unlabeled_data = self.split_data()
        
        # 无标签数据训练（半监督学习 - 师生架构）- 主要训练方式
        if unlabeled_data:
            print(f"  Client {self.client_id}: Training with {len(unlabeled_data)} unlabeled samples (main)")
            self.train_with_teacher_student(unlabeled_data, epochs=unlabeled_epochs)
        
        # 有标签数据训练（监督学习）- 辅助训练，使用较少轮次
        if labeled_data:
            print(f"  Client {self.client_id}: Fine-tuning with {len(labeled_data)} labeled samples (auxiliary)")
            self.train_with_labels(labeled_data, epochs=max(1, labeled_epochs // 2))  # 减少有标签数据的训练轮次
        
        # 计算数据贡献指标
        contribution = self.calculate_contribution()
        return contribution
    
    def weak_augment(self, image):
        # 弱数据增强
        # 包括：随机水平翻转、轻微颜色抖动
        import cv2
        import numpy as np
        
        # 随机水平翻转
        if np.random.random() < 0.5:
            image = cv2.flip(image, 1)
        
        # 轻微颜色抖动
        alpha = np.random.uniform(0.9, 1.1)  # 亮度
        beta = np.random.uniform(-10, 10)    # 对比度
        image = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
        
        return image
    
    def strong_augment(self, image):
        # 强数据增强
        # 包括：随机裁剪、颜色抖动、高斯噪声、随机擦除
        import cv2
        import numpy as np
        
        # 随机裁剪和缩放
        h, w = image.shape[:2]
        scale = np.random.uniform(0.8, 1.0)
        new_h, new_w = int(h * scale), int(w * scale)
        y = np.random.randint(0, h - new_h + 1)
        x = np.random.randint(0, w - new_w + 1)
        image = image[y:y+new_h, x:x+new_w]
        image = cv2.resize(image, (w, h))
        
        # 强颜色抖动
        hue = np.random.randint(-20, 20)
        saturation = np.random.uniform(0.8, 1.2)
        value = np.random.uniform(0.8, 1.2)
        
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 0] = (hsv[:, :, 0] + hue) % 180
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturation, 0, 255)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * value, 0, 255)
        image = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        
        # 高斯噪声
        noise = np.random.normal(0, 5, image.shape).astype(np.uint8)
        image = cv2.add(image, noise)
        
        return image
    
    def train_with_teacher_student(self, data, epochs=3):
        # 师生架构训练 - 批量生成伪标签后统一训练
        print(f"Client {self.client_id}: Training with Teacher-Student architecture")
        
        # 第一步：为所有无标签数据生成伪标签
        images = []
        pseudo_labels_list = []
        total_pseudo_labels = 0
        
        print(f"  Generating pseudo labels for {len(data)} unlabeled samples...")
        with tqdm(data, desc=f"Client {self.client_id} Generating Pseudo Labels", unit="image") as pbar:
            for item in pbar:
                # 1. 弱增强：用于教师模型生成伪标签
                weak_image = self.weak_augment(self.preprocess_image(item['image']))
                
                # 2. 教师模型生成伪标签
                # 使用 self.teacher_model 生成伪标签，即使 predict 会 fuse 模型，
                # 也不会影响 self.model，保证 self.model 保持 unfused 状态
                with torch.no_grad():
                    teacher_results = self.teacher_model.predict(weak_image)
                
                # 3. 过滤高置信度伪标签
                pseudo_labels = []
                # 获取图像尺寸用于归一化
                img_h, img_w = weak_image.shape[:2]
                
                for result in teacher_results:
                    for box in result.boxes:
                        confidence = float(box.conf[0])
                        if confidence > 0.5:  # 降低置信度阈值以生成更多伪标签
                            class_id = int(box.cls[0])
                            # 直接使用模型预测的类别ID（0-9）
                            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                            # 转换为归一化坐标（YOLO格式）
                            x_center = ((x1 + x2) / 2) / img_w
                            y_center = ((y1 + y2) / 2) / img_h
                            width = (x2 - x1) / img_w
                            height = (y2 - y1) / img_h
                            pseudo_labels.append({
                                'class_id': class_id,
                                'bbox': [x_center, y_center, width, height],
                                'confidence': confidence
                            })
                
                # 4. 收集有伪标签的数据
                if pseudo_labels:  # 只有当有伪标签时才收集
                    # 将伪标签转换为YOLO格式字符串
                    yolo_labels = []
                    for pl in pseudo_labels:
                        x_center, y_center, width, height = pl['bbox']
                        yolo_labels.append(f"{pl['class_id']} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
                    
                    images.append(item['image'])
                    pseudo_labels_list.append(yolo_labels)
                    total_pseudo_labels += len(pseudo_labels)
                
                pbar.set_postfix({
                    'Image': item['image'].split('/')[-1],
                    'Pseudo Labels': len(pseudo_labels),
                    'Total Collected': len(images)
                })
        
        # 第二步：使用所有伪标签数据批量训练
        if images:
            print(f"  Training with {len(images)} pseudo-labeled samples ({total_pseudo_labels} total pseudo labels) for {epochs} epochs...")
            
            # 注意：生成伪标签时调用了 predict，模型可能被 fused
            # 在训练前重新加载完整模型
            if len(self.model.state_dict()) == 127:
                print("  Model was fused during pseudo label generation, reloading full model...")
                from models.yolov8 import YOLOv8
                new_model = YOLOv8()
                
                # 关键：创建10类模型配置并加载
                import tempfile
                import os
                
                # 创建10类模型的配置
                config_content = """
                # YOLOv8n configuration for 10 classes
                nc: 10  # number of classes
                
                # YOLOv8n backbone
                backbone:
                  # [from, repeats, module, args]
                  - [-1, 1, Conv, [16, 3, 2]]  # 0-P1/2
                  - [-1, 1, Conv, [32, 3, 2]]  # 1-P2/4
                  - [-1, 1, C2f, [32, True]]  # 2
                  - [-1, 1, Conv, [64, 3, 2]]  # 3-P3/8
                  - [-1, 2, C2f, [64, True]]  # 4
                  - [-1, 1, Conv, [128, 3, 2]]  # 5-P4/16
                  - [-1, 2, C2f, [128, True]]  # 6
                  - [-1, 1, Conv, [256, 3, 2]]  # 7-P5/32
                  - [-1, 1, C2f, [256, True]]  # 8
                  - [-1, 1, SPPF, [256, 5]]  # 9
                
                # YOLOv8n head
                head:
                  - [-1, 1, nn.Upsample, [None, 2, 'nearest']]  # 10
                  - [[-1, 6], 1, Concat, [1]]  # 11 cat backbone P4
                  - [-1, 1, C2f, [128, False]]  # 12
                  
                  - [-1, 1, nn.Upsample, [None, 2, 'nearest']]  # 13
                  - [[-1, 4], 1, Concat, [1]]  # 14 cat backbone P3
                  - [-1, 1, C2f, [64, False]]  # 15 (P3/8-small)
                  
                  - [-1, 1, Conv, [64, 3, 2]]  # 16
                  - [[-1, 12], 1, Concat, [1]]  # 17 cat head P4
                  - [-1, 1, C2f, [128, False]]  # 18 (P4/16-medium)
                  
                  - [-1, 1, Conv, [128, 3, 2]]  # 19
                  - [[-1, 9], 1, Concat, [1]]  # 20 cat head P5
                  - [-1, 1, C2f, [256, False]]  # 21 (P5/32-large)
                  
                  - [[15, 18, 21], 1, Detect, [nc]]  # 22 Detect(P3, P4, P5)
                """
                
                config_path = os.path.join(tempfile.gettempdir(), f'yolo_config_10class_client_{id(new_model)}.yaml')
                with open(config_path, 'w') as f:
                    f.write(config_content)
                
                # 使用10类配置创建模型
                from ultralytics import YOLO
                new_model.model = YOLO(config_path)
                print(f"  Created 10-class model with {len(new_model.model.model.state_dict())} parameters")
                
                new_model.load_state_dict(self.model.state_dict(), strict=False)
                self.model = new_model
                print(f"  Model reloaded with {len(self.model.state_dict())} parameters")
            
            self.model.train(
                data={
                    'images': images,
                    'labels': pseudo_labels_list
                }, 
                epochs=epochs
            )
            
            # 训练后检查模型参数
            post_state = self.model.state_dict()
            print(f"  Post-training: Model has {len(post_state)} parameters")
            
            # 如果模型被 fused 了，重新加载完整模型
            if len(post_state) == 127:
                print("  Model was fused during training, reloading full model...")
                from models.yolov8 import YOLOv8
                new_model = YOLOv8()
                
                # 关键：创建10类模型配置并加载
                import tempfile
                import os
                
                # 创建10类模型的配置
                config_content = """
                # YOLOv8n configuration for 10 classes
                nc: 10  # number of classes
                
                # YOLOv8n backbone
                backbone:
                  # [from, repeats, module, args]
                  - [-1, 1, Conv, [16, 3, 2]]  # 0-P1/2
                  - [-1, 1, Conv, [32, 3, 2]]  # 1-P2/4
                  - [-1, 1, C2f, [32, True]]  # 2
                  - [-1, 1, Conv, [64, 3, 2]]  # 3-P3/8
                  - [-1, 2, C2f, [64, True]]  # 4
                  - [-1, 1, Conv, [128, 3, 2]]  # 5-P4/16
                  - [-1, 2, C2f, [128, True]]  # 6
                  - [-1, 1, Conv, [256, 3, 2]]  # 7-P5/32
                  - [-1, 1, C2f, [256, True]]  # 8
                  - [-1, 1, SPPF, [256, 5]]  # 9
                
                # YOLOv8n head
                head:
                  - [-1, 1, nn.Upsample, [None, 2, 'nearest']]  # 10
                  - [[-1, 6], 1, Concat, [1]]  # 11 cat backbone P4
                  - [-1, 1, C2f, [128, False]]  # 12
                  
                  - [-1, 1, nn.Upsample, [None, 2, 'nearest']]  # 13
                  - [[-1, 4], 1, Concat, [1]]  # 14 cat backbone P3
                  - [-1, 1, C2f, [64, False]]  # 15 (P3/8-small)
                  
                  - [-1, 1, Conv, [64, 3, 2]]  # 16
                  - [[-1, 12], 1, Concat, [1]]  # 17 cat head P4
                  - [-1, 1, C2f, [128, False]]  # 18 (P4/16-medium)
                  
                  - [-1, 1, Conv, [128, 3, 2]]  # 19
                  - [[-1, 9], 1, Concat, [1]]  # 20 cat head P5
                  - [-1, 1, C2f, [256, False]]  # 21 (P5/32-large)
                  
                  - [[15, 18, 21], 1, Detect, [nc]]  # 22 Detect(P3, P4, P5)
                """
                
                config_path = os.path.join(tempfile.gettempdir(), f'yolo_config_10class_client_post_{id(new_model)}.yaml')
                with open(config_path, 'w') as f:
                    f.write(config_content)
                
                # 使用10类配置创建模型
                from ultralytics import YOLO
                new_model.model = YOLO(config_path)
                print(f"  Created 10-class model with {len(new_model.model.model.state_dict())} parameters")
                
                new_model.load_state_dict(post_state, strict=False)
                self.model = new_model
                print(f"  Model reloaded with {len(self.model.state_dict())} parameters")
            
            # 更新教师模型
            self.update_teacher_model()
        else:
            print(f"  Warning: No pseudo labels generated, skipping training")
    
    def calculate_contribution(self):
        # 从信息量、多样性、损失值三个维度计算贡献
        # 信息量：基于数据分布的熵
        informativeness = self.calculate_informativeness()
        
        # 多样性：基于数据的类别分布
        diversity = self.calculate_diversity()
        
        # 损失值：基于模型在本地数据上的表现
        loss = self.calculate_loss()
        
        # 综合评分
        total_contribution = 0.3 * informativeness + 0.4 * diversity + 0.3 * (1 - loss)
        return total_contribution
    
    def calculate_informativeness(self):
        # 计算数据信息量 - 基于预测结果的熵
        # 信息量越大表示数据越难预测，对模型训练越有价值
        if not self.data:
            return 0.0
        
        # 随机采样部分数据进行评估
        import random
        sample_size = min(100, len(self.data))
        sample_data = random.sample(self.data, sample_size)
        
        uncertainties = []
        with torch.no_grad():
            for item in sample_data:
                image = self.preprocess_image(item['image'])
                results = self.teacher_model.predict(image)
                
                for result in results:
                    for box in result.boxes:
                        confidence = float(box.conf[0])
                        # 使用预测置信度的熵作为信息量指标
                        # 置信度接近0.5时信息量最大
                        uncertainty = -confidence * np.log(confidence + 1e-8) - \
                                     (1 - confidence) * np.log(1 - confidence + 1e-8)
                        uncertainties.append(uncertainty)
        
        # 返回平均不确定性（归一化到0-1范围）
        if uncertainties:
            avg_uncertainty = np.mean(uncertainties)
            # 熵的最大值是ln(2) ≈ 0.693，归一化
            return min(avg_uncertainty / 0.693, 1.0)
        return 0.5
    
    def calculate_diversity(self):
        # 计算数据多样性 - 基于类别分布和场景差异
        # 多样性越高表示数据覆盖的场景越丰富
        if not self.data:
            return 0.0
        
        # 1. 类别多样性：统计不同类别的数量
        class_counts = {}
        for item in self.data:
            if 'labels' in item and item['labels']:
                for label in item['labels']:
                    class_id = int(label.split()[0]) if isinstance(label, str) else label['class_id']
                    class_counts[class_id] = class_counts.get(class_id, 0) + 1
        
        # 使用香农熵计算类别多样性
        if class_counts:
            total = sum(class_counts.values())
            entropy = 0
            for count in class_counts.values():
                p = count / total
                entropy -= p * np.log(p)
            # 归一化到0-1（假设最大类别数为80，对应COCO数据集）
            max_entropy = np.log(80)
            class_diversity = min(entropy / max_entropy, 1.0)
        else:
            class_diversity = 0.5
        
        # 2. 场景多样性：基于图像特征的方差
        # 简化实现：使用图像数量的对数作为场景多样性的代理
        scene_diversity = min(np.log(len(self.data) + 1) / np.log(10000), 1.0)
        
        # 综合类别多样性和场景多样性
        return 0.6 * class_diversity + 0.4 * scene_diversity
    
    def calculate_loss(self):
        # 计算模型损失 - 基于模型在本地数据上的预测误差
        # 损失越小表示模型在该数据上表现越好，数据质量越高
        if not self.data:
            return 1.0
        
        # 随机采样部分数据进行评估
        import random
        sample_size = min(50, len(self.data))
        sample_data = random.sample(self.data, sample_size)
        
        total_loss = 0
        count = 0
        
        with torch.no_grad():
            for item in sample_data:
                image = self.preprocess_image(item['image'])
                results = self.model.predict(image)
                
                # 如果有真实标签，计算监督损失
                if 'labels' in item and item['labels']:
                    # 简化实现：使用预测置信度的平均值作为损失代理
                    # 实际应用中应该使用真实的损失函数（如IoU损失、分类损失等）
                    confidences = []
                    for result in results:
                        for box in result.boxes:
                            confidences.append(float(box.conf[0]))
                    
                    if confidences:
                        avg_confidence = np.mean(confidences)
                        # 置信度越高，损失越低
                        loss = 1 - avg_confidence
                    else:
                        loss = 1.0  # 没有检测到目标，损失最大
                else:
                    # 无标签数据：使用预测的不确定性作为损失
                    uncertainties = []
                    for result in results:
                        for box in result.boxes:
                            conf = float(box.conf[0])
                            # 置信度接近0.5时不确定性最大
                            uncertainty = 1 - abs(conf - 0.5) * 2
                            uncertainties.append(uncertainty)
                    
                    if uncertainties:
                        loss = np.mean(uncertainties)
                    else:
                        loss = 0.5
                
                total_loss += loss
                count += 1
        
        # 返回平均损失（归一化到0-1）
        if count > 0:
            avg_loss = total_loss / count
            return min(max(avg_loss, 0.0), 1.0)
        return 0.5
    
    def split_data(self):
        # 分离有标签和无标签数据
        labeled = []
        unlabeled = []
        for item in self.data:
            if 'labels' in item and item['labels']:
                labeled.append(item)
            else:
                unlabeled.append(item)
        return labeled, unlabeled
    
    def train_with_labels(self, data, epochs=5):
        # 使用有标签数据训练
        images = []
        labels = []
        with tqdm(data, desc=f"Client {self.client_id} Training (Labeled)", unit="image") as pbar:
            for item in pbar:
                images.append(item['image'])  # 使用图像路径，而不是预处理后的图像
                labels.append(item['labels'])
                pbar.set_postfix({'Image': item['image'].split('/')[-1]})
        
        print(f"  Training with {len(images)} labeled samples for {epochs} epochs...")
        
        # 调试：检查前几个标签的内容
        if labels and labels[0]:
            print(f"  DEBUG: First sample labels: {labels[0][:3] if len(labels[0]) > 3 else labels[0]}")
            # 检查类别ID范围
            class_ids = []
            for label_list in labels[:5]:
                if label_list:
                    for label in label_list[:3]:
                        if isinstance(label, str):
                            try:
                                class_id = int(label.strip().split()[0])
                                class_ids.append(class_id)
                            except:
                                pass
            print(f"  DEBUG: Class IDs in first 5 samples: {class_ids}")
        
        # 训练前检查模型参数
        pre_state = self.model.state_dict()
        print(f"  Pre-training: Model has {len(pre_state)} parameters")
        
        # 如果模型被 fused 了，重新加载完整模型
        if len(pre_state) == 127:
            print("  Model was fused, reloading full model...")
            from models.yolov8 import YOLOv8
            new_model = YOLOv8()
            # 保存原始状态字典，用于恢复
            original_state = {k: v.clone() for k, v in pre_state.items()}
            # 尝试加载，但检测头参数可能会丢失
            new_model.load_state_dict(pre_state, strict=False)
            self.model = new_model
            pre_state = self.model.state_dict()
            print(f"  Model reloaded with {len(pre_state)} parameters")
            print(f"  Warning: Detection head params may be lost due to shape mismatch!")
        
        # 训练学生模型 - 增加epoch数
        self.model.train(data={'images': images, 'labels': labels}, epochs=epochs)
        
        # 训练后检查模型参数
        post_state = self.model.state_dict()
        print(f"  Post-training: Model has {len(post_state)} parameters")
        
        # 如果模型被 fused 了，重新加载完整模型
        if len(post_state) == 127:
            print("  Model was fused during training, reloading full model...")
            from models.yolov8 import YOLOv8
            new_model = YOLOv8()
            # 注意：这里使用的是训练后的fused模型状态，检测头参数可能已经丢失
            # 这是一个已知问题，暂时无法完全解决
            new_model.load_state_dict(post_state, strict=False)
            self.model = new_model
            print(f"  Model reloaded with {len(self.model.state_dict())} parameters")
            print(f"  Warning: Detection head params may be lost!")
        
        # 检查参数是否变化
        param_changed = False
        current_state = self.model.state_dict()
        for key in pre_state:
            if key in current_state:
                # 只比较浮点类型的参数
                if not torch.is_floating_point(pre_state[key]):
                    continue
                diff = torch.abs(pre_state[key] - current_state[key]).mean().item()
                if diff > 1e-6:
                    param_changed = True
                    print(f"  Parameter {key} changed by {diff:.6f}")
                    break
        
        if not param_changed:
            print("  Warning: No significant parameter change detected!")
        
        # 同步更新教师模型
        self.teacher_model.load_state_dict(self.model.state_dict(), strict=False)
    
    def preprocess_image(self, image_path):
        # 预处理图像
        from utils.data_utils import preprocess_image
        return preprocess_image(image_path)
