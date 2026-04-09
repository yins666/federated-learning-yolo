import torch
from tqdm import tqdm
import numpy as np

class Server:
    def __init__(self, load_latest=True):
        from models.yolov8 import YOLOv8
        import os
        
        self.global_model = YOLOv8()
        self.client_contributions = []
        
        # 尝试加载上次训练的最新模型
        if load_latest:
            latest_model_path = 'models/saved/global_model_latest.pt'
            if os.path.exists(latest_model_path):
                print(f"Loading latest global model from {latest_model_path}")
                try:
                    self.global_model.load(latest_model_path)
                    print("Latest global model loaded successfully")
                except Exception as e:
                    print(f"Warning: Failed to load latest model: {e}")
                    print("Using default YOLOv8n pretrained model")
            else:
                print("No previous model found, using default YOLOv8n pretrained model")
    
    def get_global_model(self):
        return self.global_model
    
    def _reload_model_after_fusion(self, original_state_dict=None):
        """在模型被 fused 后重新加载完整模型，正确处理10类和80类
        
        Args:
            original_state_dict: 评估前的完整状态字典（355参数），如果提供则直接使用
        """
        current_params = len(self.global_model.state_dict())
        if current_params != 127:
            return  # 模型没有被 fused，不需要重新加载
        
        print("  Model was fused, reloading full model...")
        
        # 如果有提供原始状态字典，创建新模型并加载（这是最佳方案）
        if original_state_dict is not None and len(original_state_dict) == 355:
            print(f"  Restoring from original state dict ({len(original_state_dict)} params)...")
            
            # 创建新的YOLOv8对象（未fused的完整模型）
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
            
            config_path = os.path.join(tempfile.gettempdir(), f'yolo_config_10class_{id(new_model)}.yaml')
            with open(config_path, 'w') as f:
                f.write(config_content)
            
            # 使用10类配置创建模型
            from ultralytics import YOLO
            new_model.model = YOLO(config_path)
            print(f"  Created 10-class model with {len(new_model.model.model.state_dict())} parameters")
            
            # 加载原始状态字典到新模型
            new_model.load_state_dict(original_state_dict, strict=False)
            print(f"  Model restored ({len(new_model.state_dict())} params)")
            
            # 替换全局模型
            self.global_model = new_model
            return
        
        # 如果没有提供原始状态字典，使用 fused 状态字典（会有检测头参数丢失的问题）
        print("  Warning: No original state dict provided, detection head params may be lost!")
        fused_state = self.global_model.state_dict()
        
        # 从状态字典中推断类别数
        nc = 80  # 默认80类
        for key in fused_state.keys():
            if 'model.22.cv3' in key and key.endswith('.2.weight'):
                nc = fused_state[key].shape[0]
                print(f"  Detected {nc} classes from fused model")
                break
        
        # 创建新的YOLOv8对象
        from models.yolov8 import YOLOv8
        new_model = YOLOv8()
        
        if nc == 10:
            print(f"  Loading 10-class fused state dict...")
            # 对于10类模型，检测头的形状不匹配，需要手动过滤
            new_state = new_model.model.model.state_dict()
            filtered_state = {}
            skipped_keys = []
            
            for key, value in fused_state.items():
                if key in new_state:
                    if new_state[key].shape == value.shape:
                        filtered_state[key] = value
                    else:
                        skipped_keys.append(key)
            
            # 加载过滤后的状态字典
            new_model.model.model.load_state_dict(filtered_state, strict=False)
            print(f"    Loaded {len(filtered_state)}/{len(fused_state)} parameters")
            print(f"    Skipped {len(skipped_keys)} shape-mismatched keys (detection head)")
            print(f"  10-class model reloaded ({len(new_model.state_dict())} params)")
        else:
            new_model.load_state_dict(fused_state, strict=False)
            print(f"  80-class model reloaded ({len(new_model.state_dict())} params)")
        
        self.global_model = new_model

    # 使用服务器端的标注数据进行监督学习
    def pretrain(self, data, epochs=2, visualizer=None):
        # 服务器预训练
        print(f"Server pretraining for {epochs} epochs...")
        
        # 检查数据是否有效
        if not data:
            print("No training data provided for pretraining")
            return
        
        # 准备训练数据
        images = []
        labels = []
        for item in data:
            if 'image' in item:
                images.append(item['image'])
                if 'labels' in item:
                    labels.append(item['labels'])
                else:
                    labels.append([])
        
        # 检查模型参数（在评估前，确保模型是完整的）
        pre_state = self.global_model.state_dict()
        print(f"Pre-training model has {len(pre_state)} parameters")
        
        # 保存评估前的完整状态字典，用于评估后恢复
        original_state_dict = {k: v.clone() for k, v in pre_state.items()}
        
        # 记录预训练前的模型性能
        # 注意：评估会 fuse 模型，所以先保存当前 mAP，然后重新加载完整模型
        pre_metrics = self.evaluate(data)
        pre_accuracy = pre_metrics.get('average_precision', 0.0)
        print(f"Pre-training mAP@0.5: {pre_metrics.get('mAP50', 0.0):.4f}")
        print(f"Pre-training mAP@0.75: {pre_metrics.get('mAP75', 0.0):.4f}")
        
        # 评估后模型会被 fused，使用原始状态字典重新加载完整模型
        self._reload_model_after_fusion(original_state_dict)
        
        # 调用YOLOv8模型的训练方法（带进度条）
        print(f"\nStarting training for {epochs} epochs...")
        with tqdm(range(epochs), desc="Server Pre-training", unit="epoch") as pbar:
            for epoch in pbar:
                current_epoch = epoch + 1
                pbar.set_postfix({'Epoch': f'{current_epoch}/{epochs}'})
                
                # 训练一个epoch
                self.global_model.train(data={'images': images, 'labels': labels}, epochs=1)
                
                # 可选：每轮评估并显示当前mAP
                # 注意：评估会 fuse 模型，所以评估后需要重新加载完整模型
                if current_epoch < epochs:
                    # 保存当前状态字典
                    current_state = self.global_model.state_dict()
                    current_state_dict = {k: v.clone() for k, v in current_state.items()}
                    
                    temp_metrics = self.evaluate(data)
                    pbar.set_postfix({
                        'Epoch': f'{current_epoch}/{epochs}',
                        'mAP50': f"{temp_metrics.get('mAP50', 0.0):.4f}"
                    })
                    # 评估后使用保存的状态字典重新加载完整模型
                    self._reload_model_after_fusion(current_state_dict)
        
        print("\nTraining completed!")
        
        # 保存训练后的状态字典
        final_state = self.global_model.state_dict()
        final_state_dict = {k: v.clone() for k, v in final_state.items()}
        
        # 记录预训练后的模型性能
        post_metrics = self.evaluate(data)
        post_accuracy = post_metrics.get('average_precision', 0.0)
        print(f"Post-training mAP@0.5: {post_metrics.get('mAP50', 0.0):.4f}")
        print(f"Post-training mAP@0.75: {post_metrics.get('mAP75', 0.0):.4f}")
        
        # 注意：评估后模型会被 fused（127参数），但我们需要完整模型（355参数）
        # 使用训练后的状态字典重新加载完整模型
        self._reload_model_after_fusion(final_state_dict)
        
        # 检查模型参数数量
        state_dict = self.global_model.state_dict()
        print(f"Post-training model has {len(state_dict)} parameters")
        
        # 计算模型优化情况
        improvement = post_accuracy - pre_accuracy
        if pre_accuracy > 0:
            print(f"Model improvement: {improvement:.4f} ({improvement/pre_accuracy*100:.2f}%)")
        else:
            print(f"Model improvement: {improvement:.4f}")
        
        # 如果提供了可视化器，记录预训练指标
        if visualizer:
            visualizer.add_pretrain_metrics(pre_accuracy, post_accuracy)
        
        # 保存预训练好的模型
        import os
        if not os.path.exists('models/saved'):
            os.makedirs('models/saved')
        
        # 保存为YOLOv8格式的.pt文件
        save_path = 'models/saved/pretrained_model.pt'
        self.global_model.save(save_path)
        print(f"Pretrained model saved to {save_path}")
        
        print("Server pretraining completed")
    
    def fine_tune(self, data, epochs=1):
        # 服务器微调
        print(f"Server fine-tuning for {epochs} epoch...")
        
        # 检查数据是否有效
        if not data:
            print("No training data provided for fine-tuning")
            return
        
        # 准备训练数据
        images = []
        labels = []
        labeled_count = 0
        for item in data:
            if 'image' in item:
                images.append(item['image'])
                if 'labels' in item and item['labels']:
                    labels.append(item['labels'])
                    labeled_count += 1
                else:
                    labels.append([])
        
        print(f"  Server fine-tuning with {labeled_count} labeled samples out of {len(images)} total samples")
        
        # 使用服务器端的标注数据对聚合后的模型进行微调
        # 调用YOLOv8模型的训练方法
        if labeled_count > 0:
            self.global_model.train(data={'images': images, 'labels': labels}, epochs=epochs)
            print("Server fine-tuning completed")
            
            # 微调完成后，清理客户端训练的临时目录
            self.global_model.cleanup_last_train_dir()
        else:
            print("Warning: No labeled data for server fine-tuning, skipping...")
    
    def aggregate(self, client_models, client_contributions=None):
        # 基于数据质量的加权聚合
        if client_contributions:
            # 使用客户端提供的贡献指标
            weights = np.array(client_contributions)
        else:
            # 否则使用默认评估方法
            weights = np.array(self.evaluate_client_contributions(client_models))
        
        # 检查权重是否有效
        if np.isnan(weights).any() or np.sum(weights) == 0:
            print("Warning: Invalid weights detected, using equal weights")
            weights = np.ones(len(client_models)) / len(client_models)
        
        # 归一化权重
        weights = weights / np.sum(weights)
        print(f"Aggregation weights (normalized): {[f'{w:.4f}' for w in weights]}")
        
        # 参数聚合
        print("Aggregating models...")
        
        # 获取客户端模型的状态字典
        client_states = [model.state_dict() for model in client_models]
        print(f"  Number of client models: {len(client_states)}")
        for i, cs in enumerate(client_states):
            print(f"    Client {i}: {len(cs)} parameters")
        
        # 检查客户端模型类别数
        def get_model_nc(m, name="model"):
            try:
                if hasattr(m, 'model') and hasattr(m.model, 'model'):
                    # 检查访问前模型的参数数量
                    pre_params = len(m.model.model.state_dict())
                    print(f"    DEBUG {name}: Before accessing model: {pre_params} parameters")
                    state_dict = m.model.model.state_dict()
                    post_params = len(state_dict)
                    print(f"    DEBUG {name}: After accessing model: {post_params} parameters")
                    for key in state_dict.keys():
                        if 'model.22.cv3' in key and key.endswith('.2.weight'):
                            return state_dict[key].shape[0]
            except Exception as e:
                print(f"    DEBUG {name}: Error: {e}")
                pass
            return 80
        
        first_client_nc = get_model_nc(client_models[0])
        print(f"  Client model classes: {first_client_nc}")
        
        # 获取全局模型类别数
        global_nc = get_model_nc(self.global_model)
        print(f"  Global model classes: {global_nc}")
        
        # 如果客户端模型类别数与全局模型不同，切换到客户端模型结构
        if first_client_nc != global_nc:
            print(f"  Switching global model from {global_nc} to {first_client_nc} classes")
            # 创建新的YOLOv8模型（10类）
            from models.yolov8 import YOLOv8
            new_model = YOLOv8()
            # 加载第一个客户端模型的状态字典
            new_model.load_state_dict(client_models[0].state_dict(), strict=False)
            self.global_model = new_model
            print(f"  Global model replaced with {first_client_nc}-class model")
        
        # 获取全局模型的状态字典
        global_state = self.global_model.state_dict()
        print(f"  Global model has {len(global_state)} parameters")
        
        # 初始化聚合后的状态字典
        aggregated_state = {}
        
        # 对每个参数进行加权聚合
        for key in global_state.keys():
            # 计算加权平均
            weighted_sum = None
            for i, client_state in enumerate(client_states):
                if key in client_state:
                    if weighted_sum is None:
                        weighted_sum = weights[i] * client_state[key]
                    else:
                        weighted_sum += weights[i] * client_state[key]
            
            if weighted_sum is not None:
                aggregated_state[key] = weighted_sum
            else:
                # 如果客户端模型中没有该参数，保留全局模型的参数
                aggregated_state[key] = global_state[key]
        
        # 加载聚合后的参数到全局模型
        self.global_model.load_state_dict(aggregated_state, strict=False)
        
        # 验证聚合是否成功
        new_state = self.global_model.state_dict()
        print(f"Aggregation completed. Model has {len(new_state)} parameters")
        
        # 检查参数是否变化
        param_changed = False
        for key in global_state:
            if key in new_state:
                # 跳过非浮点类型的参数（如num_batches_tracked）
                if not torch.is_floating_point(global_state[key]):
                    continue
                diff = torch.abs(global_state[key] - new_state[key]).mean().item()
                if diff > 1e-7:
                    param_changed = True
                    print(f"  Parameter {key} changed by {diff:.6f}")
                    break
        
        if not param_changed:
            print("  Warning: No significant parameter change after aggregation!")
        
        # 保存客户端贡献历史
        self.client_contributions.append(weights.tolist())
    
    def evaluate_client_contributions(self, client_models):
        # 从信息量、多样性、损失值三个维度评估
        contributions = []
        for model in client_models:
            # 信息量评估：基于模型参数的方差
            info_score = self.calculate_information_score(model)
            
            # 多样性评估：基于与其他模型的差异
            diversity_score = self.calculate_diversity_score(model, client_models)
            
            # 损失值评估：基于模型在验证集上的表现
            loss_score = self.calculate_loss_score(model)
            
            # 综合评分
            total_score = 0.3 * info_score + 0.4 * diversity_score + 0.3 * loss_score
            contributions.append(total_score)
        
        # 归一化权重
        total = sum(contributions)
        if total == 0:
            return [1.0 / len(client_models) for _ in client_models]
        weights = [c / total for c in contributions]
        return weights
    
    def calculate_information_score(self, model):
        # 计算模型参数的方差作为信息量指标
        variances = []
        for param in model.parameters():
            if param.requires_grad:
                variances.append(param.var().item())
        return sum(variances) / len(variances) if variances else 0
    
    def calculate_diversity_score(self, model, client_models):
        # 计算模型与其他模型的平均差异作为多样性指标
        differences = []
        for other_model in client_models:
            if other_model != model:
                diff = 0
                for (name, param), (other_name, other_param) in zip(model.named_parameters(), other_model.named_parameters()):
                    if name == other_name:
                        diff += torch.norm(param - other_param).item()
                differences.append(diff)
        return sum(differences) / len(differences) if differences else 0
    
    def calculate_loss_score(self, model):
        # 这里需要实现基于验证集的损失计算
        # 暂时返回1.0作为默认值
        return 1.0
    
    def evaluate(self, data):
        # 评估模型性能
        from utils.evaluation import evaluate_model
        return evaluate_model(self.global_model, data)