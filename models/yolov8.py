from ultralytics import YOLO
import torch
import os
import shutil
from pathlib import Path

class YOLOv8:
    def __init__(self):
        # 直接创建10类模型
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
        
        config_path = os.path.join(tempfile.gettempdir(), f'yolo_config_10class_init_{id(self)}.yaml')
        with open(config_path, 'w') as f:
            f.write(config_content)
        
        # 创建10类模型
        from ultralytics import YOLO
        self.model = YOLO(config_path)
        print(f"  Created 10-class YOLOv8 model with {len(self.model.model.state_dict())} parameters")
        
        # 加载预训练权重（从80类模型转移到10类模型）
        pretrained_model = YOLO('yolov8n.pt')
        pretrained_state = pretrained_model.model.state_dict()
        current_state = self.model.model.state_dict()
        
        # 复制匹配的参数
        copied_count = 0
        for key in pretrained_state:
            if key in current_state and pretrained_state[key].shape == current_state[key].shape:
                current_state[key] = pretrained_state[key].clone()
                copied_count += 1
        
        # 加载到当前模型
        self.model.model.load_state_dict(current_state)
        print(f"  Copied {copied_count} parameters from pretrained model")
        
        # 关键：确保所有参数的 requires_grad=True，否则训练不会更新权重
        for param in self.model.model.parameters():
            param.requires_grad = True
    
    def named_parameters(self):
        # 包装named_parameters方法
        return self.model.model.named_parameters()
    
    def parameters(self):
        # 包装parameters方法
        return self.model.model.parameters()
    
    def state_dict(self):
        # 获取完整的模型状态字典（包括BatchNorm层的running_mean等）
        return self.model.model.state_dict()
    
    def load_state_dict(self, state_dict, strict=False):
        # 包装load_state_dict方法，使用strict=False允许部分加载
        # 这可以处理不同版本YOLOv8模型之间的参数差异
        try:
            missing_keys, unexpected_keys = self.model.model.load_state_dict(state_dict, strict=strict)
            if missing_keys:
                print(f"Warning: Missing keys in state_dict: {len(missing_keys)} keys")
            if unexpected_keys:
                print(f"Warning: Unexpected keys in state_dict: {len(unexpected_keys)} keys")
            print("Model state_dict loaded successfully")
        except RuntimeError as e:
            # 处理形状不匹配的情况（例如类别数不同）
            print(f"Warning: Shape mismatch when loading state_dict: {e}")
            print("  Attempting to load only matching parameters...")
            
            # 获取当前模型的状态字典
            model_state = self.model.model.state_dict()
            
            # 过滤掉形状不匹配的参数
            filtered_state_dict = {}
            for key, value in state_dict.items():
                if key in model_state:
                    if value.shape == model_state[key].shape:
                        filtered_state_dict[key] = value
                    else:
                        print(f"  Skipping '{key}': checkpoint {value.shape} vs model {model_state[key].shape}")
                else:
                    print(f"  Skipping '{key}': not in model")
            
            # 加载过滤后的参数
            self.model.model.load_state_dict(filtered_state_dict, strict=False)
            print(f"  Loaded {len(filtered_state_dict)}/{len(state_dict)} parameters successfully")
    
    def train(self, data, epochs=1):
        """
        训练模型
        使用YOLOv8的训练流程，需要准备YOLO格式的数据集
        """
        print(f"Training model for {epochs} epochs...")
        
        # 准备数据
        images = data.get('images', [])
        labels = data.get('labels', [])
        
        if not images:
            print("No training data provided")
            return
        
        # 使用绝对路径创建临时目录
        import tempfile
        train_dir = tempfile.mkdtemp(prefix='yolo_train_')
        print(f"  Using temp directory: {train_dir}")
        
        try:
            # 创建YOLO格式数据集结构
            images_dir = os.path.join(train_dir, 'images', 'train')
            labels_dir = os.path.join(train_dir, 'labels', 'train')
            os.makedirs(images_dir, exist_ok=True)
            os.makedirs(labels_dir, exist_ok=True)
            
            # 复制图像和标签
            valid_count = 0
            for idx, (img_path, label_list) in enumerate(zip(images, labels)):
                if not os.path.exists(img_path):
                    print(f"  Warning: Image not found: {img_path}")
                    continue
                
                # 复制图像
                img_name = f"{idx:06d}.jpg"
                dst_img = os.path.join(images_dir, img_name)
                shutil.copy(img_path, dst_img)
                
                # 写入标签 - 类别ID已经是YOLO格式(0-9)，直接使用
                label_name = f"{idx:06d}.txt"
                dst_label = os.path.join(labels_dir, label_name)
                with open(dst_label, 'w') as f:
                    for label in label_list:
                        if isinstance(label, str):
                            # 直接使用标签，不需要转换
                            f.write(label.strip() + '\n')
                
                valid_count += 1
            
            if valid_count == 0:
                print("No valid training data")
                return
            
            print(f"  Prepared {valid_count} training samples")
            print(f"  Images dir exists: {os.path.exists(images_dir)}")
            print(f"  Labels dir exists: {os.path.exists(labels_dir)}")
            
            # 调试：检查前几个标签文件的内容
            label_files = os.listdir(labels_dir)[:3]
            for lf in label_files:
                lf_path = os.path.join(labels_dir, lf)
                with open(lf_path, 'r') as f:
                    content = f.read().strip()
                    print(f"  Label file {lf}: {content[:100] if content else '(empty)'}")
            
            # 创建data.yaml - 使用绝对路径
            yaml_path = os.path.join(train_dir, 'data.yaml')
            with open(yaml_path, 'w') as f:
                f.write(f"path: {train_dir}\n")
                f.write("train: images/train\n")
                f.write("val: images/train\n")  # 使用训练集作为验证集
                f.write("nc: 10\n")  # BDD100K有10个类别
                f.write("names: ['pedestrian', 'rider', 'car', 'truck', 'bus', 'train', 'motorcycle', 'bicycle', 'traffic light', 'traffic sign']\n")
            
            print(f"  data.yaml created at: {yaml_path}")
            
            # 保存训练前的参数用于比较
            pre_train_param = None
            pre_model_id = id(self.model)
            for name, param in self.model.named_parameters():
                pre_train_param = param.clone().detach()
                break
            
            # 训练模型 - 使用YOLOv8的train方法
            print(f"  Starting YOLOv8 training...")
            print(f"  Pre-training model ID: {pre_model_id}")
            try:
                # 确保overrides字典存在并包含model键
                if not hasattr(self.model, 'overrides'):
                    self.model.overrides = {}
                if 'model' not in self.model.overrides:
                    self.model.overrides['model'] = 'yolov8n.pt'
                
                # 直接使用YOLOv8的train方法
                # 注意：训练后模型类别数会变成data.yaml中指定的10类
                # 使用更保守的学习率和其他参数避免NaN
                import torch
                
                # 检查是否有足够的样本
                if valid_count < 4:
                    print(f"  Warning: Too few samples ({valid_count}), skipping training")
                    return
                
                # 保存训练前的完整状态字典
                pre_train_state = self.model.model.state_dict()
                print(f"  Pre-training state dict has {len(pre_train_state)} parameters")
                
                # YOLOv8的train()方法会创建一个新的模型对象
                # 所以我们需要在训练前保存模型引用，训练后恢复权重
                original_model = self.model
                original_model_state = self.model.model.state_dict() if hasattr(self.model, 'model') else None
                
                # 保存当前模型的权重到临时文件
                import tempfile
                temp_model_path = os.path.join(tempfile.gettempdir(), f'yolo_current_model_{id(self)}.pt')
                self.model.save(temp_model_path)
                print(f"  Saved current model to: {temp_model_path}")
                
                # 使用YOLOv8的Trainer API进行训练，这样可以更好地控制训练过程
                # 先创建一个新的YOLO对象，加载当前权重
                from ultralytics import YOLO
                temp_yolo = YOLO(temp_model_path)
                
                # 关键：确保所有参数的 requires_grad=True，否则训练不会更新权重
                print(f"  Setting requires_grad=True for all parameters...")
                for param in temp_yolo.model.parameters():
                    param.requires_grad = True
                
                # 验证设置是否成功
                grad_count = sum(1 for p in temp_yolo.model.parameters() if p.requires_grad)
                total_count = sum(1 for p in temp_yolo.model.parameters())
                print(f"  Parameters with requires_grad=True: {grad_count}/{total_count}")
                
                # 使用这个临时YOLO对象进行训练
                temp_yolo.train(
                    data=yaml_path,
                    epochs=epochs,
                    imgsz=640,
                    batch=min(8, valid_count),  # 减小batch size
                    verbose=True,
                    exist_ok=True,
                    patience=0,
                    save=False,
                    plots=False,
                    device='cpu',
                    lr0=0.001,   # 降低学习率以稳定训练
                    lrf=0.01,   # 降低最终学习率比例
                    warmup_epochs=3.0,  # 增加warmup epoch数以稳定训练
                    warmup_momentum=0.8,
                    box=7.5,
                    cls=0.5,
                    dfl=1.5,
                    nbs=64,  # nominal batch size
                    workers=0,  # 避免多进程问题
                    optimizer='SGD',  # 使用SGD优化器
                    momentum=0.937,
                    weight_decay=0.0005,
                    label_smoothing=0.0
                )
                
                # 训练后，temp_yolo 包含训练后的模型（但仍然是80类结构）
                print(f"  Training completed. Original model has {len(temp_yolo.model.state_dict())} parameters")
                
                # 创建一个新的10类模型
                print(f"  Creating new 10-class YOLOv8 model...")
                from ultralytics import YOLO
                import tempfile
                
                # 创建10类模型的配置
                import yaml
                
                # 创建临时配置文件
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
                
                config_path = os.path.join(tempfile.gettempdir(), f'yolo_config_10class_{id(self)}.yaml')
                with open(config_path, 'w') as f:
                    f.write(config_content)
                
                # 创建10类模型
                new_yolo = YOLO(config_path)
                print(f"  Created new 10-class model with {len(new_yolo.model.state_dict())} parameters")
                
                # 复制训练后的权重（只复制backbone和neck部分）
                print(f"  Copying trained weights to 10-class model...")
                trained_state = temp_yolo.model.state_dict()
                new_state = new_yolo.model.state_dict()
                
                copied_count = 0
                for key in trained_state:
                    if key in new_state and trained_state[key].shape == new_state[key].shape:
                        new_state[key] = trained_state[key].clone()
                        copied_count += 1
                
                # 加载到新模型
                new_yolo.model.load_state_dict(new_state)
                print(f"  Copied {copied_count} parameters to 10-class model")
                
                # 验证新模型的类别数
                # 检查检测头的权重形状
                for key in new_state:
                    if 'model.22.cv3' in key and key.endswith('.2.weight'):
                        nc = new_state[key].shape[0]
                        print(f"  New model detection head shape: {new_state[key].shape} (nc={nc})")
                        break
                
                # 使用新的10类模型
                self.model = new_yolo
                print(f"  Model updated to trained 10-class model (unfused)")
                
                # 检查训练后模型对象
                post_model_id = id(self.model)
                print(f"  Post-training model ID: {post_model_id}")
                
                # 检查训练后的状态字典
                # YOLOv8训练后，模型权重应该已经更新
                if hasattr(self.model, 'model') and hasattr(self.model.model, 'state_dict'):
                    post_train_state = self.model.model.state_dict()
                else:
                    # 备用方案：尝试直接获取state_dict
                    post_train_state = self.model.state_dict()
                    print(f"  Warning: Using fallback state_dict method")
                
                print(f"  Post-training state dict has {len(post_train_state)} parameters")
                
                # 注意：模型结构已经从80类变为10类，检测头权重形状不同
                # 只比较 backbone 和 neck 部分的参数（这些部分形状相同）
                param_changed_count = 0
                total_diff = 0.0
                compared_count = 0
                for key in pre_train_state:
                    if key in post_train_state:
                        # 只比较形状相同的参数（backbone和neck）
                        if pre_train_state[key].shape == post_train_state[key].shape:
                            compared_count += 1
                            # 只比较浮点类型的参数
                            if not torch.is_floating_point(pre_train_state[key]):
                                continue
                            diff = torch.abs(pre_train_state[key] - post_train_state[key]).mean().item()
                            if diff > 1e-7:
                                param_changed_count += 1
                                total_diff += diff
                
                print(f"  Backbone/Neck parameters compared: {compared_count}")
                print(f"  Parameters changed: {param_changed_count}/{compared_count}")
                if param_changed_count > 0:
                    print(f"  Average parameter change: {total_diff/param_changed_count:.6f}")
                else:
                    print(f"  Warning: No backbone/neck parameters changed significantly!")
                
            except Exception as e:
                print(f"  Training error: {e}")
                import traceback
                traceback.print_exc()
                raise
            
            # 检查参数是否更新（由于模型结构改变，跳过直接比较）
            post_train_param = None
            for name, param in self.model.named_parameters():
                post_train_param = param.clone().detach()
                break
            
            if post_train_param is not None:
                print(f"  Model updated successfully to 10-class structure")
                print(f"  First parameter shape: {post_train_param.shape}")
            
            # 注意：不要在这里调用 predict 进行验证，因为 predict 会 fuse 模型
            # 如果需要验证，请在调用方进行
            print(f"  Training completed (model unfused, {len(self.model.model.state_dict())} parameters)")
            
            # 额外检查：确保模型在返回前没有被 fuse
            final_check = len(self.model.model.state_dict())
            print(f"  Final check before return: {final_check} parameters")
            if final_check == 127:
                print("  WARNING: Model was fused before returning!")
            
        finally:
            # 注意：不要在这里清理临时目录，因为服务器微调还需要使用这些文件
            # 临时目录会在服务器微调完成后清理
            # 保存临时目录路径，以便后续清理
            self._last_train_dir = train_dir
            print(f"  Temp directory preserved for server fine-tuning: {train_dir}")
    
    def cleanup_last_train_dir(self):
        """清理上次训练的临时目录"""
        if hasattr(self, '_last_train_dir') and self._last_train_dir:
            import shutil
            if os.path.exists(self._last_train_dir):
                try:
                    shutil.rmtree(self._last_train_dir)
                    print(f"  Cleaned up temp directory: {self._last_train_dir}")
                except Exception as e:
                    print(f"  Warning: Failed to clean up temp directory: {e}")
            self._last_train_dir = None
    
    def predict(self, data, conf=0.25):
        # 预测，设置verbose=False减少输出
        # 注意：YOLOv8的predict会自动fuse模型，但这是正常的，fused模型预测更快
        return self.model.predict(data, conf=conf, verbose=False)
    
    def evaluate(self, data):
        # 评估
        return self.model.val(data=data)
    
    def save(self, path):
        # 保存模型为YOLOv8格式的.pt文件
        import torch
        import os
        
        # 创建保存目录
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        # 获取当前模型的状态字典
        current_state = self.model.model.state_dict()
        param_count = len(current_state)
        
        # 从状态字典中推断类别数
        nc = 80
        for key in current_state.keys():
            if 'model.22.cv3' in key and key.endswith('.2.weight'):
                nc = current_state[key].shape[0]
                print(f"  DEBUG: Found {key} with shape {current_state[key].shape}")
                break
        
        print(f"  Saving model ({param_count} parameters, {nc} classes) to {path}")
        
        # 保存完整的模型状态字典
        torch.save({
            'model': current_state,
            'nc': nc,
            'date': None,
            'version': '1.0',
            'license': 'MIT',
            'docs': None
        }, path)
        print(f"  Model saved successfully")
        
    def load(self, path):
        # 加载YOLOv8格式的.pt文件
        import torch
        try:
            # 尝试加载我们保存的格式
            checkpoint = torch.load(path, map_location='cpu', weights_only=False)
            if isinstance(checkpoint, dict) and 'model' in checkpoint:
                # 检查保存的类别数
                nc = checkpoint.get('nc', 80)
                print(f"  Loading model with {nc} classes from {path}")
                
                if nc == 10:
                    # 10类模型，直接使用状态字典加载
                    # 由于YOLOv8的模型结构在10类和80类之间不同，我们需要特殊处理
                    print(f"  Loading 10-class model state dict ({len(checkpoint['model'])} parameters)")
                    
                    # 直接使用load_state_dict方法，它会处理形状不匹配
                    missing_keys, unexpected_keys = self.model.model.load_state_dict(checkpoint['model'], strict=False)
                    if missing_keys:
                        print(f"    Warning: Missing keys: {len(missing_keys)}")
                    if unexpected_keys:
                        print(f"    Warning: Unexpected keys: {len(unexpected_keys)}")
                    print(f"  10-class model loaded successfully")
                else:
                    # 80类模型，直接加载
                    self.model.model.load_state_dict(checkpoint['model'], strict=False)
                    print(f"  80-class model loaded from {path} ({len(checkpoint['model'])} parameters)")
            else:
                # 尝试使用 Ultralytics 的加载方法
                self.model = YOLO(path)
                print(f"Model loaded from {path} using Ultralytics YOLO")
        except Exception as e:
            print(f"Error loading model from {path}: {e}")
            import traceback
            traceback.print_exc()
            # 尝试使用 Ultralytics 的加载方法
            self.model = YOLO(path)
            print(f"Model loaded from {path} using Ultralytics YOLO (fallback)")
