from fl_framework.server import Server
from fl_framework.client import Client
from models.yolov8 import YOLOv8
from utils.data_utils import load_data
from utils.evaluation import evaluate_model, save_evaluation_results
from utils.visualization import TrainingVisualizer, visualize_round_results
import numpy as np
from tqdm import tqdm
import os

# ==================== 调试模式配置 ====================
DEBUG_MODE = False  # 设置为 True 启用调试模式，False 启用完整训练

# 调试模式参数
DEBUG_SERVER_SAMPLES = 100     # 服务器端样本数
DEBUG_CLIENT_SAMPLES = 100     # 每个客户端样本数
DEBUG_SERVER_EPOCHS = 10       # 服务器预训练轮数（增加到10轮以获得更好的效果）
DEBUG_CLIENT_EPOCHS = 5        # 客户端训练轮数（增加到5轮以获得更好的效果）
DEBUG_FED_ROUNDS = 5           # 联邦学习轮数（增加到5轮）

# 完整训练参数
FULL_SERVER_SAMPLES = None     # None 表示使用全部数据
FULL_CLIENT_SAMPLES = None     # None 表示使用全部数据
FULL_SERVER_EPOCHS = 10        # 服务器预训练轮数（增加到10轮）
FULL_CLIENT_EPOCHS = 5         # 客户端训练轮数（增加到5轮）
FULL_FED_ROUNDS = 10           # 联邦学习轮数
# ===================================================

def get_config():
    """获取当前模式的配置参数"""
    if DEBUG_MODE:
        print("=" * 60)
        print("DEBUG MODE ENABLED")
        print("=" * 60)
        return {
            'server_samples': DEBUG_SERVER_SAMPLES,
            'client_samples': DEBUG_CLIENT_SAMPLES,
            'server_epochs': DEBUG_SERVER_EPOCHS,
            'client_epochs': DEBUG_CLIENT_EPOCHS,
            'fed_rounds': DEBUG_FED_ROUNDS
        }
    else:
        print("=" * 60)
        print("FULL TRAINING MODE")
        print("=" * 60)
        return {
            'server_samples': FULL_SERVER_SAMPLES,
            'client_samples': FULL_CLIENT_SAMPLES,
            'server_epochs': FULL_SERVER_EPOCHS,
            'client_epochs': FULL_CLIENT_EPOCHS,
            'fed_rounds': FULL_FED_ROUNDS
        }

def limit_data(data, max_samples):
    """限制数据样本数量"""
    if max_samples is None or max_samples <= 0:
        return data
    return data[:min(max_samples, len(data))]

def main():
    # 获取配置
    config = get_config()
    
    # 初始化可视化器
    visualizer = TrainingVisualizer(save_dir='results/visualization')
    
    # 初始化服务器
    server = Server()
    
    # 加载服务器端少量标注数据（使用COCO格式）
    server_data_full = load_data_from_coco_json('data/server_data/bdd100k_split2.json', 'data/server_data/bdd100k_split2', labeled=True)
    # 限制服务器数据样本数
    server_data = limit_data(server_data_full, config['server_samples'])
    print(f"Server data: {len(server_data)} samples")
    
    # 第一阶段：服务器预训练
    print("\n=== 第一阶段：服务器预训练 ===")
    server.pretrain(server_data, epochs=config['server_epochs'], visualizer=visualizer)
    
    # 获取预训练好的全局模型
    pretrained_model = server.get_global_model()
    print("Pretrained model ready for distribution to clients")
    
    # 初始化客户端，使用预训练好的模型作为初始模型
    clients = []
    for i in range(5):  # 假设有5个车辆客户端
        client_dir = f'data/client_{i}'
        
        # 加载10%有标签数据 (train.json)
        labeled_data = []
        train_json_path = os.path.join(client_dir, 'train.json')
        if os.path.exists(train_json_path):
            # 从train.json加载有标签数据
            labeled_data_full = load_data_from_coco_json(train_json_path, client_dir, labeled=True)
            # 如果client_samples为None，使用全部数据；否则各取一半
            labeled_limit = config['client_samples'] // 2 if config['client_samples'] is not None else None
            labeled_data = limit_data(labeled_data_full, labeled_limit)
            print(f"Client {i}: Loaded {len(labeled_data)} labeled samples from train.json")
        
        # 加载90%无标签数据 (val.json)
        unlabeled_data = []
        val_json_path = os.path.join(client_dir, 'val.json')
        if os.path.exists(val_json_path):
            # 从val.json加载无标签数据（移除标签信息）
            unlabeled_data_full = load_data_from_coco_json(val_json_path, client_dir, labeled=False)
            # 如果client_samples为None，使用全部数据；否则各取一半
            unlabeled_limit = config['client_samples'] // 2 if config['client_samples'] is not None else None
            unlabeled_data = limit_data(unlabeled_data_full, unlabeled_limit)
            print(f"Client {i}: Loaded {len(unlabeled_data)} unlabeled samples from val.json")
        
        # 合并数据：有标签 + 无标签
        client_data = labeled_data + unlabeled_data
        
        if not client_data:
            print(f"Warning: No data found for client {i}")
            continue
        
        print(f"Client {i}: {len(labeled_data)} labeled, {len(unlabeled_data)} unlabeled (Total: {len(client_data)})")
        
        # 创建客户端模型，并加载预训练好的模型参数
        client_model = YOLOv8()
        client_model.load_state_dict(pretrained_model.state_dict(), strict=False)
        client = Client(client_id=i, model=client_model, data=client_data)
        clients.append(client)
        print(f"Client {i} initialized with pretrained model")
    
    print("All clients initialized with pretrained model")
    
    # 第二阶段：联邦半监督循环
    print("\n=== 第二阶段：联邦半监督循环 ===")
    total_rounds = config['fed_rounds']  # 使用配置的联邦学习轮数
    with tqdm(range(total_rounds), desc="Training Progress", unit="round") as pbar:
        for round in pbar:
            current_round = round + 1
            pbar.set_postfix({'Round': current_round})
            
            # 服务器广播模型
            global_model = server.get_global_model()
            
            # 客户端本地训练
            client_updates = []
            client_contributions = []
            for client_id, client in enumerate(clients):
                print(f"\n  Training client {client_id}...")
                try:
                    client.set_model(global_model)
                    contribution = client.train(labeled_epochs=config['client_epochs'], unlabeled_epochs=config['client_epochs'])
                    client_updates.append(client.get_model())
                    client_contributions.append(contribution)
                    print(f"  Client {client_id} training completed")
                except Exception as e:
                    print(f"  Error training client {client_id}: {e}")
                    import traceback
                    traceback.print_exc()
                    # 如果训练失败，使用当前全局模型作为更新
                    client_updates.append(global_model)
                    client_contributions.append(0.0)
            
            # 服务器聚合模型
            server.aggregate(client_updates, client_contributions)
            
            # 服务器微调
            server.fine_tune(server_data, epochs=1)
            
            # 评估模型性能（使用mAP计算）
            print(f"\nEvaluating model for round {current_round}...")
            metrics = evaluate_model(server.get_global_model(), server_data)
            
            # 打印评估结果
            print(f"Round {current_round} Evaluation Results:")
            print(f"  mAP@0.5: {metrics['mAP50']:.4f}")
            print(f"  mAP@0.75: {metrics['mAP75']:.4f}")
            print(f"  mAP@0.5:0.95: {metrics['mAP50_95']:.4f}")
            
            # 保存评估结果
            save_evaluation_results(metrics, current_round)
            
            # 更新可视化器
            visualizer.add_round_metrics(current_round, metrics, client_contributions)
            
            # 更新进度条
            pbar.set_postfix({
                'Round': current_round, 
                'mAP50': f"{metrics['mAP50']:.4f}",
                'mAP75': f"{metrics['mAP75']:.4f}"
            })
            
            # 更新全局模型并保存到本地
            global_model = server.get_global_model()
            save_global_model(global_model, current_round)
            
            # 每轮可视化部分检测结果
            visualize_round_results(server.get_global_model(), server_data, current_round)
    
    # 生成所有可视化图表
    print("\n" + "="*60)
    print("Generating visualization plots...")
    visualizer.generate_all_plots()
    print("="*60)


def save_global_model(model, round_num):
    """
    保存全局模型到本地（YOLOv8格式.pt文件）
    
    Args:
        model: 全局模型
        round_num: 当前轮次
    """
    # 创建保存目录
    save_dir = 'models/global'
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    # 保存为YOLOv8格式的.pt文件
    save_path = os.path.join(save_dir, f'global_model_round_{round_num}.pt')
    model.save(save_path)
    print(f"\nGlobal model saved to {save_path}")
    
    # 同时保存为最新模型
    latest_path = os.path.join(save_dir, 'global_model_latest.pt')
    model.save(latest_path)
    print(f"Global model (latest) saved to {latest_path}")


def load_data_from_coco_json(json_path, image_dir, labeled=True):
    """
    从COCO格式的JSON文件加载数据
    
    Args:
        json_path: JSON文件路径
        image_dir: 图像目录
        labeled: 是否加载标签
    
    Returns:
        数据列表
    """
    import json
    import os
    
    data = []
    
    if not os.path.exists(json_path):
        return data
    
    with open(json_path, 'r') as f:
        coco_data = json.load(f)
    
    # 构建图像ID到标注的映射
    img_to_anns = {}
    if labeled and 'annotations' in coco_data:
        for ann in coco_data['annotations']:
            img_id = ann['image_id']
            if img_id not in img_to_anns:
                img_to_anns[img_id] = []
            img_to_anns[img_id].append(ann)
    
    # 加载图像数据
    for img_info in coco_data.get('images', []):
        img_id = img_info['id']
        img_filename = img_info['file_name']
        # 尝试两种路径：直接放在image_dir下 或 放在image_dir/images/下
        img_path = os.path.join(image_dir, img_filename)
        if not os.path.exists(img_path):
            # 尝试images子目录
            img_path = os.path.join(image_dir, 'images', img_filename)
        
        item = {'image': img_path}
        
        # 如果有标签，添加标签信息
        if labeled and img_id in img_to_anns:
            labels = []
            # 获取图像尺寸用于归一化
            img_width = img_info.get('width', 1280)  # 默认1280
            img_height = img_info.get('height', 720)  # 默认720
            
            # BDD100K类别映射到0-9（YOLO格式）
            # BDD100K类别: 1=pedestrian, 2=rider, 3=car, 4=truck, 5=bus, 6=train, 7=motorcycle, 8=bicycle, 9=traffic light, 10=traffic sign
            # YOLO类别: 0=pedestrian, 1=rider, 2=car, 3=truck, 4=bus, 5=train, 6=motorcycle, 7=bicycle, 8=traffic light, 9=traffic sign
            bdd_to_yolo = {
                1: 0,   # pedestrian -> 0
                2: 1,   # rider -> 1
                3: 2,   # car -> 2
                4: 3,   # truck -> 3
                5: 4,   # bus -> 4
                6: 5,   # train -> 5
                7: 6,   # motorcycle -> 6
                8: 7,   # bicycle -> 7
                9: 8,   # traffic light -> 8
                10: 9   # traffic sign -> 9
            }
            
            for ann in img_to_anns[img_id]:
                # 转换为YOLO格式（归一化坐标）
                bdd_class_id = ann['category_id']
                class_id = bdd_to_yolo.get(bdd_class_id, bdd_class_id - 1)  # 映射到YOLO类别(0-9)
                bbox = ann['bbox']  # [x, y, width, height] - COCO格式（绝对坐标）
                
                # 计算中心点（绝对坐标）
                x_center_abs = bbox[0] + bbox[2] / 2
                y_center_abs = bbox[1] + bbox[3] / 2
                width_abs = bbox[2]
                height_abs = bbox[3]
                
                # 归一化到0-1范围
                x_center = x_center_abs / img_width
                y_center = y_center_abs / img_height
                width = width_abs / img_width
                height = height_abs / img_height
                
                labels.append(f"{class_id} {x_center} {y_center} {width} {height}")
            item['labels'] = labels
        
        data.append(item)
    
    return data


if __name__ == "__main__":
    main()
