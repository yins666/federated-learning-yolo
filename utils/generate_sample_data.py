import os
import cv2
import numpy as np

def generate_sample_image(output_path):
    """
    生成示例图像
    :param output_path: 输出路径
    """
    # 创建一个黑色背景
    img = np.zeros((416, 416, 3), dtype=np.uint8)
    
    # 绘制一个简单的车辆
    cv2.rectangle(img, (150, 250), (250, 350), (0, 255, 0), 2)
    
    # 保存图像
    cv2.imwrite(output_path, img)

def generate_sample_label(output_path, class_id=2):  # 2 is car in COCO
    """
    生成示例标签
    :param output_path: 输出路径
    :param class_id: 类别ID
    """
    # YOLO格式: class_id x_center y_center width height (normalized)
    x_center = 0.5
    y_center = 0.75
    width = 0.24
    height = 0.24
    
    with open(output_path, 'w') as f:
        f.write(f"{class_id} {x_center} {y_center} {width} {height}")

def main():
    # 创建服务器端标注数据
    server_data_dir = 'data/server_data'
    for i in range(5):
        img_path = os.path.join(server_data_dir, f'image_{i}.jpg')
        label_path = os.path.join(server_data_dir, f'image_{i}.txt')
        generate_sample_image(img_path)
        generate_sample_label(label_path)
    
    # 创建客户端无标签数据
    for client_id in range(5):
        client_data_dir = f'data/client_{client_id}'
        for i in range(10):
            img_path = os.path.join(client_data_dir, f'image_{i}.jpg')
            generate_sample_image(img_path)

if __name__ == "__main__":
    main()