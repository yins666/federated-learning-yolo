import os
import cv2

def load_data(data_dir, labeled):
    """
    加载数据
    :param data_dir: 数据目录
    :param labeled: 是否为有标签数据
    :return: 数据列表
    """
    data = []
    if not os.path.exists(data_dir):
        return data
    
    for filename in os.listdir(data_dir):
        if filename.endswith('.jpg') or filename.endswith('.png'):
            img_path = os.path.join(data_dir, filename)
            item = {'image': img_path}
            
            # 加载标签
            if labeled:
                label_path = os.path.join(data_dir, filename.replace('.jpg', '.txt').replace('.png', '.txt'))
                if os.path.exists(label_path):
                    with open(label_path, 'r') as f:
                        labels = f.readlines()
                    item['labels'] = labels
            
            data.append(item)
    
    return data

def preprocess_image(image_path):
    """
    预处理图像
    :param image_path: 图像路径
    :return: 预处理后的图像
    """
    img = cv2.imread(image_path)
    # 这里可以添加更多预处理步骤
    return img