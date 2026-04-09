import os
import shutil

def distribute_images():
    # 源目录和目标目录
    source_dir = "data/images/bdd100k_split1"
    client_dirs = [f"data/client_{i}" for i in range(5)]
    
    # 确保目标目录存在
    for client_dir in client_dirs:
        if not os.path.exists(client_dir):
            os.makedirs(client_dir)
    
    # 获取所有图片
    images = [f for f in os.listdir(source_dir) if f.endswith('.jpg') or f.endswith('.png')]
    total_images = len(images)
    print(f"Total images: {total_images}")
    
    # 计算每个客户端分配的图片数量
    images_per_client = total_images // 5
    print(f"Images per client: {images_per_client}")
    
    # 分配图片
    for i, client_dir in enumerate(client_dirs):
        start_idx = i * images_per_client
        end_idx = (i + 1) * images_per_client if i < 4 else total_images
        
        client_images = images[start_idx:end_idx]
        print(f"Client {i} gets {len(client_images)} images")
        
        # 复制图片到客户端目录
        for img in client_images:
            src_path = os.path.join(source_dir, img)
            dst_path = os.path.join(client_dir, img)
            shutil.copy2(src_path, dst_path)
    
    print("Image distribution completed!")

if __name__ == "__main__":
    distribute_images()