import json
import random
import os
import shutil
from collections import defaultdict

def stratified_split_coco(json_path, output_prefix, ratio):
    
    with open(json_path, 'r') as f:
        temp = json.load(f)
    total_imgs = len(temp['images'])

    size1 = int(total_imgs * ratio)
    size2 = total_imgs - size1
    split_sizes = [size1, size2]
    print(f"总图片数: {total_imgs}，将按比例 {ratio:.1%} / {1-ratio:.1%} 划分为 {size1} 和 {size2}")

    seed=42
    random.seed(seed)
    
    # 加载原始数据
    with open(json_path, 'r') as f:
        coco = json.load(f)
    
    images = coco['images']
    annotations = coco['annotations']
    categories = coco['categories']
    
    # 所有图片ID和文件名映射
    all_img_ids = [img['id'] for img in images]
    id_to_filename = {img['id']: img['file_name'] for img in images}
    total_imgs = len(all_img_ids)
    print(f"总图片数量 (images字段): {total_imgs}")
    
    # 构建有标注图片的映射
    img_to_cats = defaultdict(set)
    cat_to_imgs = defaultdict(list)
    for ann in annotations:
        img_id = ann['image_id']
        cat_id = ann['category_id']
        if cat_id not in img_to_cats[img_id]:
            img_to_cats[img_id].add(cat_id)
            cat_to_imgs[cat_id].append(img_id)
    
    annotated_img_ids = set(img_to_cats.keys())
    N_annotated = len(annotated_img_ids)
    N_unannotated = total_imgs - N_annotated
    print(f"有标注图片数: {N_annotated}, 无标注图片数: {N_unannotated}")
    
    # 计算子集1应包含的有标注图片数（按比例）
    annotated1_target = round(N_annotated * split_sizes[0] / total_imgs)
    annotated1_target = max(0, min(annotated1_target, N_annotated))
    annotated2_target = N_annotated - annotated1_target
    print(f"子集1应有标注图片目标: {annotated1_target}, 子集2应有标注图片目标: {annotated2_target}")
    
    # 对有标注图片进行分层采样
    def split_annotated(annotated_ids, cat_to_imgs, target1):
        # ...（分层采样函数，与之前相同，略作调整）...
        # 构建每个类别的图片列表（仅限于有标注的图片）
        cat_totals = {}
        available_imgs_per_cat = {}
        for cat_id, img_list in cat_to_imgs.items():
            cat_imgs = [img_id for img_id in img_list if img_id in annotated_ids]
            cat_totals[cat_id] = len(cat_imgs)
            available_imgs_per_cat[cat_id] = cat_imgs
        
        # 计算每个类别应分配给子集1的目标数
        target_counts = {}
        for cat_id, total in cat_totals.items():
            target_counts[cat_id] = round(total * target1 / N_annotated)
        
        # 按类别样本数升序处理
        sorted_cats = sorted(cat_totals.keys(), key=lambda c: cat_totals[c])
        
        # 打乱每个类别的图片顺序
        for cat_id in available_imgs_per_cat:
            random.shuffle(available_imgs_per_cat[cat_id])
        
        split1_set = set()
        split2_set = set()
        
        # 逐类别分配
        for cat_id in sorted_cats:
            target = target_counts[cat_id]
            if target <= 0:
                continue
            cat_imgs = available_imgs_per_cat[cat_id]
            selected = []
            for img_id in cat_imgs:
                if img_id not in split1_set and img_id not in split2_set:
                    selected.append(img_id)
                    if len(selected) == target:
                        break
            split1_set.update(selected)
        
        # 当前已分配的有标注图片
        assigned = split1_set | split2_set
        remaining_annotated = [img_id for img_id in annotated_ids if img_id not in assigned]
        
        # 还需要多少张给子集1
        need1 = target1 - len(split1_set)
        if need1 > 0:
            random.shuffle(remaining_annotated)
            split1_set.update(remaining_annotated[:need1])
            remaining_annotated = remaining_annotated[need1:]
        # 剩余全部给子集2
        split2_set.update(remaining_annotated)
        
        # 调整大小（以防万一）
        if len(split1_set) > target1:
            excess = list(split1_set - split2_set)
            random.shuffle(excess)
            move = excess[:len(split1_set)-target1]
            split1_set -= set(move)
            split2_set.update(move)
        
        # 最终检查
        assert len(split1_set) == target1, f"有标注子集1大小应为{target1}，实际为{len(split1_set)}"
        assert len(split2_set) == N_annotated - target1, f"有标注子集2大小应为{N_annotated-target1}，实际为{len(split2_set)}"
        
        return split1_set, split2_set
    
    # 执行分层采样
    annotated_split1, annotated_split2 = split_annotated(annotated_img_ids, cat_to_imgs, annotated1_target)
    
    # 处理无标注图片
    unannotated_list = list(set(all_img_ids) - annotated_img_ids)
    random.shuffle(unannotated_list)
    
    need_unannotated1 = split_sizes[0] - len(annotated_split1)
    need_unannotated2 = split_sizes[1] - len(annotated_split2)
    
    split1_ids = annotated_split1 | set(unannotated_list[:need_unannotated1])
    split2_ids = annotated_split2 | set(unannotated_list[need_unannotated1:need_unannotated1+need_unannotated2])
    
    # 最终大小检查
    assert len(split1_ids) == split_sizes[0], f"子集1大小应为{split_sizes[0]}，实际为{len(split1_ids)}"
    assert len(split2_ids) == split_sizes[1], f"子集2大小应为{split_sizes[1]}，实际为{len(split2_ids)}"
    
    # 构建子集数据
    split1_images = [img for img in images if img['id'] in split1_ids]
    split2_images = [img for img in images if img['id'] in split2_ids]
    
    split1_annotations = [ann for ann in annotations if ann['image_id'] in split1_ids]
    split2_annotations = [ann for ann in annotations if ann['image_id'] in split2_ids]
    
    base = {
        'info': coco.get('info', {}),
        'licenses': coco.get('licenses', []),
        'categories': categories
    }
    
    out1 = {**base, 'images': split1_images, 'annotations': split1_annotations}
    out2 = {**base, 'images': split2_images, 'annotations': split2_annotations}
    
    # 写入JSON文件
    path1 = f"{output_prefix}train.json"
    path2 = f"{output_prefix}val.json"
    with open(path1, 'w') as f:
        json.dump(out1, f)
    with open(path2, 'w') as f:
        json.dump(out2, f)
    
    print(f"\n已保存子集1标注文件到 {path1}")
    print(f"已保存子集2标注文件到 {path2}")
    
    # 打印各类别分布对比（仅针对有标注图片）
    print("\n有标注图片的类别分布对比（子集1 vs 子集2 vs 原始）:")
    cat_totals_orig = {cat_id: len(set(cat_to_imgs[cat_id])) for cat_id in cat_to_imgs}
    for cat_id in sorted(cat_totals_orig.keys()):
        orig = cat_totals_orig[cat_id]
        cnt1 = sum(1 for ann in split1_annotations if ann['category_id'] == cat_id)
        cnt2 = sum(1 for ann in split2_annotations if ann['category_id'] == cat_id)
        print(f"类别{cat_id}: 原始={orig}, 子集1={cnt1}({cnt1/orig*100:.1f}%), 子集2={cnt2}({cnt2/orig*100:.1f}%)")
