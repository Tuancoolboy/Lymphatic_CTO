#!/usr/bin/env python3
"""
Script để convert data từ PNG+JSON/mask → NumpyData format cho CTO
Dùng TẤT CẢ 3 folders Human làm dataset
"""

import os
import cv2
import json
import numpy as np
from pathlib import Path

def load_json_mask(json_path):
    """Load mask từ JSON annotation"""
    if not os.path.exists(json_path):
        return None
    
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    height = data.get('imageHeight', 0)
    width = data.get('imageWidth', 0)
    if height == 0 or width == 0:
        return None
    
    mask = np.zeros((height, width), dtype=np.uint8)
    
    for shape in data.get('shapes', []):
        if shape['shape_type'] == 'polygon':
            points = np.array(shape['points'], dtype=np.int32)
            cv2.fillPoly(mask, [points], 1)
    
    return mask

def prepare_baseline_dataset():
    """Convert tất cả Human data sang NumpyData format"""
    
    # Paths
    annotated_dir = "data/annotated/Human"
    masks_dir = "data/masks/Human"
    output_dir = "data/Human_Baseline/NumpyData"
    
    # Tạo output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Lấy tất cả folders
    folders = sorted([f for f in os.listdir(annotated_dir) 
                     if os.path.isdir(os.path.join(annotated_dir, f))])
    
    print(f"📁 Tìm thấy {len(folders)} folders:")
    for f in folders:
        print(f"  - {f}")
    
    # Collect tất cả images và masks
    all_images = []
    all_masks = []
    all_filenames = []
    
    for folder in folders:
        folder_annotated = os.path.join(annotated_dir, folder)
        folder_masks = os.path.join(masks_dir, folder)
        
        # Lấy tất cả PNG files
        png_files = sorted([f for f in os.listdir(folder_annotated) 
                            if f.endswith('.png')])
        
        print(f"\n📂 Processing folder: {folder}")
        
        print(f"  Processing {len(png_files)} files...")
        for png_file in png_files:
            # Paths
            img_path = os.path.join(folder_annotated, png_file)
            json_path = os.path.join(folder_annotated, png_file.replace('.png', '.json'))
            mask_path = os.path.join(folder_masks, png_file.replace('.png', '_mask.png'))
            
            # Load image
            img = cv2.imread(img_path)
            if img is None:
                print(f"  ⚠️  Không đọc được: {img_path}")
                continue
            
            # Convert BGR → RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Load mask (ưu tiên mask file, nếu không có thì dùng JSON)
            mask = None
            if os.path.exists(mask_path):
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                if mask is not None:
                    mask = (mask > 0).astype(np.uint8)
            elif os.path.exists(json_path):
                mask = load_json_mask(json_path)
            
            if mask is None:
                print(f"  ⚠️  Không có mask cho: {png_file}")
                continue
            
            # Resize về 256x256 (CTO standard)
            img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask, (256, 256), interpolation=cv2.INTER_NEAREST)
            
            # Normalize image [0, 255] → [0, 1]
            img = img.astype(np.float32) / 255.0
            
            # Ensure mask is binary [0, 1]
            mask = (mask > 0).astype(np.uint8)
            
            # Store
            all_images.append(img)
            all_masks.append(mask)
            all_filenames.append(f"{folder}/{png_file}")
    
    # Convert to numpy arrays
    print(f"\n📦 Converting to numpy arrays...")
    all_images = np.array(all_images)  # (N, 256, 256, 3)
    all_masks = np.array(all_masks)     # (N, 256, 256)
    all_filenames = np.array(all_filenames)
    
    print(f"✅ Total samples: {len(all_images)}")
    print(f"   Images shape: {all_images.shape}")
    print(f"   Masks shape: {all_masks.shape}")
    print(f"   Filenames: {len(all_filenames)}")
    
    # Save numpy files
    print(f"\n💾 Saving to {output_dir}...")
    np.save(os.path.join(output_dir, 'img.npy'), all_images)
    np.save(os.path.join(output_dir, 'mask.npy'), all_masks)
    np.save(os.path.join(output_dir, 'filename.npy'), all_filenames)
    
    print(f"✅ Đã lưu:")
    print(f"   - {output_dir}/img.npy")
    print(f"   - {output_dir}/mask.npy")
    print(f"   - {output_dir}/filename.npy")
    
    # Create aug folder (required by CTO dataloader)
    aug_dir = os.path.join(output_dir, 'aug')
    os.makedirs(aug_dir, exist_ok=True)
    
    # Copy files to aug (CTO requirement)
    import shutil
    shutil.copy(os.path.join(output_dir, 'img.npy'), os.path.join(aug_dir, 'img.npy'))
    shutil.copy(os.path.join(output_dir, 'mask.npy'), os.path.join(aug_dir, 'mask.npy'))
    shutil.copy(os.path.join(output_dir, 'filename.npy'), os.path.join(aug_dir, 'filename.npy'))
    
    print(f"✅ Đã tạo aug/ folder")
    
    return output_dir

if __name__ == '__main__':
    print("🚀 BẮT ĐẦU PREPARE BASELINE DATASET")
    print("=" * 60)
    
    output_dir = prepare_baseline_dataset()
    
    print("=" * 60)
    print("✅ HOÀN THÀNH!")
    print(f"📁 Data đã sẵn sàng tại: {output_dir}")
    print("\n🎯 Bước tiếp theo: Chạy train_baseline.py")

