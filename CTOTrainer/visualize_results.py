#!/usr/bin/env python3
"""
Visualize kết quả evaluation: so sánh ảnh gốc, ground truth và prediction
"""

import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import sys

# Add paths
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

def visualize_results(img_dir, output_dir=None, max_images=30):
    """
    Visualize kết quả: 3 cột (Image, GT, Prediction)
    """
    # Tìm tất cả các file
    pred_files = sorted(glob.glob(os.path.join(img_dir, '*_pred.png')))
    
    if len(pred_files) == 0:
        print(f"⚠️ Không tìm thấy file prediction trong {img_dir}")
        return
    
    print(f"📊 Tìm thấy {len(pred_files)} ảnh dự đoán")
    
    # Tạo output directory
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(img_dir), 'visualization')
    os.makedirs(output_dir, exist_ok=True)
    
    # Lấy danh sách unique filenames
    unique_names = set()
    for pred_file in pred_files:
        basename = os.path.basename(pred_file)
        name = basename.replace('_pred.png', '')
        unique_names.add(name)
    
    unique_names = sorted(list(unique_names))[:max_images]
    print(f"📸 Sẽ visualize {len(unique_names)} ảnh")
    
    # Tạo grid visualization
    n_images = len(unique_names)
    n_cols = 3  # Image, GT, Prediction
    n_rows = min(10, n_images)  # Tối đa 10 hàng
    
    # Tạo figure lớn
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    
    for idx, name in enumerate(unique_names[:n_rows*3//3]):
        row = idx // (n_cols // 3)
        col_base = (idx % (n_cols // 3)) * 3
        
        if row >= n_rows:
            break
        
        # Load images
        img_path = os.path.join(img_dir, f'{name}_img.png')
        gt_path = os.path.join(img_dir, f'{name}_gt.png')
        pred_path = os.path.join(img_dir, f'{name}_pred.png')
        
        try:
            img = np.array(Image.open(img_path))
            gt = np.array(Image.open(gt_path))
            pred = np.array(Image.open(pred_path))
            
            # Plot
            axes[row, 0].imshow(img)
            axes[row, 0].set_title(f'Image: {name}', fontsize=8)
            axes[row, 0].axis('off')
            
            axes[row, 1].imshow(gt, cmap='gray')
            axes[row, 1].set_title('Ground Truth', fontsize=8)
            axes[row, 1].axis('off')
            
            axes[row, 2].imshow(pred, cmap='gray')
            axes[row, 2].set_title('Prediction', fontsize=8)
            axes[row, 2].axis('off')
            
        except Exception as e:
            print(f"⚠️ Lỗi khi load {name}: {e}")
            continue
    
    plt.tight_layout()
    output_file = os.path.join(output_dir, 'all_results_grid.png')
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"✅ Đã lưu grid visualization: {output_file}")
    plt.close()
    
    # Tạo từng ảnh riêng lẻ với overlay
    print(f"\n📸 Tạo ảnh overlay từng cái...")
    for idx, name in enumerate(unique_names):
        img_path = os.path.join(img_dir, f'{name}_img.png')
        gt_path = os.path.join(img_dir, f'{name}_gt.png')
        pred_path = os.path.join(img_dir, f'{name}_pred.png')
        
        try:
            img = np.array(Image.open(img_path))
            gt = np.array(Image.open(gt_path))
            pred = np.array(Image.open(pred_path))
            
            # Tạo overlay: ảnh gốc + GT (màu xanh) + Pred (màu đỏ)
            fig, axes = plt.subplots(1, 4, figsize=(20, 5))
            
            # Original image
            axes[0].imshow(img)
            axes[0].set_title('Original Image', fontsize=12)
            axes[0].axis('off')
            
            # Ground Truth
            axes[1].imshow(gt, cmap='gray')
            axes[1].set_title('Ground Truth', fontsize=12)
            axes[1].axis('off')
            
            # Prediction
            axes[2].imshow(pred, cmap='gray')
            axes[2].set_title('Prediction', fontsize=12)
            axes[2].axis('off')
            
            # Overlay: Image + GT (green) + Pred (red)
            overlay = img.copy()
            if len(overlay.shape) == 2:
                overlay = np.stack([overlay, overlay, overlay], axis=-1)
            
            # GT overlay (green)
            gt_mask = (gt > 128).astype(float)
            overlay[:, :, 1] = np.clip(overlay[:, :, 1] * (1 - gt_mask * 0.5) + gt_mask * 255 * 0.5, 0, 255)
            
            # Pred overlay (red)
            pred_mask = (pred > 128).astype(float)
            overlay[:, :, 0] = np.clip(overlay[:, :, 0] * (1 - pred_mask * 0.5) + pred_mask * 255 * 0.5, 0, 255)
            
            axes[3].imshow(overlay.astype(np.uint8))
            axes[3].set_title('Overlay (Green=GT, Red=Pred)', fontsize=12)
            axes[3].axis('off')
            
            plt.tight_layout()
            output_file = os.path.join(output_dir, f'{name}_visualization.png')
            plt.savefig(output_file, dpi=150, bbox_inches='tight')
            plt.close()
            
        except Exception as e:
            print(f"⚠️ Lỗi khi tạo visualization cho {name}: {e}")
            continue
    
    print(f"✅ Đã tạo {len(unique_names)} ảnh visualization tại: {output_dir}")

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Visualize evaluation results')
    parser.add_argument('--img-dir', type=str, 
                       default='Experiments/Baseline_Human/da4/CTO_stitch_baseline/evaluation/img',
                       help='Directory containing prediction images')
    parser.add_argument('--output-dir', type=str, default=None,
                       help='Output directory for visualizations')
    parser.add_argument('--max-images', type=int, default=30,
                       help='Maximum number of images to visualize')
    
    args = parser.parse_args()
    
    # Convert relative path to absolute
    if not os.path.isabs(args.img_dir):
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        args.img_dir = os.path.join(project_root, args.img_dir)
    
    print("🎨 VISUALIZE KẾT QUẢ EVALUATION")
    print("="*60)
    print(f"📁 Input: {args.img_dir}")
    print(f"📁 Output: {args.output_dir or 'auto'}")
    print("="*60)
    print()
    
    visualize_results(args.img_dir, args.output_dir, args.max_images)
    
    print("\n🎉 HOÀN THÀNH!")

if __name__ == '__main__':
    main()

