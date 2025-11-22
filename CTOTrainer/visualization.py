"""
Visualization utilities for model predictions.
"""

import re
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
import pandas as pd
import cv2
from scipy import ndimage
import os
import glob
from PIL import Image

def overlay_mask(image, mask, color=(0, 255, 0), alpha=0.5):
    """
    Overlay a mask on an image.
    Args:
        image: The input image.
        mask: The mask to overlay.
        color: The color of the mask.
        alpha: The transparency of the mask.
    Returns:
        The image with the mask overlayed.
    """
    # Create a colored mask
    colored_mask = np.zeros_like(image)
    colored_mask[mask == 1] = color
    
    # Blend the image and the mask
    overlay = cv2.addWeighted(image, 1 - alpha, colored_mask, alpha, 0)
    return overlay

def visualize_evaluation_table(metrics_path, save_path, fold_number=None, epochs_per_fold=None):
    """
    Create a text-based table visualization of evaluation metrics.
    Args:
        metrics_path (str): Path to the metrics.csv file.
        save_path (str): Path to save the table text file.
        fold_number: The specific fold (1-N) to display. If None, all are shown.
        epochs_per_fold: Number of epochs per fold (auto-calculated if None).
    """
    metrics_df = pd.read_csv(metrics_path)
    
    # Drop completely empty columns
    original_cols = metrics_df.columns
    metrics_df = metrics_df.dropna(axis=1, how='all')
    dropped_cols = set(original_cols) - set(metrics_df.columns)
    if dropped_cols:
        print(f"  (i) Dropping empty columns: {sorted(list(dropped_cols))}")
    
    # Clean tensor string representations
    def clean_tensor_str(val):
        if isinstance(val, str) and 'tensor' in val:
            match = re.search(r"tensor\((.*?)[,)]", val)
            if match:
                try:
                    return float(match.group(1))
                except (ValueError, TypeError):
                    return np.nan
        try:
            return float(val)
        except (ValueError, TypeError):
            return np.nan
    
    # Apply cleaning
    for col in metrics_df.columns:
        if metrics_df[col].dtype == 'object':
            metrics_df[col] = metrics_df[col].apply(clean_tensor_str)
    
    # Round numeric columns
    numeric_cols = metrics_df.select_dtypes(include=np.number).columns
    metrics_df[numeric_cols] = metrics_df[numeric_cols].round(4)
    
    # Generate table
    try:
        from tabulate import tabulate
        table = tabulate(metrics_df, headers='keys', tablefmt='grid', showindex=False)
    except ImportError:
        # Fallback if tabulate not available
        table = metrics_df.to_string()
    
    title = f"\n{'='*80}\nTRAINING METRICS SUMMARY\n{'='*80}\n\n"
    full_table = title + table
    
    # Save table
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write(full_table)
    
    print(f"✓ Saved metrics table to: {save_path}")
    print(f"  Total rows: {len(metrics_df)}")

def post_process_mask(mask, min_size=100, morph_kernel_size=3):
    """
    Post-process segmentation mask to remove noise and small artifacts.
    Args:
        mask: Binary mask (numpy array, 0-1 or 0-255)
        min_size: Minimum size of connected component to keep
        morph_kernel_size: Size of morphological kernel
    Returns:
        Cleaned binary mask
    """
    # Ensure binary mask (0-1)
    if mask.max() > 1:
        mask = (mask > 127).astype(np.uint8)
    else:
        mask = (mask > 0.5).astype(np.uint8)
    
    # Morphological closing (fill holes)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_kernel_size, morph_kernel_size))
    mask_closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    # Remove small connected components
    labeled, num_features = ndimage.label(mask_closed)
    sizes = np.bincount(labeled.ravel())[1:]  # Skip background (0)
    
    if len(sizes) > 0:
        # Keep only components larger than min_size
        mask_cleaned = np.zeros_like(mask_closed)
        for label_id, size in enumerate(sizes, start=1):
            if size >= min_size:
                mask_cleaned[labeled == label_id] = 1
    else:
        mask_cleaned = mask_closed
    
    # Morphological opening (remove small protrusions)
    mask_opened = cv2.morphologyEx(mask_cleaned, cv2.MORPH_OPEN, kernel)
    
    # Gaussian blur for smooth edges
    mask_smooth = cv2.GaussianBlur(mask_opened.astype(np.float32), (5, 5), 0)
    mask_final = (mask_smooth > 0.5).astype(np.uint8)
    
    return mask_final

def visualize_predictions_from_files(img_dir, num_samples=10, use_post_process=True):
    """
    Visualize predictions from saved image files (img, gt, pred).
    Args:
        img_dir: Directory containing *_img.png, *_gt.png, *_pred.png files
        num_samples: Number of samples to visualize
        use_post_process: Whether to apply post-processing
    """
    # Find all prediction files
    pred_files = sorted(glob.glob(os.path.join(img_dir, '*_pred.png')))
    
    if len(pred_files) == 0:
        print(f"⚠️ Không tìm thấy file prediction trong {img_dir}")
        return None
    
    # Get unique names
    unique_names = []
    for pred_file in pred_files:
        basename = os.path.basename(pred_file)
        name = basename.replace('_pred.png', '')
        unique_names.append(name)
    
    unique_names = unique_names[:num_samples]
    print(f"📸 Visualizing {len(unique_names)} samples")
    
    # Create figure with 9 columns: Input, GT, Raw o3, o2, o1, oe, Final Pred, Cleaned, Overlay
    num_cols = 9
    num_rows = len(unique_names)
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(num_cols * 2.5, num_rows * 2.5))
    
    if num_rows == 1:
        axes = axes.reshape(1, -1)
    
    for i, name in enumerate(unique_names):
        # Load images
        img_path = os.path.join(img_dir, f'{name}_img.png')
        gt_path = os.path.join(img_dir, f'{name}_gt.png')
        pred_path = os.path.join(img_dir, f'{name}_pred.png')
        
        # Try to load all outputs
        o3_path = os.path.join(img_dir, f'{name}_o3.png')
        o2_path = os.path.join(img_dir, f'{name}_o2.png')
        o1_path = os.path.join(img_dir, f'{name}_o1.png')
        oe_path = os.path.join(img_dir, f'{name}_oe.png')
        
        try:
            img = np.array(Image.open(img_path))
            gt = np.array(Image.open(gt_path))
            pred = np.array(Image.open(pred_path))
            
            # Load intermediate outputs if available
            has_intermediate = os.path.exists(o3_path)
            if has_intermediate:
                o3 = np.array(Image.open(o3_path))
                o2 = np.array(Image.open(o2_path))
                o1 = np.array(Image.open(o1_path))
                oe = np.array(Image.open(oe_path))
            else:
                # Use pred as placeholder if intermediate outputs not available
                o3 = o2 = o1 = oe = pred
            
            # Post-process prediction
            pred_cleaned = post_process_mask(pred) if use_post_process else pred
            
            # Create overlay
            overlay = overlay_mask(img, pred_cleaned, color=(0, 255, 0), alpha=0.5)
            
            # Plot - Column 0: Input
            axes[i, 0].imshow(img)
            axes[i, 0].set_title('Input', fontsize=9, fontweight='bold')
            axes[i, 0].axis('off')
            
            # Column 1: Ground Truth
            axes[i, 1].imshow(gt, cmap='gray')
            axes[i, 1].set_title('Ground Truth', fontsize=9, fontweight='bold')
            axes[i, 1].axis('off')
            
            # Column 2: Raw o3
            axes[i, 2].imshow(o3, cmap='gray')
            axes[i, 2].set_title('Raw o3', fontsize=9)
            axes[i, 2].axis('off')
            
            # Column 3: Raw o2
            axes[i, 3].imshow(o2, cmap='gray')
            axes[i, 3].set_title('Raw o2', fontsize=9)
            axes[i, 3].axis('off')
            
            # Column 4: Raw o1
            axes[i, 4].imshow(o1, cmap='gray')
            axes[i, 4].set_title('Raw o1', fontsize=9)
            axes[i, 4].axis('off')
            
            # Column 5: Raw oe (edge)
            axes[i, 5].imshow(oe, cmap='gray')
            axes[i, 5].set_title('Raw oe (edge)', fontsize=9)
            axes[i, 5].axis('off')
            
            # Column 6: Final Pred (o1)
            axes[i, 6].imshow(pred, cmap='gray')
            axes[i, 6].set_title('Final Pred (o)', fontsize=9)
            axes[i, 6].axis('off')
            
            # Column 7: Cleaned Final
            axes[i, 7].imshow(pred_cleaned, cmap='gray')
            axes[i, 7].set_title('Cleaned Final', fontsize=9)
            axes[i, 7].axis('off')
            
            # Column 8: Final Overlay
            axes[i, 8].imshow(overlay)
            axes[i, 8].set_title('Final Overlay', fontsize=9)
            axes[i, 8].axis('off')
            
        except Exception as e:
            print(f"⚠️ Lỗi khi load {name}: {e}")
            continue
    
    plt.tight_layout()
    return fig

def plot_training_curves(metrics_csv_path, save_path=None, show_val=True, fold_number=None, epochs_per_fold=None, metrics_to_plot=None):
    """
    Plot training curves from a metrics.csv file.
    """
    df = pd.read_csv(metrics_csv_path)
    
    if fold_number is not None and epochs_per_fold is not None:
        start_idx = (fold_number - 1) * epochs_per_fold
        end_idx = fold_number * epochs_per_fold
        df_filtered = df.iloc[start_idx:end_idx].copy()
        df_filtered['epoch'] = range(1, len(df_filtered) + 1)
        df = df_filtered
        title_suffix = f" - Fold {fold_number}"
    else:
        title_suffix = ""
    
    if metrics_to_plot is None:
        # Check available columns
        available_metrics = [col for col in df.columns if col not in ['epoch', 'fold']]
        metrics_to_plot = available_metrics[:5]  # Plot first 5 metrics
    
    num_metrics = len(metrics_to_plot)
    fig, axes = plt.subplots(1, num_metrics, figsize=(5 * num_metrics, 4))
    
    if num_metrics == 1:
        axes = [axes]
    
    fig.suptitle(f'Training Curves{title_suffix}', fontsize=16, fontweight='bold')
    
    if 'epoch' in df.columns:
        epochs = df['epoch'].values
    else:
        epochs = range(1, len(df) + 1)
    
    for i, metric in enumerate(metrics_to_plot):
        ax = axes[i]
        
        if metric in df.columns:
            ax.plot(epochs, df[metric], 'b-', label=metric, linewidth=2, marker='o', markersize=4)
        
        ax.set_title(metric.replace('_', ' ').title(), fontsize=12, fontweight='bold')
        ax.set_xlabel('Epoch')
        ax.set_ylabel(metric.title())
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Training curves saved to {save_path}")
    
    return fig

def main():
    """Main function to run visualization"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Visualize CTO evaluation results')
    parser.add_argument('--img-dir', type=str,
                       default='Experiments/Baseline_Human/da4/CTO_stitch_baseline/evaluation/img',
                       help='Directory containing prediction images')
    parser.add_argument('--metrics-csv', type=str,
                       default='Experiments/Baseline_Human/da4/CTO_stitch_baseline/evaluation/test_results.csv',
                       help='Path to metrics CSV file')
    parser.add_argument('--output-dir', type=str,
                       default='Experiments/Baseline_Human/da4/CTO_stitch_baseline/evaluation/visualization',
                       help='Output directory for visualizations')
    parser.add_argument('--num-samples', type=int, default=10,
                       help='Number of samples to visualize')
    
    args = parser.parse_args()
    
    # Convert to absolute paths
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    if not os.path.isabs(args.img_dir):
        args.img_dir = os.path.join(project_root, args.img_dir)
    if not os.path.isabs(args.metrics_csv):
        args.metrics_csv = os.path.join(project_root, args.metrics_csv)
    if not os.path.isabs(args.output_dir):
        args.output_dir = os.path.join(project_root, args.output_dir)
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("🎨 VISUALIZE CTO EVALUATION RESULTS")
    print("="*60)
    print(f"📁 Image dir: {args.img_dir}")
    print(f"📁 Metrics CSV: {args.metrics_csv}")
    print(f"📁 Output dir: {args.output_dir}")
    print("="*60)
    print()
    
    # 1. Visualize predictions
    print("📸 1. Creating prediction visualizations...")
    fig = visualize_predictions_from_files(args.img_dir, num_samples=args.num_samples)
    if fig:
        pred_viz_path = os.path.join(args.output_dir, 'predictions_grid.png')
        fig.savefig(pred_viz_path, dpi=150, bbox_inches='tight')
        print(f"   ✅ Saved: {pred_viz_path}")
        plt.close(fig)
    
    # 2. Create metrics table
    if os.path.exists(args.metrics_csv):
        print("\n📊 2. Creating metrics table...")
        table_path = os.path.join(args.output_dir, 'metrics_table.txt')
        visualize_evaluation_table(args.metrics_csv, table_path)
    
    # 3. Plot training curves (if epoch data available)
    if os.path.exists(args.metrics_csv):
        print("\n📈 3. Creating training curves...")
        try:
            curves_path = os.path.join(args.output_dir, 'training_curves.png')
            plot_training_curves(args.metrics_csv, save_path=curves_path)
        except Exception as e:
            print(f"   ⚠️ Could not create training curves: {e}")
    
    print("\n🎉 HOÀN THÀNH!")

if __name__ == '__main__':
    main()

