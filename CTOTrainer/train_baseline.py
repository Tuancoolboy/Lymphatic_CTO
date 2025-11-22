#!/usr/bin/env python3
"""
Train CTO model trên TẤT CẢ Human data (không split train/test)
Lưu model thành baseline.pth
"""

import sys
import os
import torch
import numpy as np

# Add paths
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
mediseg_dir = os.path.join(parent_dir, 'MedISeg', 'unet2d')

sys.path.append(parent_dir)
sys.path.append(mediseg_dir)

from network_trainer import CTOTrainer
from options import CTO_Options

# Patch get_imglist để hỗ trợ fold=-1 (dùng tất cả data)
from MedISeg.unet2d.NetworkTrainer.dataloaders import dataload

def get_imglist_baseline(data_dir, fold, phase):
    """Modified get_imglist: fold=-1 dùng TẤT CẢ data cho train"""
    imgs = np.load(os.path.join(data_dir, 'img.npy'))
    mask = np.load(os.path.join(data_dir, 'mask.npy'))
    filenames = np.load(os.path.join(data_dir, 'filename.npy'))
    
    # Nếu fold=-1: dùng TẤT CẢ data cho train (không split)
    if fold == -1:
        if phase == 'train':
            # Dùng tất cả data
            return imgs, mask, filenames
        elif phase == 'val':
            # Val = 20% cuối (để monitor training)
            valnum = int(len(filenames) * 0.2)
            return imgs[-valnum:], mask[-valnum:], filenames[-valnum:]
        elif phase == 'test':
            # Test = empty (không có test set)
            return imgs[:0], mask[:0], filenames[:0]
        else:
            raise ValueError('phase should be train or val or test')
    else:
        # Dùng logic gốc
        return dataload.get_imglist(data_dir, fold, phase)

# Patch function
dataload.get_imglist = get_imglist_baseline

class BaselineOptions(CTO_Options):
    """Options cho baseline training - dùng TẤT CẢ data"""
    
    def __init__(self, isTrain):
        super().__init__(isTrain)
    
    def parse(self):
        parser = super().parse()
        args = parser.parse_args()
        
        # ===== DATA PATH =====
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        # root_dir không có NumpyData vì dataload.py sẽ tự động thêm
        self.root_dir = os.path.join(project_root, 'data', 'Human_Baseline')
        
        # ===== CPU SUPPORT =====
        if not torch.cuda.is_available():
            print("⚠️  GPU not available, sẽ chạy trên CPU")
            self.train['gpus'] = []
            self.test['gpus'] = []
        
        # ===== RESULT DIRECTORY =====
        self.result_dir = os.path.join(project_root, 'Experiments', 'Baseline_Human')
        
        # ===== TRAINING CONFIG =====
        if self.isTrain:
            self.task = 'da4'  # Strong data augmentation
            self.train['batch_size'] = 2
            self.train['train_epochs'] = 50  # 50 epochs như yêu cầu
            self.train['workers'] = 2
            self.train['lr'] = 0.0001
            
            # Save directory
            self.train['save_dir'] = os.path.join(self.result_dir, self.task, 'CTO_stitch_baseline')
            
            # Model name - dùng StitchViT
            self.model['name'] = 'CTO_stitch_baseline'
        
        return parser

def main():
    print("🚀 BẮT ĐẦU TRAINING BASELINE")
    print("=" * 60)
    print("📁 Dataset: TẤT CẢ Human data (không split)")
    print("🎯 Model: CTO StitchViT (phiên bản mới)")
    print("💾 Output: baseline.pth")
    print("=" * 60)
    
    # Setup options
    opt = BaselineOptions(isTrain=True)
    opt.parse()
    
    # Override fold để dùng TẤT CẢ data (không split)
    # Set fold = -1 để disable k-fold split
    opt.fold = -1
    print(f"📊 Fold: {opt.fold} (dùng TẤT CẢ data)")
    
    # Save options
    opt.save_options()
    
    # Setup trainer
    trainer = CTOTrainer(opt)
    trainer.set_GPU_device()
    trainer.set_logging()
    trainer.set_randomseed()
    trainer.set_network()
    trainer.set_optimizer()
    trainer.set_dataloader()
    
    # Train
    print("\n🎯 Bắt đầu training...")
    trainer.run()
    
    # Save baseline model
    print("\n💾 Lưu baseline model...")
    
    # Tìm best checkpoint (epoch có val loss thấp nhất)
    checkpoints_dir = os.path.join(opt.train['save_dir'], 'checkpoints')
    baseline_path = os.path.join(opt.train['save_dir'], 'baseline.pth')
    
    # Tìm best checkpoint
    best_checkpoint = None
    best_epoch = -1
    
    if os.path.exists(checkpoints_dir):
        for f in os.listdir(checkpoints_dir):
            if f.startswith('checkpoint_') and f.endswith('.pth.tar'):
                epoch = int(f.replace('checkpoint_', '').replace('.pth.tar', ''))
                if epoch > best_epoch:
                    best_epoch = epoch
                    best_checkpoint = os.path.join(checkpoints_dir, f)
    
    if best_checkpoint and os.path.exists(best_checkpoint):
        print(f"📂 Tìm thấy best checkpoint: epoch {best_epoch}")
        
        # Load checkpoint
        checkpoint = torch.load(best_checkpoint, map_location='cpu')
        
        # Save baseline model (chỉ state_dict để nhẹ)
        baseline_data = {
            'state_dict': checkpoint['state_dict'],
            'epoch': checkpoint.get('epoch', best_epoch),
            'model_name': 'CTO_stitch_baseline',
            'num_classes': opt.train['num_class'],
            'fold': -1,  # Baseline dùng tất cả data
            'dataset': 'Human_Baseline'
        }
        
        torch.save(baseline_data, baseline_path)
        
        print(f"✅ Đã lưu baseline model: {baseline_path}")
        
        # Get file size
        size_mb = os.path.getsize(baseline_path) / (1024 * 1024)
        print(f"📊 Kích thước: {size_mb:.2f} MB")
        print(f"📊 Epoch: {best_epoch}")
    else:
        print(f"⚠️  Không tìm thấy checkpoint trong: {checkpoints_dir}")
        print(f"   Hãy kiểm tra lại training log")
    
    print("\n🎉 HOÀN THÀNH!")

if __name__ == '__main__':
    main()

