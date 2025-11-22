#!/usr/bin/env python3
"""
Evaluate CTO StitchViT baseline model trên toàn bộ 30 ảnh Human
Tính metrics và tạo ảnh dự đoán
"""

import os
import sys
import imageio
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
import torch.nn.functional as F

# Add paths
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
mediseg_dir = os.path.join(parent_dir, 'MedISeg', 'unet2d')

sys.path.append(parent_dir)
sys.path.append(mediseg_dir)

# QUAN TRỌNG: Patch get_imglist TRƯỚC KHI import BẤT KỲ THỨ GÌ từ dataload
# Phải import và patch TRƯỚC khi DataFolder class được định nghĩa
import MedISeg.unet2d.NetworkTrainer.dataloaders.dataload as dataload_module

# Lưu function gốc
_original_get_imglist = dataload_module.get_imglist

def get_imglist_all(data_dir, fold, phase):
    """Dùng TẤT CẢ data cho test"""
    imgs = np.load(os.path.join(data_dir, 'img.npy'))
    mask = np.load(os.path.join(data_dir, 'mask.npy'))
    filenames = np.load(os.path.join(data_dir, 'filename.npy'))
    
    print(f"🔍 DEBUG get_imglist_all: fold={fold}, phase={phase}, total={len(filenames)}")
    
    if phase == 'test':
        # Dùng TẤT CẢ data cho test
        print(f"✅ Trả về {len(filenames)} samples cho test")
        return imgs, mask, filenames
    elif fold == -1:
        # Nếu fold=-1 và phase khác test, dùng logic từ train_baseline
        if phase == 'train':
            return imgs, mask, filenames
        elif phase == 'val':
            valnum = int(len(filenames) * 0.2)
            return imgs[-valnum:], mask[-valnum:], filenames[-valnum:]
        else:
            return imgs[:0], mask[:0], filenames[:0]
    else:
        # Fallback to original
        return _original_get_imglist(data_dir, fold, phase)

# Patch function - PHẢI TRƯỚC KHI import NetworkInference (vì nó import DataFolder)
dataload_module.get_imglist = get_imglist_all

# Bây giờ mới import NetworkInference (sau khi đã patch)
from MedISeg.unet2d.NetworkTrainer.network_inference import NetworkInference
from MedISeg.unet2d.NetworkTrainer.utils.accuracy import compute_metrics
from MedISeg.unet2d.NetworkTrainer.utils.post_process import *
from MedISeg.unet2d.NetworkTrainer.utils.util import AverageMeterArray
from network.CTO_net_Stitch_ViT import CTO_stitchvit
from options import CTO_Options

# Custom Dataset class (phải ở ngoài để pickle được với multiprocessing)
class AllDataDataset(torch.utils.data.Dataset):
    def __init__(self, imgs, masks, filenames, data_transform):
        self.imgs = imgs
        self.masks = masks
        self.filenames = filenames
        self.data_transform = data_transform
    
    def __len__(self):
        return len(self.filenames)
    
    def __getitem__(self, idx):
        img, mask, name = self.imgs[idx], self.masks[idx], self.filenames[idx]
        if self.data_transform is not None:
            transformed = self.data_transform(image=img, mask=mask)
            img = transformed['image']
            mask = transformed['mask']
        return {'image': img, 'label': mask, 'name': name}

class BaselineInference(NetworkInference):
    def __init__(self, opt):
        super().__init__(opt)
        # Detect device
        self.device = torch.device('cuda' if torch.cuda.is_available() and len(self.opt.test['gpus']) > 0 else 'cpu')
        if self.device.type == 'cpu':
            print(f"🔧 Using device: {self.device}")
    
    def set_dataloader(self):
        """Override để load TẤT CẢ data cho test"""
        from torch.utils.data import DataLoader, Dataset
        import albumentations as A
        
        # Load TẤT CẢ data
        data_dir = os.path.join(self.opt.root_dir, 'NumpyData')
        imgs = np.load(os.path.join(data_dir, 'img.npy'))
        masks = np.load(os.path.join(data_dir, 'mask.npy'))
        filenames = np.load(os.path.join(data_dir, 'filename.npy'))
        
        print(f"📊 Loaded {len(filenames)} samples từ {data_dir}")
        
        # Tạo custom dataset (class ở ngoài để pickle được)
        test_set = AllDataDataset(imgs, masks, filenames, A.Compose(self.opt.transform['test']))
        # Set num_workers=0 để tránh multiprocessing issues
        self.test_loader = DataLoader(test_set, batch_size=self.opt.test['batch_size'], shuffle=False, drop_last=False, num_workers=0)
    
    def set_network(self):
        # Load CTO StitchViT
        self.net = CTO_stitchvit(self.opt.train['num_class'])
        
        print(f"=> loading trained model in {self.opt.test['model_path']}")
        checkpoint = torch.load(self.opt.test['model_path'], map_location=self.device)
        
        if len(self.opt.test['gpus']) > 0:
            self.net = torch.nn.DataParallel(self.net, device_ids=self.opt.test['gpus'])
            self.net = self.net.cuda()
            state_dict = checkpoint['state_dict']
            # Handle DataParallel prefix
            if any(k.startswith('module.') for k in state_dict.keys()):
                new_state_dict = {}
                for k, v in state_dict.items():
                    name = k[7:] if k.startswith('module.') else k
                    new_state_dict[name] = v
                state_dict = new_state_dict
            self.net.load_state_dict(state_dict)
            self.net = self.net.module
        else:
            self.net = self.net.to(self.device)
            state_dict = checkpoint['state_dict']
            # Remove 'module.' prefix if exists
            new_state_dict = {}
            for k, v in state_dict.items():
                name = k.replace('module.', '') if k.startswith('module.') else k
                new_state_dict[name] = v
            self.net.load_state_dict(new_state_dict)
        
        print("=> loaded model at epoch {}".format(checkpoint.get('epoch', 'unknown')))
        self.net.eval()
    
    def run(self):
        metric_names = ['p_recall', 'p_precision', 'p_F1', 'miou']
        all_result = AverageMeterArray(len(metric_names))
        
        # Create output directory
        os.makedirs(self.opt.test['save_dir'], exist_ok=True)
        os.makedirs(os.path.join(self.opt.test['save_dir'], 'img'), exist_ok=True)
        
        print(f"\n📊 Đang evaluate trên {len(self.test_loader.dataset)} ảnh...")
        print(f"💾 Lưu ảnh dự đoán tại: {self.opt.test['save_dir']}/img\n")
        
        for i, data in enumerate(tqdm(self.test_loader, desc="Evaluating")):
            input, gt, name = data['image'], data['label'], data['name']
            input = input.to(self.device)
            
            # Test Time Augmentation (TTA)
            tta = TTA_2d(flip=self.opt.test['flip'], rotate=self.opt.test['rotate'])
            # TTA expects tensor, not numpy
            input_list = tta.img_list(input)
            y_list = []
            
            # Store all outputs for visualization
            o3_list, o2_list, o1_list, oe_list = [], [], [], []
            
            for x in input_list:
                x = torch.from_numpy(x.copy()).to(self.device)
                with torch.no_grad():
                    # Forward pass - StitchViT returns o3, o2, o1, oe
                    outputs = self.net(x)
                    o3, o2, o1, oe = outputs
                    
                    # Get probabilities
                    o3_prob = F.softmax(o3, dim=1)[:, 1].cpu().detach().numpy()
                    o2_prob = F.softmax(o2, dim=1)[:, 1].cpu().detach().numpy()
                    o1_prob = F.softmax(o1, dim=1)[:, 1].cpu().detach().numpy()
                    oe_prob = torch.sigmoid(oe)[:, 0].cpu().detach().numpy()
                    
                    o3_list.append(o3_prob)
                    o2_list.append(o2_prob)
                    o1_list.append(o1_prob)
                    oe_list.append(oe_prob)
            
            # Inverse TTA
            o3_list = tta.img_list_inverse(o3_list)
            o2_list = tta.img_list_inverse(o2_list)
            o1_list = tta.img_list_inverse(o1_list)
            oe_list = tta.img_list_inverse(oe_list)
            
            # Average TTA outputs
            o3_avg = np.mean(o3_list, axis=0)
            o2_avg = np.mean(o2_list, axis=0)
            o1_avg = np.mean(o1_list, axis=0)
            oe_avg = np.mean(oe_list, axis=0)
            
            # Use o1 as final prediction
            output = o1_avg
            pred = (output > 0.5).astype(np.uint8)
            
            for j in range(pred.shape[0]):
                # Post-processing
                pred[j] = self.post_process(pred[j])
                
                # Compute metrics
                metrics = compute_metrics(pred[j], gt[j].numpy(), metric_names)
                if metrics[metric_names[0]] == -1:
                    continue
                
                all_result.update([metrics[metric_name] for metric_name in metric_names])
                
                # Save images
                if self.opt.test['save_flag']:
                    # Lấy tên file (không có đường dẫn)
                    filename = os.path.basename(str(name[j])) if isinstance(name[j], (str, np.str_)) else str(name[j])
                    # Loại bỏ extension nếu có
                    filename = os.path.splitext(filename)[0]
                    
                    # Save all outputs for visualization
                    # Raw o3
                    imageio.imwrite(
                        os.path.join(self.opt.test['save_dir'], 'img', f'{filename}_o3.png'),
                        (o3_avg[j] * 255).astype(np.uint8)
                    )
                    # Raw o2
                    imageio.imwrite(
                        os.path.join(self.opt.test['save_dir'], 'img', f'{filename}_o2.png'),
                        (o2_avg[j] * 255).astype(np.uint8)
                    )
                    # Raw o1
                    imageio.imwrite(
                        os.path.join(self.opt.test['save_dir'], 'img', f'{filename}_o1.png'),
                        (o1_avg[j] * 255).astype(np.uint8)
                    )
                    # Raw oe (edge)
                    imageio.imwrite(
                        os.path.join(self.opt.test['save_dir'], 'img', f'{filename}_oe.png'),
                        (oe_avg[j] * 255).astype(np.uint8)
                    )
                    # Final prediction mask
                    imageio.imwrite(
                        os.path.join(self.opt.test['save_dir'], 'img', f'{filename}_pred.png'),
                        (pred[j] * 255).astype(np.uint8)
                    )
                    # Ground truth mask
                    imageio.imwrite(
                        os.path.join(self.opt.test['save_dir'], 'img', f'{filename}_gt.png'),
                        (gt[j].numpy() * 255).astype(np.uint8)
                    )
                    # Original image (denormalize)
                    img_save = input[j].cpu().numpy().transpose(1, 2, 0)
                    img_save = img_save * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
                    img_save = np.clip(img_save, 0, 1)
                    img_save = (img_save * 255).astype(np.uint8)
                    imageio.imwrite(
                        os.path.join(self.opt.test['save_dir'], 'img', f'{filename}_img.png'),
                        img_save
                    )
        
        # Print results
        print("\n" + "="*60)
        print("📊 KẾT QUẢ ĐÁNH GIÁ")
        print("="*60)
        for i in range(len(metric_names)):
            print(f"{metric_names[i]}: {all_result.avg[i]*100:.2f}%")
        print("="*60)
        
        # Save results to CSV
        result_avg = [[all_result.avg[i]*100 for i in range(len(metric_names))]]
        result_df = pd.DataFrame(result_avg, columns=metric_names)
        result_df.to_csv(os.path.join(self.opt.test['save_dir'], 'test_results.csv'), index=False)
        print(f"\n💾 Đã lưu kết quả: {os.path.join(self.opt.test['save_dir'], 'test_results.csv')}")
        print(f"📁 Đã lưu {len(self.test_loader.dataset)} ảnh dự đoán tại: {self.opt.test['save_dir']}/img")

class BaselineTestOptions(CTO_Options):
    def __init__(self, isTrain):
        super().__init__(isTrain)
    
    def parse(self):
        parser = super().parse()
        args = parser.parse_args()
        
        # Data path
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.root_dir = os.path.join(project_root, 'data', 'Human_Baseline')
        
        # Model path
        self.test['model_path'] = os.path.join(
            project_root, 'Experiments', 'Baseline_Human', 'da4', 'CTO_stitch_baseline', 'baseline.pth'
        )
        
        # Output directory
        self.test['save_dir'] = os.path.join(
            project_root, 'Experiments', 'Baseline_Human', 'da4', 'CTO_stitch_baseline', 'evaluation'
        )
        
        # Test config
        self.test['save_flag'] = True
        self.test['flip'] = True
        self.test['rotate'] = True
        self.test['batch_size'] = 2
        self.test['workers'] = 2
        
        # CPU support
        if not torch.cuda.is_available():
            self.test['gpus'] = []
        
        # Set fold để dùng tất cả data
        self.fold = -1
        
        return parser

def main():
    print("🚀 ĐÁNH GIÁ CTO STITCHVIT BASELINE")
    print("="*60)
    print("📁 Dataset: Human (30 ảnh)")
    print("🎯 Model: CTO StitchViT baseline")
    print("="*60)
    
    opt = BaselineTestOptions(isTrain=False)
    opt.parse()
    
    # Setup inference
    infer = BaselineInference(opt)
    infer.set_network()
    infer.set_dataloader()
    
    # Run evaluation
    infer.run()
    
    print("\n🎉 HOÀN THÀNH!")

if __name__ == '__main__':
    main()

