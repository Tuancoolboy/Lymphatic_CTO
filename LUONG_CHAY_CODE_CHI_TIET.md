# 📋 LUỒNG CHẠY CODE CTO - CHI TIẾT TỪNG BƯỚC

## 📌 TỔNG QUAN

Dự án CTO (Convolution, Transformer, and Operator) là một mô hình phân đoạn ảnh y tế được xây dựng trên framework MedISeg. Tài liệu này mô tả chi tiết toàn bộ luồng code từ chuẩn bị dữ liệu đến visualization kết quả.

---

## 🗂️ CẤU TRÚC THỨ MỤC

```
CTO-main/
├── data/
│   ├── annotated/Human/          # Dữ liệu gốc (PNG + JSON)
│   ├── masks/Human/              # Masks (PNG)
│   └── Human_Baseline/
│       └── NumpyData/            # Dữ liệu đã convert (img.npy, mask.npy, filename.npy)
│
├── CTOTrainer/
│   ├── network/                  # Model architectures
│   │   ├── CTO_net.py           # CTO vanilla
│   │   ├── CTO_net_Stitch_ViT.py # CTO StitchViT
│   │   └── Res2Net.py           # Backbone CNN
│   ├── train_baseline.py        # Script training baseline
│   ├── evaluate_baseline.py    # Script evaluation
│   ├── visualization.py        # Script visualization
│   ├── network_trainer.py       # Trainer class
│   ├── options.py               # Cấu hình options
│   └── util.py                 # Utilities (loss functions)
│
├── MedISeg/                     # Framework base (từ MedISeg)
│   └── unet2d/
│       └── NetworkTrainer/
│           ├── dataloaders/     # Data loading
│           ├── utils/           # Utilities (losses, metrics, post-processing)
│           └── network_trainer.py # Base trainer
│
├── Experiments/                  # Kết quả training/evaluation
│   └── Baseline_Human/
│       └── da4/
│           └── CTO_stitch_baseline/
│               ├── baseline.pth # Model đã train
│               └── evaluation/  # Kết quả evaluation
│
├── prepare_baseline_data.py     # Script chuẩn bị dữ liệu
└── train_baseline.sh           # Bash script để chạy training
```

---

## 🔄 LUỒNG CHẠY CHI TIẾT

### **BƯỚC 1: CHUẨN BỊ DỮ LIỆU** 📁

**File:** `prepare_baseline_data.py`

**Mục đích:** Convert dữ liệu từ format PNG+JSON/mask sang format Numpy array (.npy) mà CTO yêu cầu.

#### **1.1. Đọc dữ liệu đầu vào:**
```python
# Đọc từ 2 nguồn:
- data/annotated/Human/  # Ảnh gốc (PNG) + annotations (JSON - Labelme format)
- data/masks/Human/      # Masks (PNG)
```

#### **1.2. Xử lý từng ảnh:**
```python
for mỗi folder trong Human/:
    for mỗi ảnh trong folder:
        1. Load ảnh gốc (PNG) → cv2.imread()
        2. Load mask:
           - Nếu có JSON → load_json_mask() (parse polygon từ Labelme)
           - Nếu có PNG mask → cv2.imread() (grayscale)
        3. Resize về 256x256:
           - image = cv2.resize(image, (256, 256))
           - mask = cv2.resize(mask, (256, 256))
        4. Normalize:
           - image: [0, 255] → [0, 1] (float32)
           - mask: [0, 255] → [0, 1] (binary, uint8)
        5. Lưu vào list:
           - images.append(image)
           - masks.append(mask)
           - filenames.append(filename)
```

#### **1.3. Lưu thành Numpy arrays:**
```python
# Gộp tất cả ảnh thành 1 array lớn
img_npy = np.array(images)      # Shape: (N, 256, 256, 3)
mask_npy = np.array(masks)      # Shape: (N, 256, 256)
filename_npy = np.array(filenames)  # Shape: (N,)

# Lưu vào file
np.save('data/Human_Baseline/NumpyData/img.npy', img_npy)
np.save('data/Human_Baseline/NumpyData/mask.npy', mask_npy)
np.save('data/Human_Baseline/NumpyData/filename.npy', filename_npy)

# Tạo thư mục aug/ và copy 3 files vào (cho data augmentation)
shutil.copy(...) → aug/img.npy, aug/mask.npy, aug/filename.npy
```

**Output:** 
- `data/Human_Baseline/NumpyData/img.npy` (30 ảnh)
- `data/Human_Baseline/NumpyData/mask.npy` (30 masks)
- `data/Human_Baseline/NumpyData/filename.npy` (30 filenames)
- `data/Human_Baseline/NumpyData/aug/` (copy của 3 files trên)

---

### **BƯỚC 2: TRAINING** 🎯

**File:** `CTOTrainer/train_baseline.py`

**Mục đích:** Train model CTO StitchViT trên toàn bộ dataset, lưu model tốt nhất thành `baseline.pth`.

#### **2.1. Khởi tạo Options:**
```python
opt = BaselineOptions(isTrain=True)
opt.parse()

# Cấu hình:
- root_dir: 'data/Human_Baseline'
- task: 'da4' (strong augmentation)
- batch_size: 2
- train_epochs: 50
- lr: 0.0001
- model_name: 'CTO_stitch_baseline'
- fold: -1 (dùng TẤT CẢ data, không split)
```

#### **2.2. Patch DataLoader:**
```python
# Patch get_imglist() để hỗ trợ fold=-1
def get_imglist_baseline(data_dir, fold, phase):
    if fold == -1:
        if phase == 'train':
            return TẤT_CẢ data
        elif phase == 'val':
            return 20% cuối (để monitor)
        elif phase == 'test':
            return empty
```

#### **2.3. Setup Trainer:**
```python
trainer = CTOTrainer(opt)

# Các bước setup:
1. trainer.set_GPU_device()      # Detect CPU/GPU
2. trainer.set_logging()         # Setup logger
3. trainer.set_randomseed()      # Set random seed
4. trainer.set_network()         # Khởi tạo model
5. trainer.set_optimizer()       # Setup optimizer (Adam)
6. trainer.set_dataloader()      # Load data
```

#### **2.4. Khởi tạo Model (set_network):**
```python
# Trong CTOTrainer.set_network():
if "stitch" in model_name:
    self.net = CTO_stitchvit(num_class=2)
else:
    self.net = CTO(num_class=2)

# Cấu trúc CTO_stitchvit:
- Res2Net-50 (CNN backbone) → x1, x2, x3, x4
- PatchTrans (Transformer) → trans
- EAM (Edge Attention Module) → edge_att
- _DAHead (Dual Attention) → dual_attention
- DM (Decoder Modules) → c3, c2, c1
- Predictors → o3, o2, o1, oe

# Output: (o3, o2, o1, oe)
# - o3: Deep supervision (blurry)
# - o2: Mid-level (medium)
# - o1: Final output (sharpest)
# - oe: Edge attention map
```

#### **2.5. Training Loop (run):**
```python
for epoch in range(50):
    # 1. Update learning rate (polynomial decay)
    poly_lr(optimizer, lr, epoch, total_epochs)
    
    # 2. Training phase
    train_loss = trainer.train(scaler, dice_loss)
    
    # 3. Validation phase
    val_loss = trainer.val(dice_loss)
    
    # 4. Log results
    logger.info(f'{epoch+1}\t{train_loss:.4f}\t{val_loss:.4f}')
    
    # 5. Save best checkpoint
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        save_bestcheckpoint(state, save_dir)
    
    # 6. Save periodic checkpoints (sau epoch 25)
    if epoch > 25 and epoch % checkpoint_freq == 0:
        save_checkpoint(state, epoch, save_dir)
```

#### **2.6. Training Step (train):**
```python
def train(self, scaler, dice_loss):
    self.net.train()
    
    for batch in train_loader:
        # 1. Load batch
        volume_batch, label_batch = batch['image'], batch['label']
        
        # 2. Generate edge ground truth
        edges = get_gt_bnd(label_batch.numpy())  # Boundary từ mask
        
        # 3. Move to device (CPU/GPU)
        volume_batch = volume_batch.to(device)
        label_batch = label_batch.to(device)
        edges = edges.to(device)
        
        # 4. Forward pass (với mixed precision nếu GPU)
        with autocast(enabled=(device.type == 'cuda')):
            o3, o2, o1, oe = self.net(volume_batch)
            
            # 5. Compute losses
            loss3 = structure_loss(o3, label_batch)  # WCE + IoU
            loss2 = structure_loss(o2, label_batch)
            loss1 = structure_loss(o1, label_batch)
            losse = dice_loss(oe, edges)            # Edge loss
            
            # 6. Total loss (weighted)
            loss = loss3 + loss2 + loss1 + 3*losse
        
        # 7. Backward pass
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_value_(net.parameters(), clip=0.5)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
    
    return average_loss
```

#### **2.7. Validation Step (val):**
```python
def val(self, dice_loss):
    self.net.eval()
    
    with torch.no_grad():
        for batch in val_loader:
            volume_batch, label_batch = batch['image'], batch['label']
            volume_batch = volume_batch.to(device)
            label_batch = label_batch.to(device)
            
            # Forward pass
            o3, o2, o1, oe = self.net(volume_batch)
            
            # Chỉ dùng o1 để tính loss
            loss = dice_loss(o1, label_batch)
    
    return average_loss
```

#### **2.8. Lưu Baseline Model:**
```python
# Sau khi training xong:
# Tìm best checkpoint (epoch có val_loss thấp nhất)
best_checkpoint = find_best_checkpoint(checkpoints_dir)

# Copy thành baseline.pth
shutil.copy(best_checkpoint, 'baseline.pth')
```

**Output:**
- `Experiments/Baseline_Human/da4/CTO_stitch_baseline/baseline.pth`
- `Experiments/Baseline_Human/da4/CTO_stitch_baseline/checkpoints/` (periodic checkpoints)
- `Experiments/Baseline_Human/da4/CTO_stitch_baseline/train.log` (training logs)

---

### **BƯỚC 3: EVALUATION** 📊

**File:** `CTOTrainer/evaluate_baseline.py`

**Mục đích:** Đánh giá model trên toàn bộ dataset, tính metrics và lưu predictions.

#### **3.1. Khởi tạo Inference:**
```python
opt = BaselineTestOptions(isTrain=False)
opt.parse()

# Cấu hình:
- model_path: 'baseline.pth'
- root_dir: 'data/Human_Baseline'
- save_dir: 'evaluation/'
- save_flag: True (lưu ảnh predictions)
- flip: True (TTA)
- rotate: True (TTA)
```

#### **3.2. Load Model:**
```python
infer = BaselineInference(opt)
infer.set_network()

# Trong set_network():
1. Khởi tạo model: CTO_stitchvit(num_class=2)
2. Load checkpoint: torch.load('baseline.pth', map_location=device)
3. Xử lý state_dict:
   - Nếu GPU: giữ nguyên 'module.' prefix
   - Nếu CPU: remove 'module.' prefix
4. Load weights: net.load_state_dict(state_dict)
5. Set eval mode: net.eval()
```

#### **3.3. Load Data:**
```python
infer.set_dataloader()

# Override để load TẤT CẢ data cho test:
class AllDataDataset(Dataset):
    def __init__(self, imgs, masks, filenames, transform):
        self.imgs = imgs        # Từ img.npy
        self.masks = masks      # Từ mask.npy
        self.filenames = filenames  # Từ filename.npy
        self.transform = transform  # Test transform (resize + normalize)
    
    def __getitem__(self, idx):
        img = self.imgs[idx]
        mask = self.masks[idx]
        name = self.filenames[idx]
        
        # Apply transform
        transformed = transform(image=img, mask=mask)
        img = transformed['image']  # Tensor (3, 256, 256)
        mask = transformed['mask']   # Tensor (256, 256)
        
        return {'image': img, 'label': mask, 'name': name}

test_loader = DataLoader(AllDataDataset(...), batch_size=2, shuffle=False)
```

#### **3.4. Evaluation Loop (run):**
```python
for batch in test_loader:
    input, gt, name = batch['image'], batch['label'], batch['name']
    input = input.to(device)
    
    # 1. Test Time Augmentation (TTA)
    tta = TTA_2d(flip=True, rotate=True)
    input_list = tta.img_list(input)  # List các augmented inputs
    
    # 2. Forward pass cho mỗi augmentation
    o3_list, o2_list, o1_list, oe_list = [], [], [], []
    
    for x in input_list:
        x = torch.from_numpy(x.copy()).to(device)
        with torch.no_grad():
            o3, o2, o1, oe = self.net(x)
            
            # Convert to probabilities
            o3_prob = F.softmax(o3, dim=1)[:, 1].cpu().numpy()
            o2_prob = F.softmax(o2, dim=1)[:, 1].cpu().numpy()
            o1_prob = F.softmax(o1, dim=1)[:, 1].cpu().numpy()
            oe_prob = torch.sigmoid(oe)[:, 0].cpu().numpy()
            
            o3_list.append(o3_prob)
            o2_list.append(o2_prob)
            o1_list.append(o1_prob)
            oe_list.append(oe_prob)
    
    # 3. Inverse TTA (đưa về orientation gốc)
    o3_list = tta.img_list_inverse(o3_list)
    o2_list = tta.img_list_inverse(o2_list)
    o1_list = tta.img_list_inverse(o1_list)
    oe_list = tta.img_list_inverse(oe_list)
    
    # 4. Average TTA outputs
    o3_avg = np.mean(o3_list, axis=0)
    o2_avg = np.mean(o2_list, axis=0)
    o1_avg = np.mean(o1_list, axis=0)
    oe_avg = np.mean(oe_list, axis=0)
    
    # 5. Binarize prediction (dùng o1)
    pred = (o1_avg > 0.5).astype(np.uint8)
    
    # 6. Post-processing
    for j in range(pred.shape[0]):
        pred[j] = post_process(pred[j])  # Remove small components, smooth edges
        
        # 7. Compute metrics
        metrics = compute_metrics(pred[j], gt[j].numpy(), ['p_recall', 'p_precision', 'p_F1', 'miou'])
        all_result.update(metrics)
        
        # 8. Save images
        if save_flag:
            filename = os.path.basename(name[j])
            base_name = os.path.splitext(filename)[0]
            
            # Save tất cả outputs
            imageio.imwrite(f'{base_name}_img.png', denormalize(input[j]))
            imageio.imwrite(f'{base_name}_gt.png', gt[j] * 255)
            imageio.imwrite(f'{base_name}_o3.png', o3_avg[j] * 255)
            imageio.imwrite(f'{base_name}_o2.png', o2_avg[j] * 255)
            imageio.imwrite(f'{base_name}_o1.png', o1_avg[j] * 255)
            imageio.imwrite(f'{base_name}_oe.png', oe_avg[j] * 255)
            imageio.imwrite(f'{base_name}_pred.png', pred[j] * 255)

# 9. Print và lưu metrics
print_metrics(all_result.avg)
save_csv('test_results.csv', all_result.avg)
```

**Output:**
- `Experiments/.../evaluation/test_results.csv` (metrics)
- `Experiments/.../evaluation/img/*_img.png` (30 ảnh gốc)
- `Experiments/.../evaluation/img/*_gt.png` (30 ground truth)
- `Experiments/.../evaluation/img/*_pred.png` (30 predictions)
- `Experiments/.../evaluation/img/*_o3.png` (30 raw o3)
- `Experiments/.../evaluation/img/*_o2.png` (30 raw o2)
- `Experiments/.../evaluation/img/*_o1.png` (30 raw o1)
- `Experiments/.../evaluation/img/*_oe.png` (30 edge maps)

---

### **BƯỚC 4: VISUALIZATION** 🎨

**File:** `CTOTrainer/visualization.py`

**Mục đích:** Tạo các hình visualization từ kết quả evaluation.

#### **4.1. Prediction Grid:**
```python
visualize_predictions_from_files(img_dir, num_samples=10)

# Tạo grid 9 cột:
1. Input          - Ảnh gốc
2. Ground Truth   - Mask thật
3. Raw o3         - Output từ layer sâu nhất
4. Raw o2         - Output từ layer giữa
5. Raw o1         - Output từ layer gần nhất
6. Raw oe (edge)  - Edge attention map
7. Final Pred (o) - Prediction cuối cùng
8. Cleaned Final  - Prediction sau post-processing
9. Final Overlay  - Overlay mask lên ảnh gốc

# Lưu: predictions_grid.png
```

#### **4.2. Metrics Table:**
```python
visualize_evaluation_table(metrics_csv_path)

# Đọc CSV và tạo bảng text:
- p_recall: XX.XX%
- p_precision: XX.XX%
- p_F1: XX.XX%
- miou: XX.XX%

# Lưu: metrics_table.txt
```

#### **4.3. Training Curves:**
```python
plot_training_curves(metrics_csv_path)

# Vẽ đồ thị training (nếu có train log):
- X-axis: Epoch
- Y-axis: Loss / Metrics
- Lines: train_loss, val_loss

# Lưu: training_curves.png
```

**Output:**
- `Experiments/.../visualization/predictions_grid.png` (grid 10 samples, 9 cột)
- `Experiments/.../visualization/metrics_table.txt` (bảng metrics)
- `Experiments/.../visualization/training_curves.png` (đồ thị)
- `Experiments/.../visualization/*_visualization.png` (30 ảnh riêng lẻ)

---

## 🔧 CÁC FILE QUAN TRỌNG VÀ CHỨC NĂNG

### **1. Data Preparation:**
- **`prepare_baseline_data.py`**: Convert PNG+JSON → Numpy arrays
  - `load_json_mask()`: Parse Labelme JSON → mask
  - `prepare_baseline_dataset()`: Main function

### **2. Training:**
- **`CTOTrainer/train_baseline.py`**: Entry point cho training
  - `BaselineOptions`: Cấu hình training
  - `get_imglist_baseline()`: Patch DataLoader cho fold=-1
  - `main()`: Chạy training và lưu baseline.pth

- **`CTOTrainer/network_trainer.py`**: Trainer class
  - `CTOTrainer.__init__()`: Detect device (CPU/GPU)
  - `set_network()`: Khởi tạo model
  - `train()`: Training step với deep supervision
  - `val()`: Validation step
  - `run()`: Training loop

- **`CTOTrainer/options.py`**: Cấu hình options
  - `CTO_Options`: Inherit từ MedISeg Options
  - Parse arguments và set defaults

### **3. Model Architecture:**
- **`CTOTrainer/network/CTO_net_Stitch_ViT.py`**: CTO StitchViT model
  - `CTO_stitchvit`: Main model class
  - `forward()`: Returns (o3, o2, o1, oe)

- **`CTOTrainer/network/Res2Net.py`**: CNN backbone
  - `res2net50_v1b_26w_4s()`: Res2Net-50 với pretrained weights

### **4. Loss Functions:**
- **`CTOTrainer/util.py`**:
  - `structure_loss()`: WCE + IoU loss
  - `get_gt_bnd()`: Generate boundary từ mask

### **5. Evaluation:**
- **`CTOTrainer/evaluate_baseline.py`**: Evaluation script
  - `BaselineInference`: Inference class
  - `set_network()`: Load model
  - `set_dataloader()`: Load TẤT CẢ data
  - `run()`: Evaluation loop với TTA

### **6. Visualization:**
- **`CTOTrainer/visualization.py`**: Visualization utilities
  - `visualize_predictions_from_files()`: Tạo prediction grid
  - `visualize_evaluation_table()`: Tạo metrics table
  - `plot_training_curves()`: Vẽ training curves

### **7. Data Loading:**
- **`MedISeg/unet2d/NetworkTrainer/dataloaders/dataload.py`**:
  - `get_imglist()`: Load và split data (5-fold)
  - `DataFolder`: Dataset class

- **`MedISeg/unet2d/NetworkTrainer/dataloaders/get_transform.py`**:
  - `get_transform()`: Data augmentation pipelines
  - `task='da4'`: Strong augmentation (geometric + color)

### **8. Post-processing:**
- **`MedISeg/unet2d/NetworkTrainer/utils/post_process.py`**:
  - `TTA_2d`: Test Time Augmentation
  - `post_process()`: Remove small components, smooth edges

### **9. Metrics:**
- **`MedISeg/unet2d/NetworkTrainer/utils/accuracy.py`**:
  - `compute_metrics()`: Tính Recall, Precision, F1, mIoU

---

## 📊 CÁC THAM SỐ QUAN TRỌNG

### **Training:**
- `batch_size`: 2
- `train_epochs`: 50
- `lr`: 0.0001
- `task`: 'da4' (strong augmentation)
- `fold`: -1 (dùng TẤT CẢ data)
- `num_class`: 2 (background + foreground)
- `clip`: 0.5 (gradient clipping)

### **Model:**
- `model_name`: 'CTO_stitch_baseline'
- `backbone`: Res2Net-50
- `pretrained`: True (ImageNet weights)

### **Data:**
- `image_size`: 256x256
- `normalize`: ImageNet mean/std
- `augmentation`: 
  - Geometric: ShiftScaleRotate, Flip, Crop
  - Color: Brightness, Contrast, Gamma, CLAHE

### **Evaluation:**
- `TTA_flip`: True
- `TTA_rotate`: True
- `save_flag`: True (lưu ảnh predictions)

---

## 🎯 OUTPUT CUỐI CÙNG

Sau khi chạy toàn bộ pipeline, bạn sẽ có:

1. **Model:**
   - `Experiments/Baseline_Human/da4/CTO_stitch_baseline/baseline.pth`

2. **Evaluation Results:**
   - `Experiments/.../evaluation/test_results.csv` (metrics)
   - `Experiments/.../evaluation/img/` (30 ảnh predictions + outputs)

3. **Visualizations:**
   - `Experiments/.../visualization/predictions_grid.png` (grid 9 cột)
   - `Experiments/.../visualization/metrics_table.txt`
   - `Experiments/.../visualization/training_curves.png`
   - `Experiments/.../visualization/*_visualization.png` (30 ảnh riêng)

---

## 🚀 CÁCH CHẠY NHANH

```bash
# 1. Chuẩn bị dữ liệu
python prepare_baseline_data.py

# 2. Training
cd CTOTrainer
python train_baseline.py

# 3. Evaluation
python evaluate_baseline.py

# 4. Visualization
python visualization.py --img-dir ../Experiments/.../evaluation/img --num-samples 10
```

Hoặc dùng bash script:
```bash
./train_baseline.sh
```

---

## 📝 LƯU Ý

1. **CPU Support:** Code đã được patch để chạy trên CPU (không cần GPU)
2. **Data Format:** Phải convert sang Numpy format trước khi training
3. **Fold=-1:** Dùng TẤT CẢ data cho training (không split train/test)
4. **TTA:** Test Time Augmentation được dùng trong evaluation để tăng độ chính xác
5. **Deep Supervision:** Model có 3 outputs (o3, o2, o1) với loss riêng cho mỗi output
6. **Edge Loss:** Có thêm edge loss (oe) để học boundary tốt hơn

---

**Tài liệu này mô tả chi tiết toàn bộ luồng code từ đầu đến cuối. Nếu có thắc mắc, hãy xem lại các file source code tương ứng.**


