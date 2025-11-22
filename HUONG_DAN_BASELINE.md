# 🎯 HƯỚNG DẪN TRAIN BASELINE MODEL

## ✅ **ĐÃ HOÀN THÀNH:**

1. ✅ **Data đã được prepare:**
   - 📁 Location: `data/Human_Baseline/NumpyData/`
   - 📊 Samples: 30 ảnh (từ 3 folders Human)
   - ✅ Format: img.npy, mask.npy, filename.npy

2. ✅ **Scripts đã sẵn sàng:**
   - `prepare_baseline_data.py` - Convert data (đã chạy xong)
   - `CTOTrainer/train_baseline.py` - Training script
   - `train_baseline.sh` - Bash script để chạy

---

## 🚀 **CÁCH CHẠY:**

### **Option 1: Dùng bash script (Khuyến nghị)**

```bash
cd /Users/vuhaituan/Downloads/CTO-main

# Activate venv của bạn (nếu có)
source venv/bin/activate  # hoặc source ../venv/bin/activate

# Chạy training
./train_baseline.sh
```

### **Option 2: Chạy trực tiếp**

```bash
cd /Users/vuhaituan/Downloads/CTO-main

# Activate venv
source venv/bin/activate  # hoặc venv của bạn

# Chạy training
cd CTOTrainer
python train_baseline.py \
    --task da4 \
    --name CTO_baseline \
    --fold -1 \
    --train-train-epochs 50 \
    --train-batch-size 2 \
    --train-lr 0.0001 \
    --train-workers 2 \
    --train-gpus 0
```

---

## 📊 **THÔNG SỐ TRAINING:**

```
Dataset:     30 ảnh Human (tất cả 3 folders)
Epochs:      50
Batch size:  2
Learning rate: 0.0001
Fold:        -1 (dùng TẤT CẢ data, không split)
Augmentation: da4 (strong augmentation)
Device:      CPU (nếu không có GPU)
```

---

## 📁 **OUTPUT:**

Sau khi training xong, model sẽ được lưu tại:

```
Experiments/Baseline_Human/da4/CTO_baseline/baseline.pth
```

**File này chứa:**
- `state_dict`: Model weights
- `epoch`: Số epoch đã train
- `model_name`: "CTO_baseline"
- `num_classes`: 2
- `fold`: -1
- `dataset`: "Human_Baseline"

---

## ⏱️ **THỜI GIAN DỰ KIẾN:**

- **CPU:** ~2-3 giờ (50 epochs, 30 samples, batch_size=2)
- **GPU:** ~30-45 phút

---

## 🔍 **KIỂM TRA KẾT QUẢ:**

```bash
# Kiểm tra baseline.pth đã được tạo chưa
ls -lh Experiments/Baseline_Human/da4/CTO_baseline/baseline.pth

# Xem training log
tail -50 Experiments/Baseline_Human/da4/CTO_baseline/logs/train_log.txt

# Xem checkpoints
ls -lh Experiments/Baseline_Human/da4/CTO_baseline/checkpoints/
```

---

## 🎉 **SAU KHI TRAINING XONG:**

Model `baseline.pth` sẽ sẵn sàng để:
- ✅ Inference trên ảnh mới
- ✅ Fine-tune trên dataset khác
- ✅ So sánh với models khác
- ✅ Deploy vào production

---

## ⚠️ **LƯU Ý:**

1. **Venv:** Đảm bảo đã activate venv có đầy đủ packages:
   - torch
   - numpy
   - cv2 (opencv-python)
   - albumentations
   - scikit-image
   - scikit-learn
   - thop

2. **Data:** Đã có 30 samples (3 ảnh không có mask nên bị bỏ)

3. **Fold -1:** Dùng TẤT CẢ data cho training (không có test set)

4. **Validation:** 20% cuối của data sẽ dùng làm validation set

---

## 🐛 **TROUBLESHOOTING:**

### Lỗi: "ModuleNotFoundError"
```bash
# Cài packages thiếu
pip install torch numpy opencv-python albumentations scikit-image scikit-learn thop
```

### Lỗi: "CUDA out of memory"
```bash
# Giảm batch size
--train-batch-size 1
```

### Lỗi: "No such file or directory: data/Human_Baseline"
```bash
# Chạy lại prepare data
python3 prepare_baseline_data.py
```

---

**🎊 CHÚC BẠN TRAINING THÀNH CÔNG! 🎊**

