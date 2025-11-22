#!/bin/bash
# Script để train baseline model

cd "$(dirname "$0")"

echo "🚀 BẮT ĐẦU TRAINING BASELINE"
echo "============================================================"
echo "📁 Dataset: Human (30 samples)"
echo "🎯 Model: CTO baseline"
echo "⏱️  Epochs: 50"
echo "💾 Output: baseline.pth"
echo "============================================================"

# Kiểm tra venv
if [ -d "venv" ]; then
    echo "✅ Tìm thấy venv, đang activate..."
    source venv/bin/activate
elif [ -d "../venv" ]; then
    echo "✅ Tìm thấy venv ở thư mục cha, đang activate..."
    source ../venv/bin/activate
else
    echo "⚠️  Không tìm thấy venv!"
    echo "   Hãy tạo venv: python3 -m venv venv"
    echo "   Sau đó activate: source venv/bin/activate"
    echo "   Và cài packages: pip install -r requirements.txt"
    exit 1
fi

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

echo ""
echo "============================================================"
if [ -f "../Experiments/Baseline_Human/da4/CTO_baseline/baseline.pth" ]; then
    echo "✅ HOÀN THÀNH! Baseline model đã được lưu:"
    echo "   Experiments/Baseline_Human/da4/CTO_baseline/baseline.pth"
    ls -lh "../Experiments/Baseline_Human/da4/CTO_baseline/baseline.pth"
else
    echo "⚠️  Training đã chạy xong nhưng chưa tìm thấy baseline.pth"
    echo "   Kiểm tra: Experiments/Baseline_Human/da4/CTO_baseline/"
fi

