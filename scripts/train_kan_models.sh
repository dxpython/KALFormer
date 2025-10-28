 ============================================
# train_kan_models.sh - Train KAN models only
# ============================================

#!/bin/bash

echo "=========================================="
echo "Training KAN Models"
echo "=========================================="

# Create directories
mkdir -p logs
mkdir -p checkpoints/kan_models
mkdir -p metrics_plots

export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# Train KAN only
echo "Training KAN only..."
python train_kan_only.py --config config/config.yaml \
    --epochs 200 \
    --batch_size 32 \
    --learning_rate 0.001 \
    --output_log logs/kan_only_training_log.csv \
    2>&1 | tee logs/kan_only_train.log

# Train KAN + MLP
echo "Training KAN + MLP..."
python train_kan_mlp.py --config config/config.yaml \
    --epochs 200 \
    --batch_size 32 \
    --learning_rate 0.001 \
    --output_log logs/kan_mlp_training_log.csv \
    2>&1 | tee logs/kan_mlp_train.log

echo "KAN models training completed!"


# ============================================
# visualize.sh - Generate visualization plots
# ============================================

#!/bin/bash

echo "=========================================="
echo "Generating Visualizations"
echo "=========================================="

# Create result directory
mkdir -p result

# Check if training logs exist
if [ ! -f "logs/lstm_training_log.csv" ]; then
    echo "Error: Training logs not found. Please run training first."
    exit 1
fi

# Generate comparison plots
echo "Creating MSE and MAE comparison plots..."
python visualize_results.py --input_dir logs --output_dir result

echo "Visualizations saved to result/ directory"
echo "  - mse_comparison.png/pdf"
echo "  - mae_comparison.png/pdf"
