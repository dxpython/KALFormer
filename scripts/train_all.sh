#!/bin/bash
# ============================================
# train_all.sh - Train all models
# ============================================

echo "=========================================="
echo "Training All Models"
echo "=========================================="

# Create necessary directories
mkdir -p logs
mkdir -p checkpoints
mkdir -p metrics_plots
mkdir -p result

# Set Python path
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# Train LSTM
echo "Training LSTM..."
python train_lstm.py --config config/config.yaml \
    --output_log logs/lstm_training_log.csv \
    --checkpoint_dir checkpoints/lstm \
    2>&1 | tee logs/lstm_train.log

# Train KALFormer
echo "Training KALFormer..."
python train_kalformer.py --config config/config.yaml \
    --output_log logs/kalformer_training_log.csv \
    --checkpoint_dir checkpoints/kalformer \
    2>&1 | tee logs/kalformer_train.log

# Train LSTM + Attention
echo "Training LSTM + Attention..."
python train_lstm_attention.py --config config/config.yaml \
    --output_log logs/lstm_plus_attention_training_log.csv \
    --checkpoint_dir checkpoints/lstm_attention \
    2>&1 | tee logs/lstm_attention_train.log

# Train LSTM + Transformer
echo "Training LSTM + Transformer..."
python train_lstm_transformer.py --config config/config.yaml \
    --output_log logs/lstm_plus_transformer_training_log.csv \
    --checkpoint_dir checkpoints/lstm_transformer \
    2>&1 | tee logs/lstm_transformer_train.log

# Train LSTM + Attention + KAN
echo "Training LSTM + Attention + KAN..."
python train_lstm_attention_kan.py --config config/config.yaml \
    --output_log logs/lstm_plus_attention_plus_kan_training_log.csv \
    --checkpoint_dir checkpoints/lstm_attention_kan \
    2>&1 | tee logs/lstm_attention_kan_train.log

# Train LSTM + Transformer + Attention
echo "Training LSTM + Transformer + Attention..."
python train_lstm_transformer_attention.py --config config/config.yaml \
    --output_log logs/lstm_transformer_plus_attention_training_log.csv \
    --checkpoint_dir checkpoints/lstm_transformer_attention \
    2>&1 | tee logs/lstm_transformer_attention_train.log

echo "=========================================="
echo "All models training completed!"
echo "=========================================="