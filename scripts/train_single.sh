# ============================================
# train_single.sh - Train a single model
# Usage: bash scripts/train_single.sh <model_name>
# ============================================

#!/bin/bash

if [ $# -eq 0 ]; then
    echo "Usage: bash scripts/train_single.sh <model_name>"
    echo "Available models:"
    echo "  - lstm"
    echo "  - kalformer"
    echo "  - lstm_attention"
    echo "  - lstm_transformer"
    echo "  - lstm_attention_kan"
    echo "  - lstm_transformer_attention"
    echo "  - kan_only"
    echo "  - kan_mlp"
    exit 1
fi

MODEL_NAME=$1

echo "Training model: $MODEL_NAME"

mkdir -p logs
mkdir -p checkpoints/$MODEL_NAME

export PYTHONPATH="${PYTHONPATH}:$(pwd)"

case $MODEL_NAME in
    "lstm")
        python train_lstm.py --config config/config.yaml \
            --output_log logs/lstm_training_log.csv \
            --checkpoint_dir checkpoints/lstm
        ;;
    "kalformer")
        python train_kalformer.py --config config/config.yaml \
            --output_log logs/kalformer_training_log.csv \
            --checkpoint_dir checkpoints/kalformer
        ;;
    "lstm_attention")
        python train_lstm_attention.py --config config/config.yaml \
            --output_log logs/lstm_plus_attention_training_log.csv \
            --checkpoint_dir checkpoints/lstm_attention
        ;;
    "lstm_transformer")
        python train_lstm_transformer.py --config config/config.yaml \
            --output_log logs/lstm_plus_transformer_training_log.csv \
            --checkpoint_dir checkpoints/lstm_transformer
        ;;
    "lstm_attention_kan")
        python train_lstm_attention_kan.py --config config/config.yaml \
            --output_log logs/lstm_plus_attention_plus_kan_training_log.csv \
            --checkpoint_dir checkpoints/lstm_attention_kan
        ;;
    "lstm_transformer_attention")
        python train_lstm_transformer_attention.py --config config/config.yaml \
            --output_log logs/lstm_transformer_plus_attention_training_log.csv \
            --checkpoint_dir checkpoints/lstm_transformer_attention
        ;;
    "kan_only")
        python train_kan_only.py --config config/config.yaml \
            --output_log logs/kan_only_training_log.csv \
            --checkpoint_dir checkpoints/kan_only
        ;;
    "kan_mlp")
        python train_kan_mlp.py --config config/config.yaml \
            --output_log logs/kan_mlp_training_log.csv \
            --checkpoint_dir checkpoints/kan_mlp
        ;;
    *)
        echo "Unknown model: $MODEL_NAME"
        exit 1
        ;;
esac

echo "Training completed for $MODEL_NAME"