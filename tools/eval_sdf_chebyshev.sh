cd ..

export CUDA_VISIBLE_DEVICES=1

# 83.2 K
python train_sdf.py --arch kan --kan_basis chebyshev \
    --hidden_layers 4 \
    --hidden_features 64 \
    --exp_name cheby_4_64