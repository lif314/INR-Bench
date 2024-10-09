cd ..

export CUDA_VISIBLE_DEVICES=0

# 150K
python train_grad.py --arch kan --kan_basis rbf \
    --input_grid_size 16 \
    --hidden_grid_size 8 \
    --output_grid_size 8 \
    --exp_name rbf_16_88

# 152K
python train_grad.py --arch kan --kan_basis rbf \
    --input_grid_size 32 \
    --hidden_grid_size 8 \
    --output_grid_size 8 \
    --exp_name rbf_32_88

# 156K
python train_grad.py --arch kan --kan_basis rbf \
    --input_grid_size 64 \
    --hidden_grid_size 8 \
    --output_grid_size 8 \
    --exp_name rbf_64_88

# 181K
python train_grad.py --arch kan --kan_basis rbf \
    --input_grid_size 256 \
    --hidden_grid_size 8 \
    --output_grid_size 8 \
    --exp_name rbf_256_88

# 214K
python train_grad.py --arch kan --kan_basis rbf \
    --input_grid_size 512 \
    --hidden_grid_size 8 \
    --output_grid_size 8 \
    --exp_name rbf_512_88