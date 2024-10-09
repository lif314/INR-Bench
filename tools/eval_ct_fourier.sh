cd ..

export CUDA_VISIBLE_DEVICES=0

# 165K
python train_ct_recon.py --arch kan --kan_basis fourier \
    --input_grid_size 3 \
    --hidden_grid_size 5 \
    --output_grid_size 8 \
    --exp_name fourier_358

# 166K
python train_ct_recon.py --arch kan --kan_basis fourier \
    --input_grid_size 3 \
    --hidden_grid_size 5 \
    --output_grid_size 16 \
    --exp_name fourier_35_16

# 169K
python train_ct_recon.py --arch kan --kan_basis fourier \
    --input_grid_size 3 \
    --hidden_grid_size 5 \
    --output_grid_size 32 \
    --exp_name fourier_35_32

# 168K
python train_ct_recon.py --arch kan --kan_basis fourier \
    --input_grid_size 16 \
    --hidden_grid_size 5 \
    --output_grid_size 3 \
    --exp_name fourier_16_53

# 180K
python train_ct_recon.py --arch kan --kan_basis fourier \
    --input_grid_size 64 \
    --hidden_grid_size 5 \
    --output_grid_size 3 \
    --exp_name fourier_64_53

# 230K
python train_ct_recon.py --arch kan --kan_basis fourier \
    --input_grid_size 256 \
    --hidden_grid_size 5 \
    --output_grid_size 3 \
    --exp_name fourier_256_53
