cd ..

export CUDA_VISIBLE_DEVICES=0

# 264K
# python train_denoising.py --arch siren --exp_name siren

# 169K
# python train_denoising.py --arch kan --kan_basis fourier \
#     --input_grid_size 16 \
#     --hidden_grid_size 5 \
#     --output_grid_size 3 \
#     --exp_name fourier_16_53

# 181K
# python train_denoising.py --arch kan --kan_basis fourier \
#     --input_grid_size 64 \
#     --hidden_grid_size 5 \
#     --output_grid_size 3 \
#     --exp_name fourier_64_53

# 230K
# python train_denoising.py --arch kan --kan_basis fourier \
#     --input_grid_size 256 \
#     --hidden_grid_size 5 \
#     --output_grid_size 3 \
#     --exp_name fourier_256_53

# 271K
# python train_denoising.py --arch gabor --exp_name gabor

# 263K
# python train_denoising.py --arch ff --exp_name ffn

# 269K
# python train_denoising.py --arch bacon --exp_name bacon


# 234K
python train_denoising.py --arch kan --kan_basis fourier \
    --input_grid_size 16 \
    --hidden_grid_size 7 \
    --output_grid_size 3 \
    --exp_name fourier_16_73

# 181K
python train_denoising.py --arch kan --kan_basis fourier \
    --input_grid_size 64 \
    --hidden_grid_size 7 \
    --output_grid_size 3 \
    --exp_name fourier_64_73

# 230K
python train_denoising.py --arch kan --kan_basis fourier \
    --input_grid_size 256 \
    --hidden_grid_size 7 \
    --output_grid_size 3 \
    --exp_name fourier_256_73
