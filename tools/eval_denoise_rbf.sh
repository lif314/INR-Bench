cd ..

export CUDA_VISIBLE_DEVICES=0

# # 150K
# python train_denoising.py --arch kan --kan_basis rbf \
#     --input_grid_size 8 \
#     --hidden_grid_size 8 \
#     --output_grid_size 8 \
#     --exp_name rbf_888

# # 101K
# python train_denoising.py --arch kan --kan_basis rbf \
#     --input_grid_size 16 \
#     --hidden_grid_size 5 \
#     --output_grid_size 3 \
#     --exp_name rbf_16_53

# # 107K
# python train_denoising.py --arch kan --kan_basis rbf \
#     --input_grid_size 64 \
#     --hidden_grid_size 5 \
#     --output_grid_size 3 \
#     --exp_name rbf_64_53

# # 132K
# python train_denoising.py --arch kan --kan_basis rbf \
#     --input_grid_size 256 \
#     --hidden_grid_size 5 \
#     --output_grid_size 3 \
#     --exp_name rbf_256_53

# # 264K
# # python train_denoising.py --arch siren --exp_name siren
# python train_denoising.py --arch kan --kan_basis fourier \
#     --input_grid_size 8 \
#     --hidden_grid_size 8 \
#     --output_grid_size 3 \
#     --exp_name fourier_888

# 151K
python train_denoising.py --arch kan --kan_basis rbf \
    --input_grid_size 16 \
    --hidden_grid_size 8 \
    --output_grid_size 8 \
    --exp_name rbf_16_88

# 153K
python train_denoising.py --arch kan --kan_basis rbf \
    --input_grid_size 32 \
    --hidden_grid_size 8 \
    --output_grid_size 8 \
    --exp_name rbf_32_88

# 157K
python train_denoising.py --arch kan --kan_basis rbf \
    --input_grid_size 64 \
    --hidden_grid_size 8 \
    --output_grid_size 8 \
    --exp_name rbf_64_88

# 182K
python train_denoising.py --arch kan --kan_basis rbf \
    --input_grid_size 256 \
    --hidden_grid_size 8 \
    --output_grid_size 8 \
    --exp_name rbf_256_88


# 215K
python train_denoising.py --arch kan --kan_basis rbf \
    --input_grid_size 512 \
    --hidden_grid_size 8 \
    --output_grid_size 8 \
    --exp_name rbf_512_88
