cd ..

export CUDA_VISIBLE_DEVICES=0

# # 150K
# python train_sr.py --arch kan --kan_basis rbf \
#     --input_grid_size 8 \
#     --hidden_grid_size 8 \
#     --output_grid_size 8 \
#     --exp_name rbf_888

# # 101K
# python train_sr.py --arch kan --kan_basis rbf \
#     --input_grid_size 16 \
#     --hidden_grid_size 5 \
#     --output_grid_size 3 \
#     --exp_name rbf_16_53

# # 107K
# python train_sr.py --arch kan --kan_basis rbf \
#     --input_grid_size 64 \
#     --hidden_grid_size 5 \
#     --output_grid_size 3 \
#     --exp_name rbf_64_53

# # 132K
# python train_sr.py --arch kan --kan_basis rbf \
#     --input_grid_size 256 \
#     --hidden_grid_size 5 \
#     --output_grid_size 3 \
#     --exp_name rbf_256_53


# # 151K
# python train_sr.py --arch kan --kan_basis rbf \
#     --input_grid_size 16 \
#     --hidden_grid_size 8 \
#     --output_grid_size 8 \
#     --exp_name rbf_16_88

# # 153
# python train_sr.py --arch kan --kan_basis rbf \
#     --input_grid_size 32 \
#     --hidden_grid_size 8 \
#     --output_grid_size 8 \
#     --exp_name rbf_32_88

# # 157K
# python train_sr.py --arch kan --kan_basis rbf \
#     --input_grid_size 64 \
#     --hidden_grid_size 8 \
#     --output_grid_size 8 \
#     --exp_name rbf_64_88

# # 182
# python train_sr.py --arch kan --kan_basis rbf \
#     --input_grid_size 256 \
#     --hidden_grid_size 8 \
#     --output_grid_size 8 \
#     --exp_name rbf_256_88

# # 215K
# python train_sr.py --arch kan --kan_basis rbf \
#     --input_grid_size 512 \
#     --hidden_grid_size 8 \
#     --output_grid_size 8 \
#     --exp_name rbf_512_88

# # 262K
# python train_sr.py --arch kan --kan_basis rbf \
#     --input_grid_size 512 \
#     --hidden_grid_size 8 \
#     --output_grid_size 256 \
#     --exp_name rbf_512_8_256

# 188K
python train_sr.py --arch kan --kan_basis rbf \
    --hidden_layers 5 \
    --hidden_features 64 \
    --input_grid_size 16 \
    --hidden_grid_size 8 \
    --output_grid_size 8 \
    --exp_name rbf5_64_16_88

python train_sr.py --arch kan --kan_basis rbf \
    --hidden_layers 6 \
    --hidden_features 64 \
    --input_grid_size 16 \
    --hidden_grid_size 8 \
    --output_grid_size 8 \
    --exp_name rbf6_64_16_88

python train_sr.py --arch kan --kan_basis rbf \
    --hidden_layers 3 \
    --hidden_features 128 \
    --input_grid_size 16 \
    --hidden_grid_size 8 \
    --output_grid_size 8 \
    --exp_name rbf3_128_16_88