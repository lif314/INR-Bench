cd ..

export CUDA_VISIBLE_DEVICES=1

# 149K
# python train_ct_recon.py --arch kan --kan_basis bspline \
#     --input_grid_size 8 \
#     --hidden_grid_size 8 \
#     --output_grid_size 8 \
#     --exp_name bspline_888

# # 101K
# python train_ct_recon.py --arch kan --kan_basis bspline \
#     --input_grid_size 16 \
#     --hidden_grid_size 5 \
#     --output_grid_size 3 \
#     --exp_name bspline_16_53

# # 107K
# python train_ct_recon.py --arch kan --kan_basis bspline \
#     --input_grid_size 64 \
#     --hidden_grid_size 5 \
#     --output_grid_size 3 \
#     --exp_name bspline_64_53

# # 131K
# python train_ct_recon.py --arch kan --kan_basis bspline \
#     --input_grid_size 256 \
#     --hidden_grid_size 5 \
#     --output_grid_size 3 \
#     --exp_name bspline_256_53

# # 150K
# python train_ct_recon.py --arch kan --kan_basis bspline \
#     --input_grid_size 16 \
#     --hidden_grid_size 8 \
#     --output_grid_size 8 \
#     --exp_name bspline_16_88

# # 152K
# python train_ct_recon.py --arch kan --kan_basis bspline \
#     --input_grid_size 32 \
#     --hidden_grid_size 8 \
#     --output_grid_size 8 \
#     --exp_name bspline_32_88

# # 156K
# python train_ct_recon.py --arch kan --kan_basis bspline \
#     --input_grid_size 64 \
#     --hidden_grid_size 8 \
#     --output_grid_size 8 \
#     --exp_name bspline_64_88

# # 181K
# python train_ct_recon.py --arch kan --kan_basis bspline \
#     --input_grid_size 256 \
#     --hidden_grid_size 8 \
#     --output_grid_size 8 \
#     --exp_name bspline_256_88


# # 282K
# python train_ct_recon.py --arch kan --kan_basis bspline \
#     --input_grid_size 16 \
#     --hidden_grid_size 16 \
#     --output_grid_size 16 \
#     --exp_name bspline_16x3

# 153K
# python train_ct_recon.py --arch kan --kan_basis bspline \
#     --input_grid_size 8 \
#     --hidden_grid_size 8 \
#     --output_grid_size 64 \
#     --exp_name bspline_88_64

# 216K
python train_ct_recon.py --arch kan --kan_basis bspline \
    --hidden_layers 4 \
    --hidden_features 64 \
    --input_grid_size 16 \
    --hidden_grid_size 8 \
    --output_grid_size 8 \
    --exp_name bspline_16_88_lr

# 269K
python train_ct_recon.py --arch kan --kan_basis bspline \
    --hidden_layers 5 \
    --hidden_features 64 \
    --input_grid_size 16 \
    --hidden_grid_size 8 \
    --output_grid_size 8 \
    --exp_name bspline5_64_16_88_lr

# 323K
python train_ct_recon.py --arch kan --kan_basis bspline \
    --hidden_layers 6 \
    --hidden_features 64 \
    --input_grid_size 16 \
    --hidden_grid_size 8 \
    --output_grid_size 8 \
    --exp_name bspline6_64_16_88_lr

# 646 K
python train_ct_recon.py --arch kan --kan_basis bspline \
    --hidden_layers 3 \
    --hidden_features 128 \
    --input_grid_size 16 \
    --hidden_grid_size 8 \
    --output_grid_size 8 \
    --exp_name bspline3_128_16_88_lr