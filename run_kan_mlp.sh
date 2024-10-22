#!/bin/bash
export CUDA_VISIBLE_DEVICES=0


# Useing KAN for PE

# mlp_act=relu
# kan_act=fourier

# 264 K 25.60
# kan_hidden_layers=2
# kan_hidden_features=64
# input_grid_size=2
# hidden_grid_size=2
# output_grid_size=2
# mlp_hidden_features=256
# mlp_hidden_layers=3

# 273K 36.70
# kan_hidden_layers=4
# kan_hidden_features=64
# input_grid_size=3
# hidden_grid_size=3
# output_grid_size=3
# mlp_hidden_features=256
# mlp_hidden_layers=2


mlp_act=sine
kan_act=fourier

# 273K 43.40
kan_hidden_layers=4
kan_hidden_features=64
input_grid_size=3
hidden_grid_size=3
output_grid_size=3
mlp_hidden_features=256
mlp_hidden_layers=2

python image_regression.py --arch kan_mlp \
    --kan_act $kan_act \
    --mlp_act $mlp_act \
    --pe None \
    --batch_size 8192 \
    --kan_hidden_layers $kan_hidden_layers \
    --kan_hidden_features $kan_hidden_features \
    --input_grid_size $input_grid_size \
    --hidden_grid_size $hidden_grid_size \
    --output_grid_size $output_grid_size \
    --mlp_hidden_features $mlp_hidden_features \
    --mlp_hidden_layers $mlp_hidden_layers \
    --exp_name kan_mlp \
    --save_dir logs/image_regression/kan_mlp \
    --save_vis