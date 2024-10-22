#!/bin/bash
export CUDA_VISIBLE_DEVICES=0

tasks=(
    'image_regression'
    'audio_regression'
    'image_inpainting'
    'image_denoising'
    'image_super_resolution'
    'ct_reconstruction'
    'poisson_gray'
    'poisson_gradient'
    'poisson_laplace'
    'sdf_regression'
)

# tasks=('ct_reconstruction')

# SDF
# 266 K iou=0.978
# kan_hidden_layers=2
# kan_hidden_features=128
# input_grid_size=4
# hidden_grid_size=4
# output_grid_size=4

# 264 K iou=0.969
# kan_hidden_layers=4
# kan_hidden_features=128
# input_grid_size=2
# hidden_grid_size=2
# output_grid_size=2


# Image Regression
# 168K 33.20
# kan_hidden_layers=4
# kan_hidden_features=64
# input_grid_size=3
# hidden_grid_size=5
# output_grid_size=8

# 255K 24.00
# kan_hidden_layers=3
# kan_hidden_features=64
# input_grid_size=512
# hidden_grid_size=5
# output_grid_size=3

# 266K 36.00
# kan_hidden_layers=4
# kan_hidden_features=64
# input_grid_size=3
# hidden_grid_size=8
# output_grid_size=8

# 266K 36.70
# kan_hidden_layers=4
# kan_hidden_features=64
# input_grid_size=1
# hidden_grid_size=8
# output_grid_size=8

# 269K 19.70
# kan_hidden_layers=4
# kan_hidden_features=64
# input_grid_size=3
# hidden_grid_size=8
# output_grid_size=16



# 266K 
kan_num_layers=6
kan_layer_width=64
input_grid_size=3
hidden_grid_size=8
output_grid_size=8

pes=(None NeRF RFF)
# pes=(None)

for task in "${tasks[@]}"
do
    for pe in "${pes[@]}"
    do
        save_dir=logs/benchmark_kan/$task/"PE_${pe}"
        python $task.py --arch kan \
            --act fourier \
            --pe $pe \
            --save_dir $save_dir \
            --kan_num_layers $kan_num_layers \
            --kan_layer_width $kan_layer_width \
            --input_grid_size $input_grid_size \
            --hidden_grid_size $hidden_grid_size \
            --output_grid_size $output_grid_size \
            --save_vis
    done
done