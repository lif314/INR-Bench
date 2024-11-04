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

tasks=(
    # 'image_regression'
    'audio_regression'
    # 'image_inpainting'
    # 'image_denoising'
    # 'image_super_resolution'
    # 'ct_reconstruction'
    # 'poisson_gray'
    # 'poisson_gradient'
    # 'poisson_laplace'
    # 'sdf_regression'
)

# task=image_regression
kan_act=fourier
# mlp_act=sine
pe=None

# 288K
kan_num_layers=3
kan_layer_width=64
input_grid_size=1024
hidden_grid_size=3
output_grid_size=3
mlp_layer_width=256
mlp_num_layers=3

activations=(
    # relu
    # prelu
    scaled-sine
    sine
    # dualrbf
    # gaussian
    # laplacian
    # super-gaussian
    # quadratic
    # multi-quadratic
    # expsin
    # sinc
    # realgabor
    # gabor
    # sigmoid
    # tanh
)

for task in "${tasks[@]}"
do
    for mlp_act in "${activations[@]}"
    do
        save_dir=logs/benchmark_kanmlp/$task/$kan_act
        python $task.py --arch kamp \
            --kan_act $kan_act \
            --mlp_act $mlp_act \
            --pe $pe \
            --kan_layer_width $kan_layer_width \
            --kan_num_layers $kan_num_layers \
            --input_grid_size $input_grid_size \
            --hidden_grid_size $hidden_grid_size \
            --output_grid_size $output_grid_size \
            --mlp_num_layers $mlp_num_layers \
            --mlp_layer_width $mlp_layer_width \
            --save_dir $save_dir \
            --sine_w0 30 \
            --save_vis
    done
done