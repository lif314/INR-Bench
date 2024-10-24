#!/bin/bash
export CUDA_VISIBLE_DEVICES=1

task=image_regression
kan_act=chebyshev
# mlp_act=sine
pe=None

# 264K 
kan_num_layers=3
kan_layer_width=128
input_grid_size=2
hidden_grid_size=2
output_grid_size=2
mlp_layer_width=256
mlp_num_layers=4

activations=(
    relu
    prelu
    scaled-sine
    sine
    dualrbf
    gaussian
    laplacian
    super-gaussian
    quadratic
    multi-quadratic
    expsin
    sinc
    realgabor
    gabor
    sigmoid
    tanh
)


for mlp_act in "${activations[@]}"
do
    save_dir=logs/benchmark_kanmlp/$task/$kan_act
    python $task.py --arch kanmlp \
        --kan_act $kan_act \
        --mlp_act $mlp_act \
        --pe $pe \
        --batch_size 8192 \
        --kan_layer_width $kan_layer_width \
        --kan_num_layers $kan_num_layers \
        --input_grid_size $input_grid_size \
        --hidden_grid_size $hidden_grid_size \
        --output_grid_size $output_grid_size \
        --mlp_num_layers $mlp_num_layers \
        --mlp_layer_width $mlp_layer_width \
        --save_dir $save_dir \
        --save_vis
done