#!/bin/bash
export CUDA_VISIBLE_DEVICES=0

# dataseq=('00' '01' '02' '03' '04' '05' '06' '07' '08' '09')
dataseq=('00')

# pes=(None NeRF RFF)
pes=(NeRF RFF)

# norms=(none layer batch cross global)
norms=(layer batch cross global)
# norms=(layer batch)

# MLP+None 264K
# MLP+NeRF 275K
# MLP+RFF  280K 100, 32
# MLP+RFF  396K 10, 256

activations=(
    # relu
    # prelu
    # scaled-sine
    # sine
    # dualrbf
    # gaussian
    # laplacian
    # super-gaussian
    # quadratic
    # multi-quadratic
    expsin
    sinc
    realgabor
    gabor
    sigmoid
    tanh
)

for dataname in "${dataseq[@]}"
do
    data_path=data/image_regression/$dataname.jpg
    for nonlin in "${activations[@]}"
    do
        for pe in "${pes[@]}"
        do
            for norm in "${norms[@]}"
            do
                save_dir=logs/benchmark_mlp/image_regression/$dataname/"PE_${pe}_${norm}"
                python image_regression.py --arch mlp \
                    --act $nonlin \
                    --pe $pe \
                    --save_dir $save_dir \
                    --batch_size 8192 \
                    --data_path $data_path \
                    --norm $norm \
                    --save_vis
            done
        done
    done
done