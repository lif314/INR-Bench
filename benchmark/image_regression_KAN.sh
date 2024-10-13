#!/bin/bash
export CUDA_VISIBLE_DEVICES=0

# dataseq=('00' '01' '02' '03' '04' '05' '06' '07' '08' '09')
dataseq=('00')

# pes=(NeRF RFF None)
pes=(None NeRF RFF)

basis_functions=(  
    'bspline'
    'fourier'    
    'grbf'  
    'rbf'  
    'taylor'  
    'fcn'  
    'fcn_interpo'  
    'chebyshev'  
    'jacobi'  
    'bessel'  
    'chebyshev2'  
    'fibonacci'
    'hermite'  
    'legendre'  
    'gegenbauer'  
    'lucas'  
    'laguerre'  
    'mexican_hat'  
    'morlet'  
    'dog'  
    'meyer'  
    'shannon'  
    'bump'  
    'relu'  
    'sine'  
    'bsrbf'  
)  


for dataname in "${dataseq[@]}"
do
    data_path=data/image_regression/$dataname.jpg
    for nonlin in "${basis_functions[@]}"
    do
        for pe in "${pes[@]}"
        do
            save_dir=logs/benchmark/image_regression_kan/$dataname/$pe

            python image_regression.py --arch kan \
                --act $nonlin \
                --pe $pe \
                --save_dir $save_dir \
                --exp_name $nonlin \
                --batch_size 8192 \
                --data_path $data_path \
                --save_vis
        done
    done
done

