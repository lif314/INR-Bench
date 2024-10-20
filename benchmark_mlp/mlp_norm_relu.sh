export CUDA_VISIBLE_DEVICES=1

python image_regression.py --arch mlp --act relu --save_dir logs/mlp_norm --exp_name relu_norm --save_vis
python image_regression.py --arch mlp --act relu --norm batch --save_dir logs/mlp_norm --exp_name batch --save_vis
python image_regression.py --arch mlp --act relu --norm layer --save_dir logs/mlp_norm --exp_name layer --save_vis
python image_regression.py --arch mlp --act relu --norm cross --save_dir logs/mlp_norm --exp_name cross --save_vis
python image_regression.py --arch mlp --act relu --norm global --save_dir logs/mlp_norm --exp_name global --save_vis
