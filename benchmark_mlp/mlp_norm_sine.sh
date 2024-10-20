export CUDA_VISIBLE_DEVICES=1


python image_regression.py --arch mlp --act sine --save_dir logs/mlp_norm --exp_name sine_norm --save_vis
python image_regression.py --arch mlp --act sine --norm batch --save_dir logs/mlp_norm --exp_name batch --save_vis
python image_regression.py --arch mlp --act sine --norm layer --save_dir logs/mlp_norm --exp_name layer --save_vis
python image_regression.py --arch mlp --act sine --norm cross --save_dir logs/mlp_norm --exp_name cross --save_vis
python image_regression.py --arch mlp --act sine --norm global --save_dir logs/mlp_norm --exp_name global --save_vis