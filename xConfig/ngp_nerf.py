import argparse
from xConfig.common import get_opts_common

def get_ngp_nerf_opts():
    parser = argparse.ArgumentParser()
    get_opts_common(parser)
    parser.set_defaults(in_features=3) # xyz
    parser.set_defaults(out_features=3) # rgb

    # Model Arch
    parser.add_argument('--ngp_pe', type=str, default='Hash',
                        choices=['Hash', 'NeRF', 'RFF', 'None'],
                        help='positional encoding')

    # dataset parameters
    parser.add_argument('--data_path', type=str, default='data/neural_radiance_filed/nerf_synthetic/lego',
                        help='root directory of dataset')
    
    parser.add_argument('--dataset_name', type=str, default='nerf',
                        choices=['nerf', 'nsvf', 'colmap', 'nerfpp', 'rtmv'],
                        help='which dataset to train/test')
    parser.add_argument('--split', type=str, default='train',
                        choices=['train', 'trainval', 'trainvaltest'],
                        help='use which split to train')
    parser.add_argument('--downsample', type=float, default=1.0,
                        help='downsample factor (<=1.0) for the images')
    
    parser.add_argument('--sh_levels', type=int, default=4,
                        help='number of SH level for Dir Encoding')
    


    # model parameters
    parser.add_argument('--scale', type=float, default=0.5,
                        help='scene scale (whole scene must lie in [-scale, scale]^3')
    parser.add_argument('--use_exposure', action='store_true', default=False,
                        help='whether to train in HDR-NeRF setting')

    # loss parameters
    parser.add_argument('--distortion_loss_w', type=float, default=0,
                        help='''weight of distortion loss (see losses.py),
                        0 to disable (default), to enable,
                        a good value is 1e-3 for real scene and 1e-2 for synthetic scene
                        ''')
    # training options
    parser.set_defaults(batch_size=8192)

    parser.add_argument('--ray_sampling_strategy', type=str, default='all_images',
                        choices=['all_images', 'same_image'],
                        help='''
                        all_images: uniformly from all pixels of ALL images
                        same_image: uniformly from all pixels of a SAME image
                        ''')
    parser.set_defaults(num_epochs=10)

    parser.add_argument('--num_gpus', type=int, default=1,
                        help='number of gpus')
    parser.set_defaults(lr=1e-2)
    
    # experimental training options
    parser.add_argument('--optimize_ext', action='store_true', default=False,
                        help='whether to optimize extrinsics')
    parser.add_argument('--random_bg', action='store_true', default=False,
                        help='''whether to train with random bg color (real scene only)
                        to avoid objects with black color to be predicted as transparent
                        ''')

    # validation options
    parser.add_argument('--eval_lpips', action='store_true', default=False,
                        help='evaluate lpips metric (consumes more VRAM)')
    parser.add_argument('--val_only', action='store_true', default=False,
                        help='run only validation (need to provide ckpt_path)')
    parser.add_argument('--no_save_test', action='store_true', default=False,
                        help='whether to save test image and video')

    # misc
    parser.set_defaults(save_dir='logs/ngp_nerf')
    
    parser.add_argument('--val_dir', type=str, default='logs/ngp_nerf/scene/results',
                        help='experiment log dir')
    
    parser.set_defaults(exp_name='exp')

    parser.add_argument('--ckpt_path', type=str, default=None,
                        help='pretrained checkpoint to load (including optimizers, etc)')
    parser.add_argument('--weight_path', type=str, default=None,
                        help='pretrained checkpoint to load (excluding optimizers, etc)')
    

    return parser.parse_args()
