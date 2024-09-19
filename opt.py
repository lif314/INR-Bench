import argparse

def get_opts_common(parser):
    parser.add_argument('--img_wh', nargs="+", type=int, default=[256, 256],
                        help='resolution (img_w, img_h) of the image')
    parser.add_argument('--use_pe', default=False, action='store_true',
                        help='use positional encoding or not')
    parser.add_argument('--arch', type=str, default='identity',
                        choices=['kan', 'relu', 'ff', 'siren', 'siren_org', 
                                 'gabor', 'bacon','gaussian', 'quadratic',
                                'multi-quadratic','laplacian', 'super-gaussian', 'expsin'],
                        help='network structure')
    
    parser.add_argument('--in_features', type=int, default=1,
                        help='input dim of Network')
    parser.add_argument('--out_features', type=int, default=1,
                        help='out dim of Network')
    # options for KAN
    parser.add_argument('--kan_basis', type=str, default='fourier',
                        choices=['bspline','grbf', 'rbf', 'taylor',
                                 'fourier', 'fcn', 'fcn_interpo',
                                 'chebyshev', 'jacobi', 'bessel',
                                 'chebyshev2', 'finonacci', 'hermite',
                                 'legendre', 'gegenbauer', 'lucas',
                                 'laguerre', 'mexican_hat', 'morlet',
                                 'dog', 'meyer', 'shannon', 'bump'],
                        help='KAN basis functions')
    
    parser.add_argument('--hidden_layers', type=int, default=4,
                        help='number of KAN hidden layers')
    parser.add_argument('--hidden_features', type=int, default=64,
                        help='number of KAN hidden layer dim')
    parser.add_argument('--degree', type=int, default=4,
                        help='number of KAN hidden layer dim')
    parser.add_argument('--input_grid_size', type=int, default=8,
                        help='number of KAN grid zise of first layer')
    parser.add_argument('--hidden_grid_size', type=int, default=8,
                        help='number of KAN grid zise of hidden layers')
    parser.add_argument('--output_grid_size', type=int, default=8,
                        help='number of KAN grid zise of output layer')
   

    parser.add_argument('--a', type=float, default=0.1)
    parser.add_argument('--b', type=float, default=1.)
    parser.add_argument('--act_trainable', default=False, action='store_true',
                        help='whether to train activation hyperparameter')

    parser.add_argument('--sc', type=float, default=0.1, # default 10.
                        help='fourier feature scale factor (std of the gaussian)')
    
    # options for SIREN
    parser.add_argument('--first_omega_0', type=float, default=30.,
                        help='omega in siren')
    parser.add_argument('--omega_0', type=float, default=30.,
                        help='omega in siren')
    parser.add_argument('--outermost_linear', type=bool, default=True,
                        help='outermost_linear in siren')
    parser.add_argument('--mlp_hidden_layers', type=int, default=4,
                        help='number of KAN hidden layers')
    parser.add_argument('--mlp_hidden_features', type=int, default=256,
                        help='number of KAN hidden layer dim')
    
    parser.add_argument('--batch_size', type=int, default=8192,
                        help='number of batch size')
    parser.add_argument('--lr', type=float, default=4e-4,
                        help='learning rate')
    parser.add_argument('--num_epochs', type=int, default=1000,
                        help='number of epochs')
    parser.add_argument('--check_val_every_n_epoch', type=int, default=20,
                        help='check val every n epoch')
    parser.add_argument('--save_dir', type=str, default='logs',
                        help='experiment log dir')
    parser.add_argument('--exp_name', type=str, default='exp',
                        help='experiment name')
    
def get_rgb_opts():
    parser = argparse.ArgumentParser()
    get_opts_common(parser)
    parser.set_defaults(in_features=2)
    parser.set_defaults(out_features=3)
    parser.set_defaults(input_grid_size=3)
    parser.set_defaults(hidden_grid_size=5)
    parser.set_defaults(output_grid_size=8)
    # siren
    parser.set_defaults(first_omega_0=30.)
    parser.set_defaults(omega_0=30.)
    parser.set_defaults(outermost_linear=True)

    parser.set_defaults(img_wh=[512, 512])
    parser.set_defaults(save_dir='logs/img_rgb')
    parser.add_argument('--image_path', type=str, default='data/uv_reg/fox.jpg',
                        help='path to the image to reconstruct')
   
    return parser.parse_args()

# Image Super Resolution
def get_sr_opts():
    parser = argparse.ArgumentParser()
    get_opts_common(parser)
    parser.set_defaults(in_features=2)
    parser.set_defaults(out_features=3)
    parser.set_defaults(lr=1e-4)

    parser.set_defaults(input_grid_size=3)
    parser.set_defaults(hidden_grid_size=5)
    parser.set_defaults(output_grid_size=8)
    # siren
    parser.set_defaults(first_omega_0=30.)
    parser.set_defaults(omega_0=30.)
    parser.set_defaults(outermost_linear=True)
   
    parser.set_defaults(check_val_every_n_epoch=100)
    parser.set_defaults(save_dir='logs/img_sr')
    parser.add_argument('--eval_train_every_epoch', type=int, default=100, # 100
                        help='')
    parser.add_argument('--upscale_factor', type=int, default=4,
                        help='Upscale factor for super-resolution (e.g., 4x larger output)')
    parser.add_argument('--image_path', type=str, default='data/sr/0882.png',
                        help='path to the image to reconstruct')
   
    return parser.parse_args()

def get_denoising_opts():
    parser = argparse.ArgumentParser()
    get_opts_common(parser)
    parser.set_defaults(in_features=2)
    parser.set_defaults(out_features=3)
    parser.set_defaults(input_grid_size=3)
    parser.set_defaults(hidden_grid_size=5)
    parser.set_defaults(output_grid_size=16)
    
    # siren
    parser.set_defaults(first_omega_0=10.) # Change it from 5 to 20 according to the noise level; higher noise -> lower omega values)
    parser.set_defaults(omega_0=30.)
    parser.set_defaults(outermost_linear=True)

    parser.set_defaults(img_wh=[510, 288]) # [2040, 1152] / 4, DIV2K Dataset
    parser.set_defaults(batch_size=8192*2)
    parser.set_defaults(save_dir='logs/img_denoising')
    parser.add_argument('--image_path', type=str, default='data/denoising/0055.png',
                        help='path to the image to reconstruct')
   
    return parser.parse_args()

def get_inpainting_opts():
    parser = argparse.ArgumentParser()
    get_opts_common(parser)
    parser.set_defaults(in_features=2)
    parser.set_defaults(out_features=3)
    parser.set_defaults(input_grid_size=3)
    parser.set_defaults(hidden_grid_size=5)
    parser.set_defaults(output_grid_size=8)

    # siren
    parser.set_defaults(first_omega_0=30.)
    parser.set_defaults(omega_0=1.)
    parser.set_defaults(outermost_linear=True)
    # parser.set_defaults(hidden_layers=4)
    # parser.set_defaults(hidden_features=256)

    parser.set_defaults(img_wh=[582, 572])
    parser.set_defaults(num_epochs=2000)
    parser.add_argument('--sampling_ratio', type=float, default=0.2,
                        help='The percentage of pixels used for training')
    parser.set_defaults(save_dir='logs/img_inpainting')
    parser.add_argument('--image_path', type=str, default='data/inpainting/celtic_spiral_knot.jpg',
                        help='path to the image to inpaint')
   
    return parser.parse_args()

def get_gray_opts():
    parser = argparse.ArgumentParser()
    get_opts_common(parser)
    parser.set_defaults(in_features=2)
    parser.set_defaults(out_features=1)

    # siren
    parser.set_defaults(outermost_linear=True)

    parser.set_defaults(save_dir='logs/img_gray')
    parser.add_argument('--image_path', type=str, default='data/uv_reg/camera.png',
                        help='path to the image to reconstruct')
    return parser.parse_args()

def get_grad_opts():
    parser = argparse.ArgumentParser()
    get_opts_common(parser)
    parser.set_defaults(in_features=2)
    parser.set_defaults(out_features=1)
    parser.set_defaults(input_grid_size=8)
    parser.set_defaults(hidden_grid_size=5)
    parser.set_defaults(output_grid_size=3)

    # siren
    parser.set_defaults(outermost_linear=True)

    parser.set_defaults(save_dir='logs/img_grad')
    parser.add_argument('--image_path', type=str, default='data/uv_reg/camera.png',
                        help='path to the image to reconstruct')
    return parser.parse_args()

def get_laplace_opts():
    parser = argparse.ArgumentParser()
    get_opts_common(parser)
    parser.set_defaults(in_features=2)
    parser.set_defaults(out_features=1)
    # siren
    parser.set_defaults(outermost_linear=True)
    parser.set_defaults(batch_size=16384) # 65536=256*256

    parser.set_defaults(save_dir='logs/img_laplace')
    parser.add_argument('--image_path', type=str, default='data/uv_reg/camera.png',
                        help='path to the image to reconstruct')
    return parser.parse_args()

def get_ct_opts():
    parser = argparse.ArgumentParser()
    get_opts_common(parser)
    parser.set_defaults(in_features=2)
    parser.set_defaults(out_features=1)
    parser.set_defaults(input_grid_size=3)
    parser.set_defaults(hidden_grid_size=5)
    parser.set_defaults(output_grid_size=7)

    # For siren
    parser.set_defaults(first_omega_0=30.)
    parser.set_defaults(omega_0=30.)
    parser.set_defaults(outermost_linear=True)

    parser.set_defaults(num_epochs=2000)
    parser.set_defaults(batch_size=1) # Full image needed
    parser.set_defaults(img_wh=[256, 256])
    parser.set_defaults(save_dir='logs/img_ct')
    parser.add_argument('--image_path', type=str, default='data/ct/img_377.png',
                        help='path to the image to reconstruct')
    parser.add_argument('--proj', type=int, default=150, help='Number of CT measurements')

    return parser.parse_args()

def get_occ_opts():
    parser = argparse.ArgumentParser()
    get_opts_common(parser)
    parser.set_defaults(in_features=3)
    parser.set_defaults(out_features=1)

    parser.set_defaults(hidden_layers=3)
    parser.set_defaults(hidden_features=64)
    parser.set_defaults(input_grid_size=7)
    parser.set_defaults(hidden_grid_size=3)
    parser.set_defaults(output_grid_size=3)
    
    # For siren
    parser.set_defaults(first_omega_0=30.)
    parser.set_defaults(omega_0=30.)
    parser.set_defaults(outermost_linear=True)

    parser.add_argument('--res', type=int, default=512, help='resolution (N^3) of the mesh, same for xyz')
    parser.add_argument('--mcubes_thres', type=float, default=0.5, help='Threshold for marching cubes')

    parser.set_defaults(batch_size=100_000)
    parser.set_defaults(num_epochs=5)
    parser.set_defaults(check_val_every_n_epoch=5)
    parser.set_defaults(save_dir='logs/occ')
    parser.add_argument('--input_path', type=str, default='data/shape/occupancies/preprocessed_lucy.npy',
                        help='path to the mesh to fit')

    return parser.parse_args()

def get_sdf_siren_opts():
    parser = argparse.ArgumentParser()
    get_opts_common(parser)
    parser.set_defaults(in_features=3)
    parser.set_defaults(out_features=1)
    parser.set_defaults(input_grid_size=3)
    parser.set_defaults(hidden_grid_size=5)
    parser.set_defaults(output_grid_size=7)
    
    # For siren
    parser.set_defaults(first_omega_0=30.)
    parser.set_defaults(omega_0=30.)
    parser.set_defaults(outermost_linear=True)

    parser.add_argument('--res', type=int, default=512, help='resolution (N^3) of the mesh, same for xyz')
    parser.add_argument('--mcubes_thres', type=float, default=0.5, help='Threshold for marching cubes')

    parser.set_defaults(batch_size=100_000)
    parser.set_defaults(num_epochs=1)
    parser.set_defaults(check_val_every_n_epoch=1)
    parser.set_defaults(save_dir='logs/sdf')
    parser.add_argument('--input_path', type=str, default='data/shape/occupancies/preprocessed_lucy.npy',
                        help='path to the mesh to fit')

    return parser.parse_args()


def get_get_helmholtz_opts():
    parser = argparse.ArgumentParser()
    get_opts_common(parser)
    parser.add_argument('--save_dir', type=str, default='logs/helmholtz', help='experiment log dir')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=2e-5, help='learning rate. default=2e-5')
    parser.add_argument('--num_epochs', type=int, default=50000, help='Number of epochs to train for.')
    parser.add_argument('--steps_til_summary', type=int, default=100,
                help='Time interval in seconds until tensorboard summary is saved.')
    return parser.parse_args()

def get_audio_opts():
    parser = argparse.ArgumentParser()
    get_opts_common(parser)
    parser.set_defaults(in_features=1)
    parser.set_defaults(out_features=1)
    parser.set_defaults(first_omega_0=3000.)
    parser.set_defaults(omega_0=30.)
    parser.set_defaults(outermost_linear=True)
    parser.set_defaults(input_grid_size=512)
    parser.set_defaults(hidden_grid_size=5)
    parser.set_defaults(output_grid_size=3)
    parser.set_defaults(save_dir='logs/audio')

    # siren
    parser.set_defaults(first_omega_0=3000.)

    parser.add_argument('--wav_path', type=str, default='data/audio/gt_bach.wav',
                        help='path to the image to reconstruct')
   
    return parser.parse_args()
