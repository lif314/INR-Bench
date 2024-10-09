import argparse

def get_opts_common(parser):
    parser.add_argument('--img_wh', nargs="+", type=int, default=[256, 256],
                        help='resolution (img_w, img_h) of the image')
    
    parser.add_argument('--arch', type=str, default='mlp',
                        choices=['mlp', 'kan'],
                        help='Model Arch')
    
    # MLP Activations
    parser.add_argument('--act', type=str, default='relu',
                        choices=[
                                # MLP
                                'relu', 'ff', 'siren', 'siren_org', 
                                 'gabor', 'bacon','gaussian', 'quadratic',
                                'multi-quadratic','laplacian', 'super-gaussian', 'expsin',
                                # KAN
                                'bspline','grbf', 'rbf', 'taylor',
                                 'fourier', 'fcn', 'fcn_interpo',
                                 'chebyshev', 'jacobi', 'bessel',
                                 'chebyshev2', 'finonacci', 'hermite',
                                 'legendre', 'gegenbauer', 'lucas',
                                 'laguerre', 'mexican_hat', 'morlet',
                                 'dog', 'meyer', 'shannon', 'bump'],
                        help='network structure')
    
    parser.add_argument('--opt', type=str, default='adam',
                        choices=['schedulefree', 'adam'],
                        help='network structure')
    
    # # KAN Basis Functions
    # parser.add_argument('--kan_act', type=str, default='fourier',
    #                     choices=['bspline','grbf', 'rbf', 'taylor',
    #                              'fourier', 'fcn', 'fcn_interpo',
    #                              'chebyshev', 'jacobi', 'bessel',
    #                              'chebyshev2', 'finonacci', 'hermite',
    #                              'legendre', 'gegenbauer', 'lucas',
    #                              'laguerre', 'mexican_hat', 'morlet',
    #                              'dog', 'meyer', 'shannon', 'bump'],
    #                     help='KAN basis functions')
    
    parser.add_argument('--pe_type', type=str, default='None',
                        choices=['NeRF', 'RFF'],
                        help='positional encoding')
    
    ###### Positional Encoding
    # FFN
    parser.add_argument('--ffn_scale', type=float, default=100.)
    parser.add_argument('--mapping_input', type=int, default=32)
    
    # NeRF
    parser.add_argument('--num_frequencies', type=int, default=4)
    # parser.add_argument('--disable_use_nyquist', action='store_false', help='')

    # SIREN
    parser.add_argument('--hidden_omega_0', type=float, default=30.,
                        help='omega in siren')
    
    
    parser.add_argument('--in_features', type=int, default=1,
                        help='input dim of Network')
    parser.add_argument('--out_features', type=int, default=1,
                        help='out dim of Network')
   
    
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