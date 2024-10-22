import argparse
from xConfig.common import get_opts_common

def get_ct_opts():
    parser = argparse.ArgumentParser()
    get_opts_common(parser)
    parser.set_defaults(in_features=2)
    parser.set_defaults(out_features=1)

    # parser.set_defaults(input_grid_size=3)
    # parser.set_defaults(hidden_grid_size=5)
    # parser.set_defaults(output_grid_size=7)

    # Gaussian
    parser.set_defaults(gaussian_a=0.1)
    parser.set_defaults(gaussian_b=3.)
    parser.set_defaults(quadratic_a=1.)
    parser.set_defaults(gabor_a=1.)
    parser.set_defaults(gabor_b=1.)

    # RFF Encoding
    parser.set_defaults(ffn_scale=10)
    parser.set_defaults(mapping_input=32)

    parser.set_defaults(num_epochs=2000)
    
    # parser.set_defaults(img_wh=[512, 512])
    parser.set_defaults(img_wh=[256, 256])
    parser.set_defaults(batch_size=1) # Full image needed
    parser.set_defaults(save_dir='logs/ct_reconstruction')
    parser.add_argument('--data_path', type=str, default='data/ct_reconstruction/img_377.png',
                        help='path to the image to reconstruct')
    parser.add_argument('--proj', type=int, default=100, help='Number of CT measurements')

    return parser.parse_args()
