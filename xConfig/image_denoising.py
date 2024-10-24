import argparse
from xConfig.common import get_opts_common


def get_denoising_opts():
    parser = argparse.ArgumentParser()
    get_opts_common(parser)
    parser.set_defaults(in_features=2)
    parser.set_defaults(out_features=3)
    # parser.set_defaults(input_grid_size=256)
    # parser.set_defaults(hidden_grid_size=5)
    # parser.set_defaults(output_grid_size=3)

    parser.set_defaults(batch_size=16384)
    parser.set_defaults(save_dir='logs/image_denoising')

     # Sine
    parser.set_defaults(sine_w0=30.)
    parser.set_defaults(sine_w=30.)
    # gaussian
    parser.set_defaults(gaussian_a=0.1)
    parser.set_defaults(gaussian_b=1.)
    # quadratic
    parser.set_defaults(quadratic_a=1.0)
    # Gabor
    parser.set_defaults(gabor_a=1.)
    parser.set_defaults(gabor_b=1.)

    # RFF encoding
    parser.set_defaults(ffn_scale=10)
    parser.set_defaults(mapping_input=32)

    # Create a noisy image using realistic sensor measurement
        # tau = photon_tau # Photon noise
        # noise_snr = noise_snr # Readout noise
    parser.add_argument('--photon_tau', type=float, default=4e1)
    parser.add_argument('--noise_snr', type=float, default=2)
    
    parser.add_argument('--data_path', type=str, default='data/image_denoising/0055.png',
                        help='path to the image to reconstruct')
   
    return parser.parse_args()