import argparse
from xConfig.common import get_opts_common


def get_denoising_opts():
    parser = argparse.ArgumentParser()
    get_opts_common(parser)
    parser.set_defaults(in_features=2)
    parser.set_defaults(out_features=3)
    parser.set_defaults(input_grid_size=256)
    parser.set_defaults(hidden_grid_size=5)
    parser.set_defaults(output_grid_size=3)
    
    # siren
    parser.set_defaults(first_omega_0=10.) # Change it from 5 to 20 according to the noise level; higher noise -> lower omega values)
    parser.set_defaults(omega_0=30.)
    parser.set_defaults(outermost_linear=True)

    parser.set_defaults(batch_size=8192*2)
    parser.set_defaults(save_dir='logs/image_denoising')

    # Create a noisy image using realistic sensor measurement
        # tau = photon_tau # Photon noise
        # noise_snr = noise_snr # Readout noise
    parser.add_argument('--photon_tau', type=float, default=4e1)
    parser.add_argument('--noise_snr', type=float, default=2)
    
    parser.add_argument('--data_path', type=str, default='data/image_denoising/0055.png',
                        help='path to the image to reconstruct')
   
    return parser.parse_args()