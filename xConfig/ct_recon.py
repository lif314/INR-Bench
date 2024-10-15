import argparse
from xConfig.common import get_opts_common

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
    # parser.set_defaults(img_wh=[512, 512])
    parser.set_defaults(img_wh=[256, 256])
    parser.set_defaults(save_dir='logs/ct_reconstruction')
    # data/ct_reconstruction/LIDC-IDRI-slices/LIDC-IDRI-0001/nodule-0/images/slice-0.png
    parser.add_argument('--data_path', type=str, default='data/ct_reconstruction/img_377.png',
                        help='path to the image to reconstruct')
    parser.add_argument('--proj', type=int, default=150, help='Number of CT measurements')

    return parser.parse_args()
