import argparse
from xOpt.common import get_opts_common

def get_sdf_opts():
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
    parser.set_defaults(save_dir='logs/sdf_regression')
    parser.add_argument('--input_path', type=str, default='data/shape/occupancies/preprocessed_lucy.npy',
                        help='path to the mesh to fit')

    return parser.parse_args()