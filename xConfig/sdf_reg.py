import argparse
from xConfig.common import get_opts_common

def get_sdf_opts():
    parser = argparse.ArgumentParser()
    get_opts_common(parser)
    parser.set_defaults(in_features=3)
    parser.set_defaults(out_features=1)

    # RFF encoding
    parser.set_defaults(ffn_scale=10)
    parser.set_defaults(mapping_input=256)

    parser.add_argument('--res', type=int, default=512, help='resolution (N^3) of the mesh, same for xyz')
    parser.add_argument('--mcubes_thres', type=float, default=0.5, help='Threshold for marching cubes')

    parser.set_defaults(batch_size=100_000)
    parser.set_defaults(num_epochs=10)
    parser.set_defaults(check_val_every_n_epoch=5)
    parser.set_defaults(save_dir='logs/sdf_regression')
    parser.add_argument('--data_path', type=str, default='data/sdf_regression/preprocessed/lucy.npy',
                        help='path to the mesh to fit')

    return parser.parse_args()