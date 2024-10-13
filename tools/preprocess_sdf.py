import argparse
import trimesh
from einops import rearrange
import numpy as np
from pysdf import SDF
from tqdm import tqdm
import os

def get_opts():
    parser = argparse.ArgumentParser()

    parser.add_argument('--path', type=str, default='meshes/bunny.ply',
                        help='path to the object to reconstruct')
    parser.add_argument('--output_path', type=str, default='data/sdf_regression',
                        help='path to the object to reconstruct')
    parser.add_argument('--N', type=int, default=512,
                        help='resolution (N^3) of the mesh, same for xyz')
    parser.add_argument('--M', type=int, default=1,
                        help='''number of samples inside each cell to predict
                        gt occupancy value. Larger value yields more precise result.
                        Must be a ODD CUBIC number (M=1, with larger T is also fine).
                        ''')
    parser.add_argument('--T', type=int, default=5,
                        help='''For complex mesh (typically non-watertight),
                        infer sdf multiple times and take the average.
                        Must be a ODD number (around 5~9 is enough).
                        ''')
    return parser.parse_args()



# From https://github.com/kwea123/MINER_pl/blob/master/preprocess_mesh.py
def volume_preprocessing(N, M, T, mesh_path):
    
    # N, M, T = args.N, args.M, args.T
    assert M%2 == 1, 'M must be an odd cubic number!!'
    assert T%2 == 1, 'T must be an odd number!!'
    cbrtM = int(M**(1/3))

    o = trimesh.load(mesh_path, force='mesh', skip_materials=True)
    bbox = np.amax(o.vertices, 0)-np.amin(o.vertices, 0)
    mesh_whl = bbox/2
    o.vertices -= np.amax(o.vertices, 0)-mesh_whl # center the mesh
    mesh_whl *= 1.02 # give some margin
    xs = np.linspace(-mesh_whl[0], mesh_whl[0], cbrtM*N)
    ys = np.linspace(-mesh_whl[1], mesh_whl[1], cbrtM*N)
    zs = np.linspace(-mesh_whl[2], mesh_whl[2], cbrtM*N)
    occ = np.zeros((N, N, N, 1), np.float32)

    print('Computing occupancy values ...')
    for t in tqdm(range(T)):
        f = SDF(o.vertices, o.faces) # the sdf is different each time...
        for i, z in enumerate(tqdm(zs[::cbrtM])):
            xyz_ = np.stack(np.meshgrid(xs, ys, zs[i*cbrtM:(i+1)*cbrtM]), -1).reshape(-1, 3)
            occ_ = f.contains(xyz_).reshape(cbrtM*N, cbrtM*N, cbrtM)
            occ_ = rearrange(occ_, '(h a) (w b) c -> (a b c) h w',
                             a=cbrtM, b=cbrtM, c=cbrtM, h=N, w=N).mean(0)
            occ[:, :, i, 0] += occ_.astype(np.float32)

    occ = (occ>T/2).astype(bool)
    
    return np.packbits(occ), mesh_whl

if __name__ == '__main__':
    args = get_opts()

    occ_im, mesh_whl = volume_preprocessing(args.N, args.M, args.T, args.path)
    occ_gt_im, _ = volume_preprocessing(128, args.M, args.T, args.path)

    data = {'im': occ_im, 'mesh_whl': mesh_whl, 'gt_im': occ_gt_im}

    os.makedirs(args.output_path + 'occupancies', exist_ok=True)
    base = os.path.basename(args.path)
    save_path = args.output_path + f'occupancies/preprocessed_{os.path.splitext(base)[0]}.npy'
    np.save(save_path, data)
    print(f'Occupancy saved to {save_path} !')

