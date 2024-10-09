import trimesh
import sys
import os

# # Load the .dae file using trimesh
# dae_file = 'logs/sdf/fourier_753/version_0/preprocessed_lucy_4.dae'
# mesh_trimesh = trimesh.load(dae_file)

# # Save the mesh as a .ply file
# ply_file = 'preprocessed_lucy_4.ply'
# mesh_trimesh.export(ply_file)

if __name__ == "__main__":
    dae_path = sys.argv[1]
    mesh_trimesh = trimesh.load(dae_path)
    ply_file = dae_path.replace('dae', 'ply')
    mesh_trimesh.export(ply_file)