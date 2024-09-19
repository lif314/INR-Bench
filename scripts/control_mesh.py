import open3d as o3d
import numpy as np
import matplotlib.pyplot as plt
import sys

if __name__ == "__main__":
    # Load the .dae file using trimesh
    # dae_file = 'logs/sdf/fourier_753/version_0/preprocessed_lucy_4.dae'
    # mesh_trimesh = trimesh.load(dae_file)

    # Save the mesh as a .ply file
    ply_file = sys.argv[1]
    # mesh_trimesh.export(ply_file)

    # Load the .ply file using Open3D
    mesh_open3d = o3d.io.read_triangle_mesh(ply_file)

    # Compute the normals of the mesh
    mesh_open3d.compute_vertex_normals()

    # Get the vertex normals
    normals = np.asarray(mesh_open3d.vertex_normals)

    # Normalize the normal vectors to the range [0, 1] for color mapping
    normals_min = normals.min(axis=0)
    normals_max = normals.max(axis=0)
    normals_normalized = (normals - normals_min) / (normals_max - normals_min)

    # Apply a colormap (e.g., viridis) to the normalized normals
    # cividis  magma
    colormap = plt.cm.cividis
    colors = colormap(normals_normalized)[:, :, :3]  # Drop the alpha channel

    # Assign colors to the vertices
    mesh_open3d.vertex_colors = o3d.utility.Vector3dVector(colors.reshape(-1, 3))

    # Rotate the mesh to achieve the desired orientation
    R = mesh_open3d.get_rotation_matrix_from_xyz((np.pi / 1.9, np.pi, -np.pi / 10))  # Example rotation
    mesh_open3d.rotate(R, center=mesh_open3d.get_center())

    # Create a visualizer object
    o3d.visualization.draw_geometries([mesh_open3d], mesh_show_back_face=True)
