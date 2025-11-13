# Copyright (c) Meta Platforms, Inc. and affiliates.

import blenderproc as bproc
import argparse
import bpy
import numpy as np
import os
from scipy.io import loadmat, savemat

parser = argparse.ArgumentParser()
parser.add_argument(
    "--mvpmsData-folder",
    required=True,
    help="Path to the `mvpmsData` subfolder of the `DiLiGenT-MV` folder.",
)
parser.add_argument(
    "--output-folder",
    required=True,
    help=(
        "Path to the the output folder, which will contain subfolders with name format "
        "`obj_name`PNG/view_`view_idx`."
    ),
)
parser.add_argument(
    "--obj-name", required=True, choices=["bear", "buddha", "cow", "pot2", "reading"]
)
parser.add_argument("--view-idx", required=True, choices=[str(i) for i in range(1, 21)])

args = parser.parse_args()
mvpmsData_folder = args.mvpmsData_folder
output_folder = args.output_folder
obj_name = args.obj_name
view_idx = int(args.view_idx)

# Initialize BlenderProc.
bproc.init()
# Load the mesh.
assert view_idx in range(1, 21)
mesh_path = os.path.join(mvpmsData_folder, f"{obj_name}PNG", "mesh_Gt.ply")

output_folder = os.path.join(output_folder, f"{obj_name}PNG", f"view_{view_idx:02d}")
os.makedirs(output_folder, exist_ok=False)

print(f"\033[92mSaving renderings to '{output_folder}'.\033[0m")

obj = bproc.loader.load_obj(mesh_path)[0]

# Set up the camera.
resolution_x, resolution_y = 612, 512

# - Load the intrinsics.
calib_results = loadmat(
    os.path.join(mvpmsData_folder, f"{obj_name}PNG", "Calib_Results.mat")
)
cam_K = calib_results["KK"].astype(np.float32)

cam_K_orig = cam_K.copy()

bproc.camera.set_resolution(image_width=resolution_x, image_height=resolution_y)

clip_start = 0.01
clip_end = 100000.0

bproc.camera.set_intrinsics_from_K_matrix(
    K=cam_K_orig,
    image_width=resolution_x,
    image_height=resolution_y,
    clip_start=clip_start,
    clip_end=clip_end,
)

# - Load the extrinsics.
R_CW = calib_results[f"Rc_{view_idx}"]
t_CW = calib_results[f"Tc_{view_idx}"]
T_CW = np.eye(4)
T_CW[:3, :3] = R_CW
T_CW[:3, [3]] = t_CW

T_WC = np.linalg.inv(T_CW)
cam2world_matrix = T_WC
cam2world_matrix = bproc.math.change_source_coordinate_frame_of_transformation_matrix(
    cam2world_matrix, ["X", "-Y", "-Z"]
)

bproc.camera.add_camera_pose(cam2world_matrix)

# Enable depth output.
bproc.renderer.enable_depth_output(activate_antialiasing=False)

# Render the scene.
data = bproc.renderer.render()

rendered_depth = data["depth"][0].copy()
invalid_depth_mask = rendered_depth == 1.0e10
rendered_depth[invalid_depth_mask] = np.nan
data["depth"] = [rendered_depth.copy()]

# Save the depth map to file.
savemat(
    os.path.join(output_folder, "depth_gt.mat"),
    {"depth_gt": data["depth"][0]},
)
