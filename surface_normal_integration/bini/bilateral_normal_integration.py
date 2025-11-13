"""
Copyright (c) 2022 Xu Cao
Copyright (c) Meta Platforms, Inc. and affiliates.

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <http://www.gnu.org/licenses/>.

Adapted from https://github.com/xucao-42/bilateral_normal_integration/.
"""

import numpy as np
import time

from scipy.sparse.linalg import cg
from scipy.sparse import csr_matrix, spdiags, vstack

from surface_normal_integration.bini.misc import (
    construct_facets_from,
    move_bottom,
    move_left,
    move_right,
    move_top,
    sigmoid,
)


def generate_dx_dy(mask, nz_horizontal, nz_vertical, step_size=1):
    # pixel coordinates
    # o ---> horizontal positive
    # |
    # |
    # |
    # v vertical positive

    num_pixel = np.sum(mask)

    # Generate an integer index array with the same shape as the mask.
    pixel_idx = np.zeros_like(mask, dtype=int)

    # Assign a unique integer index to each True value in the mask.
    pixel_idx[mask] = np.arange(num_pixel)

    # Create boolean masks representing the presence of neighboring pixels in each
    # direction.
    has_left_mask = np.logical_and(move_right(mask), mask)
    has_right_mask = np.logical_and(move_left(mask), mask)
    has_bottom_mask = np.logical_and(move_top(mask), mask)
    has_top_mask = np.logical_and(move_bottom(mask), mask)

    # Extract the horizontal and vertical components of the normal vectors for the
    # neighboring pixels.
    nz_left = nz_horizontal[has_left_mask[mask]]
    nz_right = nz_horizontal[has_right_mask[mask]]
    nz_top = nz_vertical[has_top_mask[mask]]
    nz_bottom = nz_vertical[has_bottom_mask[mask]]

    # Create sparse matrices representing the partial derivatives for each direction.
    # The matrices are constructed using the extracted normal components and pixel
    # indices.
    data = np.stack([-nz_right / step_size, nz_right / step_size], -1).flatten()
    indices = np.stack(
        (pixel_idx[has_right_mask], pixel_idx[move_right(has_right_mask)]), -1
    ).flatten()
    indptr = np.concatenate(
        [np.array([0]), np.cumsum(has_right_mask[mask].astype(int) * 2)]
    )
    D_right = csr_matrix((data, indices, indptr), shape=(num_pixel, num_pixel))

    data = np.stack([-nz_left / step_size, nz_left / step_size], -1).flatten()
    indices = np.stack(
        (pixel_idx[move_left(has_left_mask)], pixel_idx[has_left_mask]), -1
    ).flatten()
    indptr = np.concatenate(
        [np.array([0]), np.cumsum(has_left_mask[mask].astype(int) * 2)]
    )
    D_left = csr_matrix((data, indices, indptr), shape=(num_pixel, num_pixel))

    data = np.stack([-nz_top / step_size, nz_top / step_size], -1).flatten()
    indices = np.stack(
        (pixel_idx[move_top(has_top_mask)], pixel_idx[has_top_mask]), -1
    ).flatten()
    indptr = np.concatenate(
        [np.array([0]), np.cumsum(has_top_mask[mask].astype(int) * 2)]
    )
    D_top = csr_matrix((data, indices, indptr), shape=(num_pixel, num_pixel))

    data = np.stack([-nz_bottom / step_size, nz_bottom / step_size], -1).flatten()
    indices = np.stack(
        (pixel_idx[has_bottom_mask], pixel_idx[move_bottom(has_bottom_mask)]), -1
    ).flatten()
    indptr = np.concatenate(
        [np.array([0]), np.cumsum(has_bottom_mask[mask].astype(int) * 2)]
    )
    D_bottom = csr_matrix((data, indices, indptr), shape=(num_pixel, num_pixel))

    # Return the four sparse matrices representing the partial derivatives for each
    # direction.
    return (D_right, D_left, D_top, D_bottom)


def bilateral_normal_integration(
    normal_map,
    normal_mask,
    k=2,
    depth_map=None,
    depth_mask=None,
    lambda1=0,
    K=None,
    step_size=1,
    max_iter=150,
    tol=1e-4,
    cg_max_iter=5000,
    cg_tol=1e-3,
    force_all_iters=False,
    optimize=True,
):
    """
    This function performs the bilateral normal integration algorithm, as described in
    the paper.
    It takes as input the normal map, normal mask, and several optional parameters to
    control the integration process.

    :param normal_map: A normal map, which is an image where each pixel's color encodes
        the corresponding 3D surface normal.
    :param normal_mask: A binary mask that indicates the region of interest in the
        normal_map to be integrated.
    :param k: A parameter that controls the stiffness of the surface. The smaller the k
        value, the smoother the surface appears (fewer discontinuities). If set as 0, a
        smooth surface is obtained (No discontinuities), and the iteration should end at
        step 2 since the surface will not change with iterations.
    :param depth_map: (Optional) An initial depth map to guide the integration process.
    :param depth_mask: (Optional) A binary mask that indicates the valid depths in the
        depth_map.
    :param lambda1 (Optional): A regularization parameter that controls the influence of
        the depth_map on the final result. Required when depth map is input. The larger
        the lambda1 is, the result more close to the initial depth map (fine details
        from the normal map are less reflected).
    :param K: (Optional) A 3x3 camera intrinsic matrix, used for perspective camera
        models. If not provided, the algorithm assumes an orthographic camera model.
    :param step_size: (Optional) The pixel size in the world coordinates. Default value
        is 1. Used only in the orthographic camera model. Default value should be fine,
        unless you know the true value of the pixel size in the world coordinates. Do
        not adjust it in perspective camera model.
    :param max_iter: (Optional) The maximum number of iterations for the optimization
        process. Default value is 150. If set as 1, a smooth surface is obtained (No
        discontinuities). Default value should be fine.
    :param tol: (Optional) The tolerance for the relative change in energy to determine
        the convergence of the optimization process. Default value is 1e-4. The larger,
        the iteration stops faster, but the discontinuity preservation quality might be
        worse. (fewer discontinuities) Default value should be fine.
    :param cg_max_iter: (Optional) The maximum number of iterations for the Conjugate
        Gradient solver. Default value is 5000. Default value should be fine.
    :param cg_tol: (Optional) The tolerance for the Conjugate Gradient solver. Default
        value is 1e-3. Default value should be fine.
    :param optimize (Optional) If false, no optimization is performed, and `None` is
        returned instead of a depth map.

    :return:
        - depth_map
        - n_z_u
        - n_z_v
        - normal_mask
    """
    # To avoid confusion, we list the coordinate systems in this code as follows
    #
    # pixel coordinates         camera coordinates     normal coordinates
    # o --- u                      z                              z
    # |                           /                              /
    # |                          o -- x                         o -- x
    # |                          |                              |
    # v                          y                              y
    #
    #
    #
    #
    #
    #                       (o is the optical center;
    #                        xy-plane is parallel to the image plane;
    #                        +z is the viewing direction.)
    #
    # The input normal map should be defined in the normal coordinates.
    normal_mask_orig = normal_mask.copy()
    num_normals = np.sum(normal_mask)
    projection = "orthographic" if K is None else "perspective"
    print(
        f"Running bilateral normal integration with k={k} in the {projection} case. \n"
        f"The number of normal vectors is {num_normals}."
    )

    nx = normal_map[normal_mask, 0]
    ny = normal_map[normal_mask, 1]
    nz = normal_map[normal_mask, 2]

    # Handle perspective and orthographic cases separately.
    if K is not None:  # Perspective.
        img_height, img_width = normal_mask.shape[:2]

        xx, yy = np.meshgrid(range(img_width), range(img_height))

        cx = K[0, 2]
        cy = K[1, 2]
        fx = K[0, 0]
        fy = K[1, 1]

        uu = xx[normal_mask] - cx
        vv = yy[normal_mask] - cy
        nz_u = uu * nx + vv * ny + fx * nz
        nz_v = uu * nx + vv * ny + fy * nz

        del xx, yy, uu, vv
    else:  # Orthographic.
        nz_u = nz.copy()
        nz_v = nz.copy()

    if optimize:
        (A_right, A_left, A_top, A_bottom) = generate_dx_dy(
            normal_mask, nz_horizontal=nz_u, nz_vertical=nz_v, step_size=step_size
        )

        # Construct the linear system.
        A = vstack((A_right, A_left, A_bottom, A_top))
        b = np.concatenate((-nx, -nx, -ny, -ny))

        total_num_equations = 4 * num_normals

        # Initialize variables for the optimization process.
        W = spdiags(
            0.5 * np.ones(total_num_equations),
            0,
            total_num_equations,
            total_num_equations,
            format="csr",
        )
        z = np.zeros(np.sum(normal_mask))
        energy = (A @ z - b).T @ W @ (A @ z - b)

        tic = time.time()

        energy_list = []
        if depth_map is not None:
            m = depth_mask[normal_mask].astype(int)
            M = spdiags(m, 0, num_normals, num_normals, format="csr")
            z_prior = (
                np.log(depth_map)[normal_mask]
                if K is not None
                else depth_map[normal_mask]
            )
        pbar = range(max_iter)

        # Optimization loop.
        for i in pbar:
            # Fix weights and solve for depths.
            A_mat = A.T @ W @ A
            b_vec = A.T @ W @ b
            if depth_map is not None:
                depth_diff = M @ (z_prior - z)
                depth_diff[depth_diff == 0] = np.nan
                offset = np.nanmean(depth_diff)
                z = z + offset
                A_mat += lambda1 * M
                b_vec += lambda1 * M @ z_prior
            D = spdiags(
                1 / np.clip(A_mat.diagonal(), 1e-5, None),
                0,
                num_normals,
                num_normals,
                format="csr",
            )  # Jacob preconditioner

            # ml = smoothed_aggregation_solver(A_mat, max_levels=4)  # AMG preconditioner, not very stable but faster than Jacob preconditioner.
            # D = ml.aspreconditioner(cycle='W')

            z, _ = cg(A_mat, b_vec, x0=z, M=D, maxiter=cg_max_iter, tol=cg_tol)

            # Update the weight matrices
            wu = sigmoid((A_left @ z) ** 2 - (A_right @ z) ** 2, k)
            wv = sigmoid((A_top @ z) ** 2 - (A_bottom @ z) ** 2, k)
            W = spdiags(
                np.concatenate((wu, 1 - wu, wv, 1 - wv)),
                0,
                4 * num_normals,
                4 * num_normals,
                format="csr",
            )

            # Check for convergence
            energy_old = energy
            energy = (A @ z - b).T @ W @ (A @ z - b)
            energy_list.append(energy)
            relative_energy = np.abs(energy - energy_old) / energy_old
            # pbar.set_description(
            #     f"step {i + 1}/{max_iter} energy: {energy:.3f} relative energy: {relative_energy:.3e}"
            # )

            if relative_energy < tol and (not force_all_iters):
                break
        toc = time.time()

        print(f"Total time: {toc - tic:.3f} sec")

        # Reconstruct the depth map and surface
        depth_map = np.ones_like(normal_mask, float) * np.nan
        depth_map[normal_mask] = z

        if K is not None:  # perspective
            depth_map = np.exp(depth_map)
        facets = construct_facets_from(normal_mask)
        if normal_map[:, :, -1].mean() < 0:
            facets = facets[:, [0, 1, 4, 3, 2]]
        # In the main paper, wu indicates the horizontal direction; wv indicates the
        # vertical direction.
        wu_map = np.ones_like(normal_mask) * np.nan
        wu_map[normal_mask] = wv

        wv_map = np.ones_like(normal_mask) * np.nan
        wv_map[normal_mask] = wu

        assert np.all(normal_mask == normal_mask_orig)
    else:
        depth_map = None

    return (depth_map, nz_u, nz_v, normal_mask)
