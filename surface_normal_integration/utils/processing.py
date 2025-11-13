# Copyright (c) Meta Platforms, Inc. and affiliates.

import numpy as np

from scipy.ndimage import generic_filter
from typing import Dict, Optional, Union, Tuple

from surface_normal_integration.bini.misc import sigmoid


def compute_tangents_bearing_angles_neighbors(
    tan_bear_angle_x: np.ndarray,
    tan_bear_angle_y: np.ndarray,
    du_dv_to_channel_idx: Dict[Tuple[int], int],
    lambda_m: Union[float, str] = 0.5,
    k_sigmoid_lambda_m: Optional[Union[float, int]] = None,
    normals: Optional[np.ndarray] = None,
    normals_neighbor: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    assert tan_bear_angle_x.ndim == 2
    assert tan_bear_angle_x.shape == tan_bear_angle_y.shape
    H, W = tan_bear_angle_x.shape

    assert (normals is None) == (normals_neighbor is None)
    assert (k_sigmoid_lambda_m is not None) == (lambda_m == "n_dot_tau")
    if isinstance(lambda_m, float):
        if lambda_m < 0 or lambda_m > 1:
            print(
                f"\033[93m**** WARNING: Found value {lambda_m} for lambda_m , which is "
                "not in [0, 1]. ****\033[0m"
            )
    else:
        if lambda_m == "n_dot_tau":
            assert (normals is not None) and (normals_neighbor is not None)
            assert normals_neighbor.shape == (H, W, 3, 8)
            assert isinstance(k_sigmoid_lambda_m, (float, int))
        else:
            raise KeyError(f"Invalid value '{lambda_m}' for lambda_m.")

    tan_bear_angle_x_neighbor = np.zeros((H, W, 8))
    tan_bear_angle_y_neighbor = np.zeros((H, W, 8))
    for (du, dv), channel_idx in du_dv_to_channel_idx.items():
        tan_bear_angle_x_neighbor[..., channel_idx] = np.roll(
            tan_bear_angle_x.copy(), (-dv, -du), axis=(0, 1)
        )
        tan_bear_angle_x_neighbor[:, : max(0, -du)] = np.nan
        tan_bear_angle_x_neighbor[:, min(W, W - du) :] = np.nan
        tan_bear_angle_x_neighbor[: max(0, -dv)] = np.nan
        tan_bear_angle_x_neighbor[min(H, H - dv) :] = np.nan

        tan_bear_angle_y_neighbor[..., channel_idx] = np.roll(
            tan_bear_angle_y.copy(), (-dv, -du), axis=(0, 1)
        )
        tan_bear_angle_y_neighbor[:, : max(0, -du)] = np.nan
        tan_bear_angle_y_neighbor[:, min(W, W - du) :] = np.nan
        tan_bear_angle_y_neighbor[: max(0, -dv)] = np.nan
        tan_bear_angle_y_neighbor[min(H, H - dv) :] = np.nan

    if lambda_m == "n_dot_tau":
        tau_a_vec = np.stack(
            [tan_bear_angle_x, tan_bear_angle_y, np.ones_like(tan_bear_angle_x)],
            axis=-1,
        )
        tau_b_vec = np.stack(
            [
                tan_bear_angle_x_neighbor,
                tan_bear_angle_y_neighbor,
                np.ones_like(tan_bear_angle_x_neighbor),
            ],
            axis=-2,
        )
        n_a_dot_tau_a = np.einsum("ijk,ijk->ij", normals, tau_a_vec)[..., None]
        n_b_dot_tau_b = np.einsum("ijks,ijks->ijs", normals_neighbor, tau_b_vec)
        lambda_m = sigmoid(
            (n_a_dot_tau_a) ** 2 - (n_b_dot_tau_b) ** 2, k=k_sigmoid_lambda_m
        )

        assert lambda_m.shape == (H, W, 8)

    tan_bear_angle_x_half_neighbor = (1.0 - lambda_m) * tan_bear_angle_x[
        ..., None
    ] + lambda_m * tan_bear_angle_x_neighbor
    tan_bear_angle_y_half_neighbor = (1.0 - lambda_m) * tan_bear_angle_y[
        ..., None
    ] + lambda_m * tan_bear_angle_y_neighbor

    return (
        tan_bear_angle_x_neighbor,
        tan_bear_angle_y_neighbor,
        tan_bear_angle_x_half_neighbor,
        tan_bear_angle_y_half_neighbor,
    )


def compute_tangents_bearing_angles(
    point_map: Optional[np.ndarray],
    du_dv_to_channel_idx: Dict[Tuple[int], int],
    lambda_m: Union[float, str],
    k_sigmoid_lambda_m: Optional[Union[float, int]] = None,
    normals: Optional[np.ndarray] = None,
    normals_neighbor: Optional[np.ndarray] = None,
    pinhole_intrinsics_for_check: Optional[np.ndarray] = None,
    H=None,
    W=None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    assert (H is None) == (W is None)
    if pinhole_intrinsics_for_check is not None:
        assert pinhole_intrinsics_for_check.shape == (3, 3)
        fx = pinhole_intrinsics_for_check[0, 0]
        fy = pinhole_intrinsics_for_check[1, 1]
        cx = pinhole_intrinsics_for_check[0, 2]
        cy = pinhole_intrinsics_for_check[1, 2]

    if point_map is None:
        assert (
            (pinhole_intrinsics_for_check is not None)
            and (H is not None)
            and (W is not None)
        )
        # Compute tangents of the bearing angles from the intrinsics.
        u_image, v_image = np.meshgrid(np.arange(W), np.arange(H))
        tan_bear_angle_x = (u_image - cx) / fx
        tan_bear_angle_y = (v_image - cy) / fy
    else:
        assert point_map.ndim == 3 and point_map.shape[-1] == 3
        curr_H, curr_W = point_map.shape[:2]
        # Compute tangents of the bearing angles from the GT point cloud.
        if H is not None:
            assert curr_H == H and curr_W == W
        else:
            H = curr_H
            W = curr_W
        tan_bear_angle_x = point_map[..., 0] / point_map[..., 2]
        tan_bear_angle_y = point_map[..., 1] / point_map[..., 2]

        if pinhole_intrinsics_for_check is not None:
            u_image, v_image = np.meshgrid(np.arange(W), np.arange(H))
            assert np.all(
                np.isclose(
                    tan_bear_angle_x[np.logical_not(np.isnan(tan_bear_angle_x))],
                    (u_image[np.logical_not(np.isnan(tan_bear_angle_x))] - cx) / fx,
                )
            )
            assert np.all(
                np.isclose(
                    tan_bear_angle_y[np.logical_not(np.isnan(tan_bear_angle_y))],
                    (v_image[np.logical_not(np.isnan(tan_bear_angle_y))] - cy) / fy,
                )
            )

    (
        tan_bear_angle_x_neighbor,
        tan_bear_angle_y_neighbor,
        tan_bear_angle_x_half_neighbor,
        tan_bear_angle_y_half_neighbor,
    ) = compute_tangents_bearing_angles_neighbors(
        tan_bear_angle_x=tan_bear_angle_x,
        tan_bear_angle_y=tan_bear_angle_y,
        du_dv_to_channel_idx=du_dv_to_channel_idx,
        lambda_m=lambda_m,
        k_sigmoid_lambda_m=k_sigmoid_lambda_m,
        normals=normals,
        normals_neighbor=normals_neighbor,
    )

    if pinhole_intrinsics_for_check is not None:
        if lambda_m == 0.5:
            # Checks.
            for curr_du, curr_dv in du_dv_to_channel_idx.keys():
                # X.

                tan_bear_x_curr_du_dv = tan_bear_angle_x[
                    max(0, curr_dv) : min(H, H + curr_dv),
                    max(0, curr_du) : min(W, W + curr_du),
                ]
                tan_bear_angle_x_neighbor_curr_du_dv = tan_bear_angle_x_neighbor[
                    max(0, -curr_dv) : min(H, H - curr_dv),
                    max(0, -curr_du) : min(W, W - curr_du),
                    du_dv_to_channel_idx[(curr_du, curr_dv)],
                ]
                mask_both_valid = np.logical_and(
                    np.logical_not(np.isnan(tan_bear_x_curr_du_dv)),
                    np.logical_not(np.isnan(tan_bear_angle_x_neighbor_curr_du_dv)),
                )
                assert np.all(
                    tan_bear_x_curr_du_dv[mask_both_valid]
                    == tan_bear_angle_x_neighbor_curr_du_dv[mask_both_valid]
                )

                (tan_bear_angle_x_half_neighbor_curr_du_dv) = (
                    tan_bear_angle_x_half_neighbor[
                        max(0, -curr_dv) : min(H, H - curr_dv),
                        max(0, -curr_du) : min(W, W - curr_du),
                        du_dv_to_channel_idx[(curr_du, curr_dv)],
                    ]
                )
                curr_u_half_curr_du_dv = (
                    u_image.copy()[
                        max(0, -curr_dv) : min(H, H - curr_dv),
                        max(0, -curr_du) : min(W, W - curr_du),
                    ]
                    + curr_du / 2.0
                )
                mask_valid_half_neighbor = np.logical_not(
                    np.isnan(tan_bear_angle_x_half_neighbor_curr_du_dv)
                )
                assert np.all(
                    np.isclose(
                        tan_bear_angle_x_half_neighbor_curr_du_dv[
                            mask_valid_half_neighbor
                        ],
                        (curr_u_half_curr_du_dv[mask_valid_half_neighbor] - cx) / fx,
                    )
                )

                # Y.

                tan_bear_y_curr_du_dv = tan_bear_angle_y[
                    max(0, curr_dv) : min(H, H + curr_dv),
                    max(0, curr_du) : min(W, W + curr_du),
                ]
                tan_bear_angle_y_neighbor_curr_du_dv = tan_bear_angle_y_neighbor[
                    max(0, -curr_dv) : min(H, H - curr_dv),
                    max(0, -curr_du) : min(W, W - curr_du),
                    du_dv_to_channel_idx[(curr_du, curr_dv)],
                ]
                mask_both_valid = np.logical_and(
                    np.logical_not(np.isnan(tan_bear_y_curr_du_dv)),
                    np.logical_not(np.isnan(tan_bear_angle_y_neighbor_curr_du_dv)),
                )
                assert np.all(
                    tan_bear_y_curr_du_dv[mask_both_valid]
                    == tan_bear_angle_y_neighbor_curr_du_dv[mask_both_valid]
                )

                (tan_bear_angle_y_half_neighbor_curr_du_dv) = (
                    tan_bear_angle_y_half_neighbor[
                        max(0, -curr_dv) : min(H, H - curr_dv),
                        max(0, -curr_du) : min(W, W - curr_du),
                        du_dv_to_channel_idx[(curr_du, curr_dv)],
                    ]
                )
                curr_v_half_curr_du_dv = (
                    v_image.copy()[
                        max(0, -curr_dv) : min(H, H - curr_dv),
                        max(0, -curr_du) : min(W, W - curr_du),
                    ]
                    + curr_dv / 2.0
                )
                mask_valid_half_neighbor = np.logical_not(
                    np.isnan(tan_bear_angle_y_half_neighbor_curr_du_dv)
                )
                assert np.all(
                    np.isclose(
                        tan_bear_angle_y_half_neighbor_curr_du_dv[
                            mask_valid_half_neighbor
                        ],
                        (curr_v_half_curr_du_dv[mask_valid_half_neighbor] - cy) / fy,
                    )
                )
        else:
            print(
                "\033[93mSkipping check of half-neighbor tangents of bearing angles "
                f"because `lambda_m` is different from 0.5 ({lambda_m})."
            )
    return (
        tan_bear_angle_x,
        tan_bear_angle_y,
        tan_bear_angle_x_half_neighbor,
        tan_bear_angle_y_half_neighbor,
        tan_bear_angle_x_neighbor,
        tan_bear_angle_y_neighbor,
    )


def depth_neighbor_from_depth(depth, H, W, channel_idx_to_du_dv):
    assert depth.shape == (H, W)

    du = channel_idx_to_du_dv[..., 0]
    dv = channel_idx_to_du_dv[..., 1]

    assert channel_idx_to_du_dv.ndim == 2 and channel_idx_to_du_dv.shape[-1] == 2
    C = channel_idx_to_du_dv.shape[0]

    H_padded = H + 2
    W_padded = W + 2
    indices_H_padded = np.broadcast_to(
        np.arange(H_padded)[:, None, None], (H_padded, W_padded, C)
    )
    indices_W_padded = np.broadcast_to(
        np.arange(W_padded)[None, :, None], (H_padded, W_padded, C)
    )
    indices_shifts = np.broadcast_to(
        np.arange(C)[None, None, :], (H_padded, W_padded, C)
    )

    # [H, W, C]
    depth_neighbor = np.tile(depth[..., None], (1, 1, C))
    # - Pad with NaN to avoid using boundaries.
    depth_neighbor = np.pad(
        depth_neighbor,
        ((1, 1), (1, 1), (0, 0)),
        mode="constant",
        constant_values=np.nan,
    )
    assert depth_neighbor.shape == (H_padded, W_padded, C)
    depth_neighbor = depth_neighbor[
        (indices_H_padded + dv) % H_padded,
        (indices_W_padded + du) % W_padded,
        indices_shifts,
    ]
    # - Remove extra boundaries from padding.
    depth_neighbor = depth_neighbor[1:-1, 1:-1, :]
    assert depth_neighbor.shape == (H, W, C)
    return depth_neighbor


def normal_neighbor_from_normal(normal, H, W, channel_idx_to_du_dv):
    assert normal.shape == (H, W, 3)

    du = channel_idx_to_du_dv[..., 0]
    dv = channel_idx_to_du_dv[..., 1]

    H_padded = H + 2
    W_padded = W + 2
    indices_H_padded = np.broadcast_to(
        np.arange(H_padded)[:, None, None, None], (H_padded, W_padded, 3, 8)
    )
    indices_W_padded = np.broadcast_to(
        np.arange(W_padded)[None, :, None, None], (H_padded, W_padded, 3, 8)
    )
    indices_xyz = np.broadcast_to(
        np.arange(3)[None, None, :, None], (H_padded, W_padded, 3, 8)
    )
    indices_shifts = np.broadcast_to(
        np.arange(8)[None, None, None, :], (H_padded, W_padded, 3, 8)
    )

    # [H, W, 3, 8]
    normal_neighbor = np.tile(normal[..., None], (1, 1, 1, 8))
    # - Pad with NaN to avoid using boundaries.
    normal_neighbor = np.pad(
        normal_neighbor,
        ((1, 1), (1, 1), (0, 0), (0, 0)),
        mode="constant",
        constant_values=np.nan,
    )
    assert normal_neighbor.shape == (H_padded, W_padded, 3, 8)
    normal_neighbor = normal_neighbor[
        (indices_H_padded + dv) % H_padded,
        (indices_W_padded + du) % W_padded,
        indices_xyz,
        indices_shifts,
    ]
    # - Remove extra boundaries from padding.
    normal_neighbor = normal_neighbor[1:-1, 1:-1, :, :]
    assert normal_neighbor.shape == (H, W, 3, 8)
    return normal_neighbor


def valid_mean_filter(data, size):
    """Computes the mean of non-zero, non-NaN values in the local neighborhood."""

    def valid_mean(arr):
        valid = arr[
            np.logical_and(np.logical_not(np.isnan(arr)), arr > 0)
        ]  # Ignore NaN and 0.
        if valid.size > 0:
            return np.mean(valid)
        else:
            return np.nan

    return generic_filter(data, valid_mean, size=size, mode="nearest")


def get_valid_depth_mask(depth_map, threshold=0.25, kernel_size=5):
    # Compute local neighborhood mean while ignoring NaNs and zeros.
    local_avg = valid_mean_filter(depth_map, size=kernel_size)

    # Create a mask for pixels exceeding the threshold (ignoring NaN and zeros).
    mask = np.logical_and(
        np.logical_and(
            np.abs(depth_map - local_avg) / local_avg > (threshold), depth_map > 0
        ),
        np.logical_not(np.isnan(depth_map)),
    )

    # Filter out the outlier pixels by setting them to NaN.
    filtered_map = depth_map.copy()
    filtered_map[mask] = np.nan

    return np.logical_not(mask)
