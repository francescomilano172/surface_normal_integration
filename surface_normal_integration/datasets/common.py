# Copyright (c) Meta Platforms, Inc. and affiliates.

import numpy as np

from typing import Optional, Union

from surface_normal_integration.utils.parsing import float_or_string
from surface_normal_integration.utils.processing import (
    compute_tangents_bearing_angles,
    compute_tangents_bearing_angles_neighbors,
    depth_neighbor_from_depth,
    get_valid_depth_mask,
    normal_neighbor_from_normal,
)


class Object:
    def __init__(
        self,
        num_shifts: Union[int, str],
        min_value_normal_dot_tau: Optional[float],
        threshold_rel_change_abs_n_dot_tau: Optional[float],
        bad_normals_correction_criterion: str,
        derive_normal_neighbor_from_normal_after_fixing: bool = True,
    ):
        self._min_value_normal_dot_tau = min_value_normal_dot_tau
        self._threshold_rel_change_abs_n_dot_tau = threshold_rel_change_abs_n_dot_tau
        self._bad_normals_correction_criterion = bad_normals_correction_criterion
        (self._derive_normal_neighbor_from_normal_after_fixing) = (
            derive_normal_neighbor_from_normal_after_fixing
        )
        self._du_dv_to_channel_idx_full = {
            (-1, 1): 0,
            (-1, 0): 1,
            (-1, -1): 2,
            (0, -1): 3,
            (1, -1): 4,
            (1, 0): 5,
            (1, 1): 6,
            (0, 1): 7,
        }
        assert sorted(self._du_dv_to_channel_idx_full.values()) == [*range(8)]

        self._channel_idx_to_du_dv_full = np.zeros((8, 2), dtype=int)
        for (du, dv), channel_idx in self._du_dv_to_channel_idx_full.items():
            self._channel_idx_to_du_dv_full[channel_idx, 0] = du
            self._channel_idx_to_du_dv_full[channel_idx, 1] = dv

        if num_shifts in ["4", "8"]:
            num_shifts = int(num_shifts)
        else:
            assert num_shifts == "4_diag"

        if num_shifts == 8:
            self._selected_channels = [*range(8)]
            assert self._channel_idx_to_du_dv_full[
                self._selected_channels
            ].tolist() == [
                [-1, 1],
                [-1, 0],
                [-1, -1],
                [0, -1],
                [1, -1],
                [1, 0],
                [1, 1],
                [0, 1],
            ]
        elif num_shifts == 4:
            self._selected_channels = [1, 3, 5, 7]
            assert self._channel_idx_to_du_dv_full[
                self._selected_channels
            ].tolist() == [[-1, 0], [0, -1], [1, 0], [0, 1]]
        elif num_shifts == "4_diag":
            self._selected_channels = [0, 2, 4, 6]
            assert self._channel_idx_to_du_dv_full[
                self._selected_channels
            ].tolist() == [[-1, 1], [-1, -1], [1, -1], [1, 1]]
            num_shifts = 4
        else:
            raise ValueError(f"Unsupported number of shifts: {num_shifts}.")

        self._num_shifts = num_shifts

    @property
    def channel_idx_to_du_dv(self):
        return self._channel_idx_to_du_dv

    @property
    def channel_idx_to_du_dv_full(self):
        return self._channel_idx_to_du_dv_full

    @property
    def du_dv_to_channel_idx_full(self):
        return self._du_dv_to_channel_idx_full

    @property
    def H(self):
        return self._H

    @property
    def W(self):
        return self._W

    @property
    def num_shifts(self):
        return self._num_shifts

    @property
    def K(self):
        return self._K

    @property
    def depth_gt(self):
        return self._depth_gt

    @property
    def n_a_vec(self):
        return self._n_a_vec

    @property
    def n_b_vec(self):
        return self._n_b_vec

    @property
    def n_b_vec_full(self):
        return self._n_b_vec_full

    @property
    def n_a_dot_tau_a(self):
        return self._n_a_dot_tau_a

    @property
    def n_b_dot_tau_b(self):
        return self._n_b_dot_tau_b

    @property
    def n_b_dot_tau_b_full(self):
        return self._n_b_dot_tau_b_full

    @property
    def w_b_to_a(self):
        return self._w_b_to_a

    @property
    def w_eps_a(self):
        return self._w_eps_a

    @property
    def w_b_to_a_full(self):
        return self._w_b_to_a_full

    @property
    def tau_a_vec(self):
        return self._tau_a_vec

    @property
    def tau_b_vec(self):
        return self._tau_b_vec

    @property
    def tau_m_vec(self):
        return self._tau_m_vec

    @property
    def tau_b_vec_full(self):
        return self._tau_b_vec_full

    @property
    def tau_m_vec_full(self):
        return self._tau_m_vec_full

    @property
    def is_valid_pixel_mask(self):
        return self._is_valid_pixel_mask

    @property
    def is_valid_and_valid_neighbor_mask(self):
        return self._is_valid_and_valid_neighbor_mask

    @property
    def is_valid_and_valid_neighbor_mask_full(self):
        return self._is_valid_and_valid_neighbor_mask_full

    @property
    def v_where_is_valid(self):
        return self._v_where_is_valid

    @property
    def u_where_is_valid(self):
        return self._u_where_is_valid

    @property
    def v_where_is_valid_and_valid_neighbor(self):
        return self._v_where_is_valid_and_valid_neighbor

    @property
    def u_where_is_valid_and_valid_neighbor(self):
        return self._u_where_is_valid_and_valid_neighbor

    @property
    def shift_where_is_valid_and_valid_neighbor(self):
        return self._shift_where_is_valid_and_valid_neighbor

    def _process_data(
        self,
        normal_image: np.ndarray,
        mask: np.ndarray,
        point_map_gt: Optional[np.ndarray],
        K: Optional[np.ndarray],
        tan_bear_angle_x: Optional[np.ndarray],
        tan_bear_angle_y: Optional[np.ndarray],
        lambda_m: Union[float, str],
        k_sigmoid_lambda_m: Optional[Union[float, int]],
        w_b_to_a_outlier_th: Optional[float],
        num_ms: Optional[int],
    ):
        assert (
            (w_b_to_a_outlier_th is None)
            == (num_ms is None)
            != (k_sigmoid_lambda_m is None)
        )
        if w_b_to_a_outlier_th is not None:
            assert lambda_m == 0.5

        assert (tan_bear_angle_x is None) == (tan_bear_angle_y is None)

        assert (tan_bear_angle_x is not None) or (point_map_gt is not None)

        if (tan_bear_angle_x is not None) and (point_map_gt is not None):
            nonnan_mask = np.logical_not(np.isnan(point_map_gt)).any(axis=-1)
            assert np.isclose(
                tan_bear_angle_x[nonnan_mask],
                (point_map_gt[nonnan_mask, 0] / point_map_gt[nonnan_mask, 2]),
            ).all()
            assert np.isclose(
                tan_bear_angle_y[nonnan_mask],
                (point_map_gt[nonnan_mask, 1] / point_map_gt[nonnan_mask, 2]),
            ).all()
            print(
                "\033[93mFound both a ground-truth point cloud and ground-truth ray "
                "direction vectors. Verified that the two match (in the sense of "
                "`np.isclose`), but ignoring the input ray direction vectors in the "
                "subsequent steps (i.e., recomputing them from the ground-truth point "
                "cloud), to avoid potential precision errors.\033[0m"
            )
            tan_bear_angle_x = None
            tan_bear_angle_y = None
        assert (point_map_gt is None) == (K is None)
        assert normal_image.ndim == 3 and normal_image.shape[-1] == 3
        self._H, self._W = normal_image.shape[:2]
        assert mask.shape == (self._H, self._W) and mask.dtype == bool
        if tan_bear_angle_x is not None:
            assert (
                tan_bear_angle_x.shape == tan_bear_angle_y.shape == (self._H, self._W)
            )
        if point_map_gt is not None:
            assert point_map_gt.shape == (self._H, self._W, 3)
            assert K.shape == (3, 3)
            self._K = K
            self._depth_gt = point_map_gt[..., 2]
        else:
            self._K = K
            self._depth_gt = None

        lambda_m = float_or_string(lambda_m)

        H_padded = self._H + 2
        W_padded = self._W + 2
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

        du = self._channel_idx_to_du_dv_full[..., 0]
        dv = self._channel_idx_to_du_dv_full[..., 1]

        # [self._H, self._W, 3, 8]
        normal_image_neighbor = np.tile(normal_image[..., None], (1, 1, 1, 8))
        # - Pad with NaN to avoid using boundaries.
        normal_image_neighbor = np.pad(
            normal_image_neighbor,
            ((1, 1), (1, 1), (0, 0), (0, 0)),
            mode="constant",
            constant_values=np.nan,
        )
        assert normal_image_neighbor.shape == (H_padded, W_padded, 3, 8)
        normal_image_neighbor = normal_image_neighbor[
            (indices_H_padded + dv) % H_padded,
            (indices_W_padded + du) % W_padded,
            indices_xyz,
            indices_shifts,
        ]
        # - Remove extra boundaries from padding.
        normal_image_neighbor = normal_image_neighbor[1:-1, 1:-1, :, :]
        assert normal_image_neighbor.shape == (self._H, self._W, 3, 8)

        # Compute ray directions.
        if tan_bear_angle_x is None:
            (
                tan_bear_angle_x,
                tan_bear_angle_y,
                tan_bear_angle_x_half_neighbor,
                tan_bear_angle_y_half_neighbor,
                tan_bear_angle_x_neighbor,
                tan_bear_angle_y_neighbor,
            ) = compute_tangents_bearing_angles(
                point_map=point_map_gt,
                du_dv_to_channel_idx=self._du_dv_to_channel_idx_full,
                lambda_m=lambda_m,
                k_sigmoid_lambda_m=k_sigmoid_lambda_m,
                normals=normal_image,
                normals_neighbor=normal_image_neighbor,
                pinhole_intrinsics_for_check=K,
                H=self._H,
                W=self._W,
            )
        else:
            (
                tan_bear_angle_x_neighbor,
                tan_bear_angle_y_neighbor,
                tan_bear_angle_x_half_neighbor,
                tan_bear_angle_y_half_neighbor,
            ) = compute_tangents_bearing_angles_neighbors(
                tan_bear_angle_x=tan_bear_angle_x,
                tan_bear_angle_y=tan_bear_angle_y,
                du_dv_to_channel_idx=self._du_dv_to_channel_idx_full,
                lambda_m=lambda_m,
                k_sigmoid_lambda_m=k_sigmoid_lambda_m,
                normals=normal_image,
                normals_neighbor=normal_image_neighbor,
            )

        tan_bear_angle_x_half_neighbor = tan_bear_angle_x_half_neighbor[
            ..., self._selected_channels
        ]
        tan_bear_angle_y_half_neighbor = tan_bear_angle_y_half_neighbor[
            ..., self._selected_channels
        ]
        tan_bear_angle_x_neighbor = tan_bear_angle_x_neighbor[
            ..., self._selected_channels
        ]
        tan_bear_angle_y_neighbor = tan_bear_angle_y_neighbor[
            ..., self._selected_channels
        ]
        normal_image_neighbor = normal_image_neighbor[..., self._selected_channels]
        self._channel_idx_to_du_dv = self._channel_idx_to_du_dv_full[
            self._selected_channels
        ]

        assert normal_image.ndim == 3 and normal_image.shape[-1] == 3
        self._H, self._W = normal_image.shape[:2]
        assert tan_bear_angle_x.shape == (self._H, self._W)
        assert tan_bear_angle_y.shape == (self._H, self._W)
        assert tan_bear_angle_x_half_neighbor.shape == (
            self._H,
            self._W,
            self._num_shifts,
        )
        assert tan_bear_angle_y_half_neighbor.shape == (
            self._H,
            self._W,
            self._num_shifts,
        )

        assert self._channel_idx_to_du_dv.shape == (self._num_shifts, 2)

        # [self._H, self._W].
        tau_x_a = tan_bear_angle_x
        tau_y_a = tan_bear_angle_y
        # [self._H, self._W, num_shifts].
        tau_x_m = tan_bear_angle_x_half_neighbor
        tau_y_m = tan_bear_angle_y_half_neighbor
        # [self._H, self._W, num_shifts].
        tau_x_b = tan_bear_angle_x_neighbor
        tau_y_b = tan_bear_angle_y_neighbor

        # [self._H, self._W, 3].
        self._tau_a_vec = np.stack([tau_x_a, tau_y_a, np.ones_like(tau_x_a)], axis=-1)
        # [self._H, self._W, 3, num_shifts].
        self._tau_b_vec = np.stack([tau_x_b, tau_y_b, np.ones_like(tau_x_b)], axis=-2)
        # [self._H, self._W, 3, num_shifts].
        self._tau_m_vec = np.stack([tau_x_m, tau_y_m, np.ones_like(tau_x_m)], axis=-2)

        self._tau_b_vec_full = normal_neighbor_from_normal(
            normal=self._tau_a_vec.copy(),
            H=self._H,
            W=self._W,
            channel_idx_to_du_dv=self._channel_idx_to_du_dv_full,
        )

        assert normal_image.shape == (self._H, self._W, 3)
        assert self._tau_a_vec.shape == (self._H, self._W, 3)
        assert normal_image_neighbor.shape == (self._H, self._W, 3, self._num_shifts)
        assert self._tau_b_vec.shape == (self._H, self._W, 3, self._num_shifts)

        if self._min_value_normal_dot_tau is not None:
            should_try_fixing_normals = True
            while should_try_fixing_normals:
                # Filter normals that corresponds to surfaces that should not be visible
                # along the given axis.
                self._n_a_dot_tau_a = np.einsum(
                    "ijk,ijk->ij", normal_image, self._tau_a_vec
                )
                self._n_b_dot_tau_b = np.einsum(
                    "ijks,ijks->ijs", normal_image_neighbor, self._tau_b_vec
                )
                bad_normal_mask = self._n_a_dot_tau_a > self._min_value_normal_dot_tau
                bad_normal_neigh_mask = (
                    self._n_b_dot_tau_b > self._min_value_normal_dot_tau
                )
                if self._threshold_rel_change_abs_n_dot_tau is not None:
                    print(
                        "\033[93mNOTE: Considering as bad normals also those that have "
                        "a relative change in |n_a.tau_a| or |n_b.tau_b| greater than "
                        f"{self._threshold_rel_change_abs_n_dot_tau}.\033[0m"
                    )
                    valid_abs_n_a_dot_tau_a_change_mask = get_valid_depth_mask(
                        np.abs(self._n_a_dot_tau_a),
                        threshold=self._threshold_rel_change_abs_n_dot_tau,
                        kernel_size=5,
                    )

                    bad_normal_mask = np.logical_or(
                        bad_normal_mask,
                        np.logical_not(valid_abs_n_a_dot_tau_a_change_mask),
                    )
                    valid_abs_n_b_dot_tau_b_change_mask = get_valid_depth_mask(
                        np.abs(self._n_b_dot_tau_b),
                        threshold=self._threshold_rel_change_abs_n_dot_tau,
                        kernel_size=5,
                    )
                    bad_normal_neigh_mask = np.logical_or(
                        bad_normal_neigh_mask,
                        np.logical_not(valid_abs_n_b_dot_tau_b_change_mask),
                    )

                y_where_bad_normal, x_where_bad_normal = np.where(bad_normal_mask)
                (
                    y_where_bad_normal_neigh,
                    x_where_bad_normal_neigh,
                    shift_where_bad_normal_neigh,
                ) = np.where(bad_normal_neigh_mask)
                num_bad_normals = len(y_where_bad_normal)
                num_bad_normals_neigh = len(y_where_bad_normal_neigh)

                # Fix normals if necessary.
                should_try_fixing_normals = (
                    num_bad_normals > 0 or num_bad_normals_neigh > 0
                )

                if should_try_fixing_normals:
                    if self._bad_normals_correction_criterion == "none":
                        correction_str = "Not doing anything."
                    elif self._bad_normals_correction_criterion == "NaN":
                        correction_str = "Setting NaN eps for these."
                        normal_image[y_where_bad_normal, x_where_bad_normal] = np.nan
                        if self._derive_normal_neighbor_from_normal_after_fixing:
                            normal_image[
                                y_where_bad_normal_neigh, x_where_bad_normal_neigh
                            ] = np.nan
                            normal_image_neighbor = normal_neighbor_from_normal(
                                normal=normal_image,
                                H=self._H,
                                W=self._W,
                                channel_idx_to_du_dv=self._channel_idx_to_du_dv_full,
                            )[..., self._selected_channels]
                        else:
                            normal_image_neighbor[
                                y_where_bad_normal_neigh,
                                x_where_bad_normal_neigh,
                                :,
                                shift_where_bad_normal_neigh,
                            ] = np.nan
                    elif self._bad_normals_correction_criterion == "mean_surrounding":
                        correction_str = (
                            "Using the average of the surrounding normals to correct "
                            "them."
                        )

                        normal_image[y_where_bad_normal, x_where_bad_normal] = (
                            np.nanmean(
                                normal_image[
                                    y_where_bad_normal[..., None]
                                    + self._channel_idx_to_du_dv[..., 1][None],
                                    x_where_bad_normal[..., None]
                                    + self._channel_idx_to_du_dv[..., 0][None],
                                ],
                                axis=1,
                            )
                        )
                        if not (self._derive_normal_neighbor_from_normal_after_fixing):
                            normal_image_neighbor[
                                y_where_bad_normal_neigh,
                                x_where_bad_normal_neigh,
                                :,
                                shift_where_bad_normal_neigh,
                            ] = np.nanmean(
                                normal_image_neighbor[
                                    y_where_bad_normal_neigh[..., None]
                                    + self._channel_idx_to_du_dv[..., 1][None],
                                    x_where_bad_normal_neigh[..., None]
                                    + self._channel_idx_to_du_dv[..., 0][None],
                                    :,
                                    shift_where_bad_normal_neigh[..., None],
                                ],
                                axis=1,
                            )

                        normal_image[
                            y_where_bad_normal, x_where_bad_normal
                        ] /= np.linalg.norm(
                            normal_image[y_where_bad_normal, x_where_bad_normal],
                            axis=-1,
                            keepdims=True,
                        )
                        if self._derive_normal_neighbor_from_normal_after_fixing:
                            normal_image_neighbor = normal_neighbor_from_normal(
                                normal=normal_image,
                                H=self._H,
                                W=self._W,
                                channel_idx_to_du_dv=self._channel_idx_to_du_dv_full,
                            )[..., self._selected_channels]
                        else:
                            normal_image_neighbor[
                                y_where_bad_normal_neigh,
                                x_where_bad_normal_neigh,
                                :,
                                shift_where_bad_normal_neigh,
                            ] /= np.linalg.norm(
                                normal_image_neighbor[
                                    y_where_bad_normal_neigh,
                                    x_where_bad_normal_neigh,
                                    :,
                                    shift_where_bad_normal_neigh,
                                ],
                                axis=-1,
                                keepdims=True,
                            )
                    else:
                        raise KeyError(
                            f"Invalid value '{self._bad_normals_correction_criterion}' "
                            "for `bad_normals_correction_criterion`."
                        )

                    print(
                        f"\033[91mFound {num_bad_normals} bad normals and "
                        f"{num_bad_normals_neigh} bad neighboring normals. "
                        f"{correction_str}\033[0m"
                    )
                else:
                    print("\033[92mFound no bad normals!\033[0m")

        self._n_a_vec = normal_image.copy()
        self._n_b_vec = normal_image_neighbor.copy()
        self._n_b_vec_full = normal_neighbor_from_normal(
            normal=self._n_a_vec.copy(),
            H=self._H,
            W=self._W,
            channel_idx_to_du_dv=self._channel_idx_to_du_dv_full,
        )

        self._n_a_dot_tau_a = np.einsum("ijk,ijk->ij", self._n_a_vec, self._tau_a_vec)
        self._n_b_dot_tau_b = np.einsum(
            "ijks,ijks->ijs", self._n_b_vec, self._tau_b_vec
        )
        self._n_b_dot_tau_b_full = depth_neighbor_from_depth(
            depth=self._n_a_dot_tau_a,
            H=self._H,
            W=self._W,
            channel_idx_to_du_dv=self._channel_idx_to_du_dv_full,
        )

        del normal_image, normal_image_neighbor

        # [self._H, self._W, num_shifts].
        self._w_b_to_a = (
            np.einsum("hwji,hwjs->hws", self._n_a_vec[..., None], self._tau_m_vec)
            * np.einsum("hwjs,hwjs->hws", self._n_b_vec, self._tau_b_vec)
        ) / (
            np.einsum("hwj,hwj->hw", self._n_a_vec, self._tau_a_vec)[:, :, None]
            * np.einsum("hwjs,hwjs->hws", self._n_b_vec, self._tau_m_vec)
        )
        self._w_eps_a = self._n_a_vec[..., 2] / np.einsum(
            "hwj,hwj->hw", self._n_a_vec, self._tau_a_vec
        )

        # [self._H, self._W].
        self._is_valid_pixel_mask = np.logical_and(
            mask,
            np.logical_not(
                np.logical_or(
                    np.isnan(self._n_a_vec).any(axis=-1),
                    np.all(self._n_a_vec == 0, axis=-1),
                )
            ),
        )
        del mask

        # [self._H, self._W, num_shifts].
        self._is_valid_and_valid_neighbor_mask = np.logical_and(
            np.logical_not(np.isnan(self._w_eps_a))[..., None],
            np.logical_not(np.isnan(self._w_b_to_a)),
        )

        self._v_where_is_valid, self._u_where_is_valid = np.where(
            self._is_valid_pixel_mask
        )
        (
            self._v_where_is_valid_and_valid_neighbor,
            self._u_where_is_valid_and_valid_neighbor,
            self._shift_where_is_valid_and_valid_neighbor,
        ) = np.where(self._is_valid_and_valid_neighbor_mask)

        # Filter tau_m and w_b_to_a based on w_b_to_a.
        self._filter_tau_m_based_on_w_b_to_a(
            w_b_to_a_outlier_th=w_b_to_a_outlier_th, num_ms=num_ms
        )

    def _filter_tau_m_based_on_w_b_to_a(
        self, w_b_to_a_outlier_th: Optional[float], num_ms: Optional[int]
    ):
        lambda_ms = np.linspace(0.0, 1.0, num_ms)
        self._tau_m_vec_full = self._tau_a_vec[..., None, None] + lambda_ms[
            None, None, None, None
        ] * (self._tau_b_vec_full[..., None] - self._tau_a_vec[..., None, None])

        self._w_b_to_a_full = (
            np.einsum("hwj,hwjsm->hwsm", self._n_a_vec, self._tau_m_vec_full)
            * np.einsum("hwjs,hwjs->hws", self._n_b_vec_full, self._tau_b_vec_full)[
                ..., None
            ]
        ) / (
            np.einsum("hwj,hwj->hw", self._n_a_vec, self._tau_a_vec)[:, :, None, None]
            * np.einsum("hwjs,hwjsm->hwsm", self._n_b_vec_full, self._tau_m_vec_full)
        )

        sq_num_m_denom_w_b_to_a = (
            (
                np.einsum("hwj,hwjsm->hwsm", self._n_a_vec, self._tau_m_vec_full)
                * np.einsum("hwjs,hwjs->hws", self._n_b_vec_full, self._tau_b_vec_full)[
                    ..., None
                ]
            )
            - (
                np.einsum("hwj,hwj->hw", self._n_a_vec, self._tau_a_vec)[
                    :, :, None, None
                ]
                * np.einsum(
                    "hwjs,hwjsm->hwsm", self._n_b_vec_full, self._tau_m_vec_full
                )
            )
        ) ** 2

        min_sq_num_m_denom_w_b_to_a = np.nanmin(sq_num_m_denom_w_b_to_a, axis=-1)

        (
            v_where_is_valid_min_sq_num_m_denom_w_b_to_a,
            u_where_is_valid_min_sq_num_m_denom_w_b_to_a,
            shift_where_is_valid_min_sq_num_m_denom_w_b_to_a,
        ) = np.where(np.logical_not(np.isnan(min_sq_num_m_denom_w_b_to_a)))
        argmin_sq_num_m_denom_w_b_to_a = np.nanargmin(
            sq_num_m_denom_w_b_to_a[
                v_where_is_valid_min_sq_num_m_denom_w_b_to_a,
                u_where_is_valid_min_sq_num_m_denom_w_b_to_a,
                shift_where_is_valid_min_sq_num_m_denom_w_b_to_a,
            ],
            axis=-1,
        )

        argmin_sq_num_m_denom_w_b_to_a_image = np.ones((self._H, self._W, 8)) * np.nan
        argmin_sq_num_m_denom_w_b_to_a_image[
            v_where_is_valid_min_sq_num_m_denom_w_b_to_a,
            u_where_is_valid_min_sq_num_m_denom_w_b_to_a,
            shift_where_is_valid_min_sq_num_m_denom_w_b_to_a,
        ] = argmin_sq_num_m_denom_w_b_to_a

        w_b_to_a_selected = np.ones((self._H, self._W, 8)) * np.nan
        # Wherever possible, use lambda_m = 0.5. For the remaining pixels, choose the
        # lambda_m that yields the w_b_to_a term closer to 1.
        idx_orig_m = np.where(lambda_ms == 0.5)[0]
        assert len(idx_orig_m) == 1
        idx_orig_m = idx_orig_m[0]

        mask_w_b_to_a_outlier = np.abs(
            np.log(self._w_b_to_a_full[..., idx_orig_m])
        ) > np.log(w_b_to_a_outlier_th)

        (
            v_where_w_b_to_a_outlier,
            u_where_w_b_to_a_outlier,
            shift_where_w_b_to_a_outlier,
        ) = np.where(mask_w_b_to_a_outlier)

        w_b_to_a_selected[
            v_where_is_valid_min_sq_num_m_denom_w_b_to_a,
            u_where_is_valid_min_sq_num_m_denom_w_b_to_a,
            shift_where_is_valid_min_sq_num_m_denom_w_b_to_a,
        ] = self._w_b_to_a_full[
            v_where_is_valid_min_sq_num_m_denom_w_b_to_a,
            u_where_is_valid_min_sq_num_m_denom_w_b_to_a,
            shift_where_is_valid_min_sq_num_m_denom_w_b_to_a,
            idx_orig_m,
        ]

        argmin_sq_num_m_denom_w_b_to_a_outliers = np.nanargmin(
            sq_num_m_denom_w_b_to_a[
                v_where_w_b_to_a_outlier,
                u_where_w_b_to_a_outlier,
                shift_where_w_b_to_a_outlier,
            ],
            axis=-1,
        )

        w_b_to_a_selected[
            v_where_w_b_to_a_outlier,
            u_where_w_b_to_a_outlier,
            shift_where_w_b_to_a_outlier,
        ] = self._w_b_to_a_full[
            v_where_w_b_to_a_outlier,
            u_where_w_b_to_a_outlier,
            shift_where_w_b_to_a_outlier,
            argmin_sq_num_m_denom_w_b_to_a_outliers,
        ]

        self._w_b_to_a_full = w_b_to_a_selected.copy()

        self._tau_m_vec = self._tau_m_vec_full[..., self._selected_channels]
        self._w_b_to_a = self._w_b_to_a_full[..., self._selected_channels]

        self._is_valid_and_valid_neighbor_mask_full = np.logical_and(
            np.logical_not(np.isnan(self._w_eps_a))[..., None],
            np.logical_not(np.isnan(self._w_b_to_a_full)),
        )
