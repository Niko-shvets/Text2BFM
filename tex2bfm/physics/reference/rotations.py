from __future__ import annotations

import numpy as np


def normalize_quaternion(quaternion: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    quaternion = np.asarray(quaternion, dtype=np.float64)
    if quaternion.shape[-1] != 4:
        raise ValueError(
            f"quaternion must have last dimension 4, got {quaternion.shape}"
        )
    norm = np.linalg.norm(quaternion, axis=-1, keepdims=True)
    if np.any(norm < eps):
        raise ValueError("cannot normalize a near-zero quaternion")
    return quaternion / norm


def make_quaternion_continuous(quaternion: np.ndarray) -> np.ndarray:
    result = normalize_quaternion(quaternion).copy()
    if result.ndim < 2:
        return result
    flat = result.reshape(result.shape[0], -1, 4)
    for frame in range(1, flat.shape[0]):
        flip = np.sum(flat[frame - 1] * flat[frame], axis=-1) < 0.0
        flat[frame, flip] *= -1.0
    return flat.reshape(result.shape)


def quaternion_conjugate(quaternion: np.ndarray) -> np.ndarray:
    result = np.asarray(quaternion, dtype=np.float64).copy()
    result[..., 1:] *= -1.0
    return result


def quaternion_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left, right = np.broadcast_arrays(
        np.asarray(left, dtype=np.float64),
        np.asarray(right, dtype=np.float64),
    )
    lw, lx, ly, lz = np.moveaxis(left, -1, 0)
    rw, rx, ry, rz = np.moveaxis(right, -1, 0)
    return np.stack(
        (
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ),
        axis=-1,
    )


def quaternion_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    q = normalize_quaternion(quaternion)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack(
        (
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - z * w),
            2.0 * (x * z + y * w),
            2.0 * (x * y + z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - x * w),
            2.0 * (x * z - y * w),
            2.0 * (y * z + x * w),
            1.0 - 2.0 * (x * x + y * y),
        ),
        axis=-1,
    ).reshape(q.shape[:-1] + (3, 3))


def matrix_to_quaternion(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape[-2:] != (3, 3):
        raise ValueError(f"rotation matrix must end in [3,3], got {matrix.shape}")
    flat = matrix.reshape(-1, 3, 3)
    output = np.empty((flat.shape[0], 4), dtype=np.float64)
    for index, value in enumerate(flat):
        trace = float(np.trace(value))
        if trace > 0.0:
            scale = np.sqrt(trace + 1.0) * 2.0
            output[index] = (
                0.25 * scale,
                (value[2, 1] - value[1, 2]) / scale,
                (value[0, 2] - value[2, 0]) / scale,
                (value[1, 0] - value[0, 1]) / scale,
            )
        else:
            axis = int(np.argmax(np.diag(value)))
            if axis == 0:
                scale = np.sqrt(1.0 + value[0, 0] - value[1, 1] - value[2, 2]) * 2.0
                output[index] = (
                    (value[2, 1] - value[1, 2]) / scale,
                    0.25 * scale,
                    (value[0, 1] + value[1, 0]) / scale,
                    (value[0, 2] + value[2, 0]) / scale,
                )
            elif axis == 1:
                scale = np.sqrt(1.0 + value[1, 1] - value[0, 0] - value[2, 2]) * 2.0
                output[index] = (
                    (value[0, 2] - value[2, 0]) / scale,
                    (value[0, 1] + value[1, 0]) / scale,
                    0.25 * scale,
                    (value[1, 2] + value[2, 1]) / scale,
                )
            else:
                scale = np.sqrt(1.0 + value[2, 2] - value[0, 0] - value[1, 1]) * 2.0
                output[index] = (
                    (value[1, 0] - value[0, 1]) / scale,
                    (value[0, 2] + value[2, 0]) / scale,
                    (value[1, 2] + value[2, 1]) / scale,
                    0.25 * scale,
                )
    output = normalize_quaternion(output)
    output[output[:, 0] < 0.0] *= -1.0
    return output.reshape(matrix.shape[:-2] + (4,))


def matrix_to_rotation_6d(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape[-2:] != (3, 3):
        raise ValueError(f"rotation matrix must end in [3,3], got {matrix.shape}")
    return matrix[..., :, :2].reshape(matrix.shape[:-2] + (6,))


def rotation_6d_to_matrix(rotation: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    rotation = np.asarray(rotation, dtype=np.float64)
    if rotation.shape[-1] != 6:
        raise ValueError(f"6D rotation must end in [6], got {rotation.shape}")
    columns = rotation.reshape(rotation.shape[:-1] + (3, 2))
    first = columns[..., :, 0]
    second = columns[..., :, 1]
    first_norm = np.linalg.norm(first, axis=-1, keepdims=True)
    if np.any(first_norm < eps):
        raise ValueError("invalid 6D rotation: first column is near zero")
    first = first / first_norm
    second = second - np.sum(first * second, axis=-1, keepdims=True) * first
    second_norm = np.linalg.norm(second, axis=-1, keepdims=True)
    if np.any(second_norm < eps):
        raise ValueError("invalid 6D rotation: columns are collinear")
    second = second / second_norm
    third = np.cross(first, second)
    return np.stack((first, second, third), axis=-1)


def quaternion_to_rotation_6d(quaternion: np.ndarray) -> np.ndarray:
    return matrix_to_rotation_6d(quaternion_to_matrix(quaternion))


def rotation_6d_to_quaternion(rotation: np.ndarray) -> np.ndarray:
    return matrix_to_quaternion(rotation_6d_to_matrix(rotation))


def rotate_vectors(quaternion: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    matrix = quaternion_to_matrix(quaternion)
    return np.einsum("...ij,...j->...i", matrix, np.asarray(vectors, dtype=np.float64))


def heading_quaternion(
    root_quaternion: np.ndarray,
    base_quaternion: np.ndarray | None = None,
) -> np.ndarray:
    """Return the world-Z heading of a MuJoCo ``wxyz`` root quaternion.

    HumEnv's SMPL root includes a fixed base rotation. Passing
    ``[0.5, 0.5, 0.5, 0.5]`` matches HumEnv's ``remove_base_rot`` convention.
    """

    root = normalize_quaternion(np.asarray(root_quaternion, dtype=np.float64))
    if root.shape != (4,):
        raise ValueError(f"root quaternion must have shape [4], got {root.shape}")
    semantic = root
    if base_quaternion is not None:
        base = normalize_quaternion(np.asarray(base_quaternion, dtype=np.float64))
        semantic = quaternion_multiply(root, quaternion_conjugate(base))
    forward = rotate_vectors(semantic, np.asarray([1.0, 0.0, 0.0]))
    planar_norm = float(np.linalg.norm(forward[:2]))
    if planar_norm < 1e-8:
        raise ValueError("cannot determine heading from a vertical forward axis")
    yaw = float(np.arctan2(forward[1], forward[0]))
    return np.asarray(
        [np.cos(0.5 * yaw), 0.0, 0.0, np.sin(0.5 * yaw)],
        dtype=np.float64,
    )


def rotation_geodesic_error(
    left_quaternion: np.ndarray,
    right_quaternion: np.ndarray,
) -> np.ndarray:
    left = normalize_quaternion(left_quaternion)
    right = normalize_quaternion(right_quaternion)
    dot = np.abs(np.sum(left * right, axis=-1))
    return 2.0 * np.arccos(np.clip(dot, -1.0, 1.0))
