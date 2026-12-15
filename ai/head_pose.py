
import numpy as np
from scipy.spatial.transform import Rotation


def get_rotation_matrix(transformation_matrix):

    matrix = np.asarray(
        transformation_matrix,
        dtype=np.float64
    )

    if matrix.shape == (4, 4):
        rotation_matrix = matrix[:3, :3]

    elif matrix.shape == (3, 3):
        rotation_matrix = matrix

    else:
        raise ValueError(
            f"Expected a 3x3 or 4x4 matrix, got {matrix.shape}"
        )

    # Project onto the nearest valid rotation matrix
    u, _, vt = np.linalg.svd(rotation_matrix)
    rotation_matrix = u @ vt

    if np.linalg.det(rotation_matrix) < 0:
        u[:, -1] *= -1
        rotation_matrix = u @ vt

    return rotation_matrix


def estimate_head_pose(transformation_matrix, neutral_matrix=None):

    current_rotation = get_rotation_matrix(
        transformation_matrix
    )

    if neutral_matrix is None:
        relative_rotation = current_rotation

    else:
        neutral_rotation = get_rotation_matrix(
            neutral_matrix
        )

        relative_rotation = (
            current_rotation @ neutral_rotation.T
        )

    angles = Rotation.from_matrix(
        relative_rotation
    ).as_euler("xyz", degrees=True)

    return {
        "pitch": round(float(angles[0]), 2),
        "yaw": round(float(angles[1]), 2),
        "roll": round(float(angles[2]), 2)
    }
