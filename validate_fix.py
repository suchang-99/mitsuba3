
import numpy as np

def validate_math():
    # Spot light parameters
    cutoff_angle = 40.0
    beam_width = cutoff_angle * 0.75
    cutoff_angle_rad = np.deg2rad(cutoff_angle)
    beam_width_rad = np.deg2rad(beam_width)
    inv_transition_width = 1.0 / (cutoff_angle_rad - beam_width_rad)

    # Test cases for falloff
    # 1. Inside beam_width
    theta_spot_1 = np.deg2rad(20.0)
    falloff_1 = np.clip((cutoff_angle_rad - theta_spot_1) * inv_transition_width, 0.0, 1.0)
    assert np.isclose(falloff_1, 1.0), f"Falloff 1 failed: {falloff_1}"

    # 2. Between beam_width and cutoff_angle
    theta_spot_2 = np.deg2rad(35.0)
    falloff_2 = (cutoff_angle_rad - theta_spot_2) * inv_transition_width
    assert 0.0 < falloff_2 < 1.0, f"Falloff 2 failed: {falloff_2}"

    # 3. Outside cutoff_angle
    theta_spot_3 = np.deg2rad(45.0)
    falloff_3 = np.clip((cutoff_angle_rad - theta_spot_3) * inv_transition_width, 0.0, 1.0)
    assert np.isclose(falloff_3, 0.0), f"Falloff 3 failed: {falloff_3}"

    print("Math validation passed!")

if __name__ == "__main__":
    validate_math()
