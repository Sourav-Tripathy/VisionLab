import numpy as np

def calculate_angle(a, b, c):

    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    
    # Calculate the vectors BA and BC
    ba = a - b
    bc = c - b
    
    dot_product = np.dot(ba, bc)
    magnitude_ba = np.linalg.norm(ba)
    magnitude_bc = np.linalg.norm(bc)
    
    cosine_angle = dot_product / (magnitude_ba * magnitude_bc)
    angle_rad = np.arccos(np.clip(cosine_angle, -1.0, 1.0))

    angle_deg = np.degrees(angle_rad)
    
    return angle_deg

if __name__ == '__main__':
    point_A = [0, 1, 0]
    point_B = [0, 0, 0]
    point_C = [1, 0, 0]
    test_angle = calculate_angle(point_A, point_B, point_C)
    print(f"Test Angle (should be 90): {test_angle:.2f} degrees")