"""!
Implements Forward and Inverse kinematics with DH parametrs and product of exponentials

TODO: Here is where you will write all of your kinematics functions
There are some functions to start with, you may need to implement a few more
"""

import numpy as np
# expm is a matrix exponential function
from scipy.linalg import expm
from scipy.spatial.transform import Rotation


R2D = 180.0 / np.pi
D2R = np.pi / 180.0

def clamp(angle):
    """!
    @brief      Clamp angles between (-pi, pi]

    @param      angle  The angle

    @return     Clamped angle
    """
    while angle > np.pi:
        angle -= 2 * np.pi
    while angle <= -np.pi:
        angle += 2 * np.pi
    return angle


def FK_dh(dh_params, joint_angles, link):
    """!
    @brief      Get the 4x4 transformation matrix from link to world

                TODO: implement this function

                Calculate forward kinematics for rexarm using DH convention

                return a transformation matrix representing the pose of the desired link

                note: phi is the euler angle about the y-axis in the base frame

    @param      dh_params     The dh parameters as a 2D list each row represents a link and has the format [a, alpha, d,
                              theta]
    @param      joint_angles  The joint angles of the links
    @param      link          The link to transform from

    @return     a transformation matrix representing the pose of the desired link
    """
    T = np.eye(4)

    for idx in range(link):
        a, alpha, d, theta = dh_params[idx]
        theta += joint_angles[idx]
        # print(f"a = {a}, alpha = {alpha}, d = {d}, theta = {theta}")
        T = T @ get_transform_from_dh(a, alpha, d, theta)
        pos = T[:3, 3]
        x, y, z = pos

    return T


def get_transform_from_dh(a, alpha, d, theta):
    """!
    @brief      Gets the transformation matrix T from dh parameters.

    TODO: Find the T matrix from a row of a DH table

    @param      a      a meters
    @param      alpha  alpha radians
    @param      d      d meters
    @param      theta  theta radians

    @return     The 4x4 transformation matrix.
    """
    Rot_z = np.array([[np.cos(theta), -np.sin(theta), 0, 0], 
                      [np.sin(theta), np.cos(theta), 0, 0],
                      [0, 0, 1, 0],
                      [0, 0, 0, 1]])

    Trans_z = np.array([[1, 0, 0, 0], 
                        [0, 1, 0, 0], 
                        [0, 0, 1, d], 
                        [0, 0, 0, 1]])
    
    Trans_x = np.array([[1, 0, 0, a], 
                        [0, 1, 0, 0], 
                        [0, 0, 1, 0], 
                        [0, 0, 0, 1]])

    Rot_x = np.array([[1, 0, 0, 0], 
                      [0, np.cos(alpha), -np.sin(alpha), 0], 
                      [0, np.sin(alpha), np.cos(alpha), 0], 
                      [0, 0, 0, 1]])

    T = Rot_z @ Trans_z @ Trans_x @ Rot_x

    return T


def get_euler_angles_from_T(T):
    """!
    @brief      Gets the euler angles from a transformation matrix.

                TODO: Implement this function return the 3 Euler angles from a 4x4 transformation matrix T
                If you like, add an argument to specify the Euler angles used (xyx, zyz, etc.)

    @param      T     transformation matrix

    @return     The euler angles from T.
    """
    Rot = T[:3, :3]

    rotation = Rotation.from_matrix(Rot)
    euler_angles = rotation.as_euler('zyx', degrees=False)  # Returns angles in degrees

    # pass
    return euler_angles


def get_pose_from_T(T):
    """!
    @brief      Gets the pose from T.

                TODO: implement this function return the 6DOF pose vector from a 4x4 transformation matrix T

    @param      T     transformation matrix

    @return     The pose vector from T.
    """
    pos = T[:3, 3]
    # x, y, z = pos
    # y = y-25
    # pos = [x, y, z]
    angles = get_euler_angles_from_T(T)

    # return [0, 0, 0, 0, 0, 0]
    pose = np.hstack((pos, angles)).tolist()
    # print("pose: ", pose)
    return pose


def FK_pox(joint_angles, m_mat, s_lst):
    """!
    @brief      Get a  representing the pose of the desired link

                TODO: implement this function, Calculate forward kinematics for rexarm using product of exponential
                formulation return a 4x4 homogeneous matrix representing the pose of the desired link

    @param      joint_angles  The joint angles
                m_mat         The M matrix
                s_lst         List of screw vectors

    @return     a 4x4 homogeneous matrix representing the pose of the desired link
    """
    pass


def to_s_matrix(w, v):
    """!
    @brief      Convert to s matrix.

    TODO: implement this function
    Find the [s] matrix for the POX method e^([s]*theta)

    @param      w     { parameter_description }
    @param      v     { parameter_description }

    @return     { description_of_the_return_value }
    """
    pass


def IK_geometric(dh_params, pose, psi_for_grab):
    """!
    @brief      Get all possible joint configs that produce the pose.

                TODO: Convert a desired end-effector pose as np.array x,y,z,phi to joint angles

    @param      dh_params  The dh parameters
    @param      pose       The desired pose as np.array x,y,z,phi

    @return     All four possible joint configurations in a numpy array 4x4 where each row is one possible joint
                configuration
    """

    x, y, z, phi, theta, psi = pose
    L1 = 103.91
    L2 = 205.73
    L3 = 200.0
    L4 = 152.575
    t_offset = np.arctan2(50, 200)

    theta1 = np.arctan2(-x, y)

    xc = x - L4*np.cos(phi)*np.sin(-theta1)
    yc = y - L4*np.cos(phi)*np.cos(-theta1)
    zc = z + L4*np.sin(phi) - L1

    r = np.sqrt(xc**2 + yc**2)
    s = zc

    value_for_theta3 = (r*r + s*s - L2*L2 - L3*L3) / (2*L2*L3)
    if value_for_theta3 > 1 or value_for_theta3 < -1:
        print("theta3 angle: ", value_for_theta3)
        print("invalid value for arccos(cos(theta3'))")
        return None
    theta3 = np.arccos(value_for_theta3)

    beta = np.arctan2(s, r)
    alpha = np.arctan2(L3 * np.sin(theta3), L2 + L3 * np.cos(theta3))
    theta2 = beta + alpha

    # apply some offset
    # theta3 += np.pi/2 - t_offset
    # theta3 = -theta3
    theta3 = theta3 - np.pi/2 + t_offset
    theta2 = np.pi/2 - t_offset - theta2

    theta4 = phi - theta2 - theta3

    theta5 = 0

    # theta1 += (2*D2R) # apply a offset during the comptetion

    if abs(psi_for_grab - abs(theta1)) < (5*D2R) or ((psi_for_grab - abs(theta1)) == 90*D2R):
        theta5 = 0
    elif psi_for_grab - abs(theta1) == 45*D2R or psi_for_grab - abs(theta1) == -45*D2R:
        theta5 = -45*D2R
    else:
        if theta1 > 0:
            theta5 = theta1 - (90*D2R - psi_for_grab)
            # theta5 = theta1 + psi_for_grab
        else:
            theta5 = psi_for_grab - abs(theta1)

            if psi_for_grab > 45*D2R:
                theta5 = abs(theta5)
    theta5 += np.pi/2
    angles = np.array([theta1, theta2, theta3, theta4, theta5])

    if np.isnan(angles).any():
        print("failed angles: ", angles)
        return None

    return [clamp(theta1), clamp(theta2), clamp(theta3), clamp(theta4), clamp(theta5)]

