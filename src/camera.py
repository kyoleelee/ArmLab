#!/usr/bin/env python3

"""!
Class to represent the camera.
"""
 
import rclpy
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor, MultiThreadedExecutor

import cv2
import time
import numpy as np
from PyQt5.QtGui import QImage
from PyQt5.QtCore import QThread, pyqtSignal, QTimer
from std_msgs.msg import String
from sensor_msgs.msg import Image, CameraInfo
from apriltag_msgs.msg import *
from cv_bridge import CvBridge, CvBridgeError



class Camera():
    """!
    @brief      This class describes a camera.
    """

    def __init__(self):
        """!
        @brief      Construcfalsets a new instance.
        """
        self.VideoFrame = np.zeros((720,1280, 3)).astype(np.uint8)
        self.GridFrame = np.zeros((720,1280, 3)).astype(np.uint8)
        self.TagImageFrame = np.zeros((720,1280, 3)).astype(np.uint8)
        self.DepthFrameRaw = np.zeros((720,1280)).astype(np.uint16)
        """ Extra arrays for colormaping the depth image"""
        self.DepthFrameHSV = np.zeros((720,1280, 3)).astype(np.uint8)
        self.DepthFrameRGB = np.zeros((720,1280, 3)).astype(np.uint8)

        # define color
        self.red = (255, 0, 0)
        self.green = (0, 255, 0)
        self.blue = (0, 0, 255)

        self.large_block_for_test = []
        self.detected_ball = []

        # mouse clicks & calibration variables
        self.camera_calibrated = False
        self.world_coordinate = None
        # self.intrinsic_matrix = np.eye(3)
        self.intrinsic_matrix = np.array([
                                            [900.543212890625, 0, 655.990478515625],
                                            [0, 900.89501953125, 353.4480285644531],
                                            [0, 0, 1]
                                        ])
        self.distortion = np.array([0.13974332809448242, 
                                    -0.45853713154792786, 
                                    -0.0008287496748380363, 
                                    0.00018046400509774685, 
                                    0.40496668219566345])
        self.extrinsic_matrix = np.eye(4)
        self.extrinsic_matrix_inv = np.eye(4)
        self.homography = None
        self.last_click = np.array([0, 0]) # This contains the last clicked position
        self.new_click = False # This is automatically set to True whenever a click is received. Set it to False yourself after processing a click
        self.rgb_click_points = np.zeros((5, 2), int)
        self.depth_click_points = np.zeros((5, 2), int)
        self.grid_x_points = np.arange(-450, 500, 50)
        self.grid_y_points = np.arange(-175, 525, 50)
        self.grid_points = np.array(np.meshgrid(self.grid_x_points, self.grid_y_points))
        self.tag_detections = np.array([])
        self.tag_locations = [[-250, -25], [250, -25], [250, 275], [-250, 275]]
        self.tag_listening = False
        """ block info """
        self.block_contours = np.array([])
        self.block_detections = np.empty((0, 4))
        self.camera_frame_cnt = np.uint16(0)
        self.color_ranges = {
            "red": ((0, 180, 150), (6, 255, 255)),
            "red2": ((170, 100, 100), (180, 255, 255)),
            "orange": ((7, 50, 50), (20, 255, 255)),
            "yellow": ((20, 150, 150), (30, 255, 255)),
            "green": ((31, 50, 50), (85, 255, 255)),
            "blue": ((90, 100, 100), (120, 255, 255)),
            "violet": ((125, 20, 20), (155, 255, 255)),
            "black": ((0, 0, 0), (180, 50, 50))
        }
        self.color_list = ["red", "red2", "orange", "yellow", "green", "blue", "violet"]
        self.theta_for_grab = None
        self.click_and_get_theta = False
        self.block_position_to_grab = None
        self.theta_saved = False
        self.block_center_to_grab = None
        self.DepthFrameRaw_warped = self.DepthFrameRaw.copy()
        self.detected_large_blocks = []
        self.detected_small_blocks = []

        self.sort_and_stack_start = False

        self.frame_captured = False

    def processVideoFrame(self):
        """!
        @brief      Process a video frame
        """
        lower, upper = 945, 1000
        cx, cy = 0, 0
        detected_square_shape = []
        detected_large_blocks = []
        detected_small_blocks = []


        board_top_left = (275,120)
        board_bottom_right = (1100, 720)
        arm_top_left = (574,414)
        arm_bottom_right = (723,720)

        """project mask position"""
        if self.camera_calibrated is True:
            board_top_left = (142,16)
            board_bottom_right = (1117, 709)
            arm_top_left = (546,366)
            arm_bottom_right = (735,708)

        """mask out arm & outside board"""
        mask = np.zeros_like(self.DepthFrameRaw_warped, dtype=np.uint8)
        cv2.rectangle(mask, board_top_left, board_bottom_right, 255, cv2.FILLED)
        cv2.rectangle(mask, arm_top_left, arm_bottom_right, 0, cv2.FILLED)

        cv2.rectangle(self.VideoFrame, board_top_left,board_bottom_right, (255, 0, 0), 2)
        cv2.rectangle(self.VideoFrame, arm_top_left, arm_bottom_right, (255, 0, 0), 2)

        thresh = cv2.bitwise_and(cv2.inRange(self.DepthFrameRaw_warped, lower, upper), mask)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)


        self.block_contours = contours
        self.large_block_for_test = []
        self.detected_ball = []
        # print("current frame is: ", self.camera_frame_cnt)
        for contour in contours:
            # print("contour number is: ", len(contour))

            color_label = self.retrieve_area_color(self.VideoFrame, contour)

            if color_label not in self.color_list:
                continue

            # compute block shape
            block_shape = self.classify_block_shape(contour, self.VideoFrame)

            if block_shape is not "square":
                continue

            # remember the x, y here is the geometric center of the rect
            # it could be different from the cx, cy from cv2.moments
            (x, y), (w, h), theta = cv2.minAreaRect(contour)


            # Compute perimeter and contour approximation
            perimeter = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
            corner_count = len(approx)

            area = cv2.contourArea(contour)
            circularity = (4 * np.pi * area) / (perimeter ** 2) if perimeter > 0 else 0

            if self.click_and_get_theta is True and cv2.pointPolygonTest(contour, self.block_position_to_grab, False) != -1 and self.theta_saved is False:
                self.theta_for_grab = theta
                print("theta for grab: ", self.theta_for_grab)
                self.block_center_to_grab = (cx, cy)
                self.theta_saved = True

            M = cv2.moments(contour)
            if M["m00"] != 0:
                cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M['m00'])

                # cv2.putText(self.VideoFrame, f"{int(x)}, {int(y)}:", (cx, cy-20), cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,0),2)
                # cv2.putText(self.VideoFrame, f"Depth: {int(depth_value)}mm", (cx, cy-20), cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,0),2)
                cv2.putText(self.VideoFrame, f"{color_label}, {block_shape}", (cx-30, cy+40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
                cv2.putText(self.VideoFrame, str(int(theta)), (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), thickness=2)
            
            cv2.drawContours(self.VideoFrame, contour, -1, (0, 255, 255), 2)


            # append all large blocks
            if w * h > 2000 and abs(w - h) <= 5:
                world_x, world_y, world_z = self.convertPixelToWorld(cx, cy)
                
                detected_large_blocks.append({
                        "orientation": theta,
                        "color": color_label,
                        "size": (w, h),
                        "position": (world_x, world_y, world_z),
                        "depth": world_z
                })

            # append all small blocks
            if w * h > 800 and w * h < 1500 and abs(w - h) <= 5:
                world_x, world_y, world_z = self.convertPixelToWorld(cx, cy)

                detected_small_blocks.append({
                        "orientation": theta,
                        "color": color_label,
                        "size": (w, h),
                        "position": (world_x, world_y, world_z),
                        "depth": world_z
                })

            # append the basketball
            if color_label is "orange" and block_shape is "square":
                world_x, world_y, world_z = self.convertPixelToWorld(cx, cy)
                self.detected_ball.append({ 
                        "orientation": theta,
                        "color": color_label,
                        "size": (w, h),
                        "position": (world_x, world_y, world_z),
                        "depth": world_z
                        })

        # store the detected blocks info in the global variable only once when there is event task
        if self.frame_captured == True:
            self.detected_large_blocks.clear()
            self.detected_small_blocks.clear()

            self.detected_large_blocks = detected_large_blocks.copy()
            self.detected_small_blocks = detected_small_blocks.copy()
            # self.frame_captured = False

        # print("detected large blocks: ", self.detected_large_blocks)
        # print("large blocks list size: ", len(self.detected_large_blocks))

        # print("detected small blocks: ", self.detected_small_blocks)
        # print("small blocks list size: ", len(self.detected_small_blocks))

        # print("ball  number", len(self.detected_ball))
        # print("ball location", self.detected_ball)

        self.camera_frame_cnt += 1


    def ColorizeDepthFrame(self):
        """!
        @brief Converts frame to colormaped formats in HSV and RGB
        """
        self.DepthFrameHSV[..., 0] = self.DepthFrameRaw >> 1
        self.DepthFrameHSV[..., 1] = 0xFF
        self.DepthFrameHSV[..., 2] = 0x9F
        self.DepthFrameRGB = cv2.cvtColor(self.DepthFrameHSV,
                                          cv2.COLOR_HSV2RGB)

    def loadVideoFrame(self):
        """!
        @brief      Loads a video frame.
        """
        self.VideoFrame = cv2.cvtColor(
            cv2.imread("data/rgb_image.png", cv2.IMREAD_UNCHANGED),
            cv2.COLOR_BGR2RGB)
        img = self.VideoFrame
        if self.camera.homography is not None:
            new_img = cv2.warpPerspective(img, self.homography, (img.shape[1], img.shape[0]))
            img = new_img
        self.VideoFrame = img

    def loadDepthFrame(self):
        """!
        @brief      Loads a depth frame.
        """
        self.DepthFrameRaw = cv2.imread("data/raw_depth.png",
                                        0).astype(np.uint16)

    def convertQtVideoFrame(self):
        """!
        @brief      Converts frame to format suitable for Qt

        @return     QImage
        """

        try:
            frame = cv2.resize(self.VideoFrame, (1280, 720))
            img = QImage(frame, frame.shape[1], frame.shape[0],
                         QImage.Format_RGB888)
            
            return img
        except:
            return None

    def convertQtGridFrame(self):
        """!
        @brief      Converts frame to format suitable for Qt

        @return     QImage
        """

        try:
            frame = cv2.resize(self.GridFrame, (1280, 720))
            img = QImage(frame, frame.shape[1], frame.shape[0],
                         QImage.Format_RGB888)
            return img
        except:
            return None

    

    def convertQtDepthFrame(self):
        """!
       @brief      Converts colormaped depth frame to format suitable for Qt

       @return     QImage
       """
        try:
            img = QImage(self.DepthFrameRGB, self.DepthFrameRGB.shape[1],
                         self.DepthFrameRGB.shape[0], QImage.Format_RGB888)
            return img
        except:
            return None

    def convertQtTagImageFrame(self):
        """!
        @brief      Converts tag image frame to format suitable for Qt

        @return     QImage
        """

        try:
            frame = cv2.resize(self.TagImageFrame, (1280, 720))
            img = QImage(frame, frame.shape[1], frame.shape[0],
                         QImage.Format_RGB888)
            return img
        except:
            return None

    def getAffineTransform(self, coord1, coord2):
        """!
        @brief      Find the affine matrix transform between 2 sets of corresponding coordinates.

        @param      coord1  Points in coordinate frame 1
        @param      coord2  Points in coordinate frame 2

        @return     Affine transform between coordinates.
        """
        pts1 = coord1[0:3].astype(np.float32)
        pts2 = coord2[0:3].astype(np.float32)
        print(cv2.getAffineTransform(pts1, pts2))
        return cv2.getAffineTransform(pts1, pts2)

    def loadCameraCalibration(self, file = "~/"):
        """!
        @brief      Load camera intrinsic matrix from file.

                    TODO: use this to load in any calibration files you need to

        @param      file  The file
        """
        # Define rotation angles in radians
        roll =  np.radians(-172) # Tilt along x-axis
        pitch = np.radians(0)    # Tilt along y-axis
        yaw = np.radians(1.5)    # No horizontal rotation (z-axis)

        # Define rotation matrices
        R_x = np.array([
            [1, 0, 0],
            [0, np.cos(roll), -np.sin(roll)],
            [0, np.sin(roll), np.cos(roll)]
        ])

        R_y = np.array([
            [np.cos(pitch), 0, np.sin(pitch)],
            [0, 1, 0],
            [-np.sin(pitch), 0, np.cos(pitch)]
        ])

        R_z = np.array([
            [np.cos(yaw), -np.sin(yaw), 0],
            [np.sin(yaw), np.cos(yaw), 0],
            [0, 0, 1]
        ])

        # Combine rotations: R = R_z * R_y * R_x
        rotation_matrix = R_z @ R_y @ R_x
        translator_vector = np.array([15, 155, 1030])

        # Create extrinsic matrix
        extrinsic_matrix = np.hstack((rotation_matrix, translator_vector.reshape(-1, 1)))
        extrinsic_matrix = np.vstack((extrinsic_matrix, [0, 0, 0, 1]))
        
        self.extrinsic_matrix = extrinsic_matrix

    def convertPixelToWorld(self, px, py):
        inverse_intrinsic_matrix = np.linalg.inv(self.intrinsic_matrix)
        
        if self.DepthFrameRaw.any() != 0:
            z = self.DepthFrameRaw[py][px]
            pixel_coordinate = np.array([[px], [py], [1]])

            if self.camera_calibrated is True:
                H_inv = np.linalg.inv(self.homography)

                pixel_coordinate = H_inv @ pixel_coordinate
                pixel_coordinate = pixel_coordinate / pixel_coordinate[2]
                z = self.DepthFrameRaw[int(pixel_coordinate[1])][int(pixel_coordinate[0])]

            camera_coordinate = z * np.dot(inverse_intrinsic_matrix, pixel_coordinate)

            world_coordinates = self.extrinsic_matrix_inv @ np.vstack((camera_coordinate, [[1]])) 

            # this offset is calcuated for Z to make sure all the height in workspace are same in both X and Y 
            delta_YZ = ( 0 - (-14) ) * (430 - world_coordinates[1]) / (430 - (-134))
            delta_XZ = ( 0 - (-5) ) * (405 - world_coordinates[0]) / (405 - (-407))

            world_coordinates[2] += delta_YZ 
            world_coordinates[2] += delta_XZ

            world_coordinates = world_coordinates[:3].flatten().tolist()

        return world_coordinates


    def blockDetector(self):
        """!
        @brief      Detect blocks from rgb

                    TODO: Implement your block detector here. You will need to locate blocks in 3D space and put their XYZ
                    locations in self.block_detections
        """

    """
    This function is redesigned and referenced by ChatGPT
    """
    def transform_images(self):
        """
        Transforms the RGB and depth images to a new viewpoint based on the provided camera extrinsic matrices.

        Parameters:
            rgb_img (np.array): Original RGB image.
            depth_img (np.array): Original depth image.
            K (np.array): Camera intrinsic matrix (3x3).
            T_i (np.array): Initial camera extrinsic matrix (4x4) representing the pose of the camera in the world frame.
            T_f (np.array): Final camera extrinsic matrix (4x4) representing the desired pose of the camera in the world frame.

        Returns:
            tuple: Transformed RGB image, Transformed depth image.
        """

        rgb_img = self.VideoFrame.copy()
        depth_img = self.DepthFrameRaw.copy()
        K = self.intrinsic_matrix
        T_i = self.extrinsic_matrix
        T_f = np.array([
                        [1, 0,  0, 0],
                        [0, -1, 0, 0],
                        [0, 0, -1, 1000],   
                        [0, 0,  0, 1]
                        ])


        # Use to ensure that the entire transformed image is contained within the output
        scale_factor=1

        h, w = rgb_img.shape[:2]
        
        # Calculate the relative transformation matrix between the initial and final camera poses
        T_relative = np.dot(T_f, np.linalg.inv(T_i))
        
        # Compute the new projection matrix for the RGB image
        P_new = np.dot(K, T_relative[:3, :3])
        P_inv = np.linalg.inv(P_new)
        
        # Compute the homography for RGB image
        H_rgb = self.homography
        
        # Create a larger canvas for RGB
        enlarged_h_rgb, enlarged_w_rgb = int(h * scale_factor), int(w * scale_factor)
        
        # Warp the RGB image using the computed homography onto the larger canvas
        warped_rgb = cv2.warpPerspective(rgb_img, H_rgb, (enlarged_w_rgb, enlarged_h_rgb))
        
        # For the depth values, we first transform them to 3D points, apply the T_relative transformation, and then project them back to depth values
        # Back-project to 3D camera coordinates
        u = np.repeat(np.arange(w)[None, :], h, axis=0)
        v = np.repeat(np.arange(h)[:, None], w, axis=1)
        
        Z = depth_img
        X = (u - K[0,2]) * Z / K[0,0]
        Y = (v - K[1,2]) * Z / K[1,1]
        
        # Homogeneous coordinates in the camera frame
        points_camera_frame = np.stack((X, Y, Z, np.ones_like(Z)), axis=-1)
        
        # Apply the relative transformation to the depth points
        points_transformed = np.dot(points_camera_frame, T_relative.T)
        
        # Project back to depth values
        depth_transformed = points_transformed[..., 2]
        
        # Create a larger canvas for depth
        enlarged_h_depth, enlarged_w_depth = int(h * scale_factor), int(w * scale_factor)
        
        # Use the same homography as RGB for depth
        warped_depth = cv2.warpPerspective(depth_transformed, H_rgb, (enlarged_w_depth, enlarged_h_depth))

        return warped_rgb, warped_depth
    """
    This function is redesigned and referenced by ChatGPT
    """


    """
    This function is redesigned by ChatGPT
    """
    def retrieve_area_color(self, data, contour):
        mask = np.zeros(data.shape[:2], dtype="uint8")
        cv2.drawContours(mask, [contour], -1, 255, -1)

        masked_pixels = data[np.where(mask==255)]

        if len(masked_pixels) == 0:
            return "Unknown"

        median_bgr = np.median(masked_pixels, axis=0).astype(np.uint8)

        median_hsv = cv2.cvtColor(np.uint8([[median_bgr]]), cv2.COLOR_RGB2HSV)[0][0]

        for label, (lower, upper) in self.color_ranges.items():
            if all(lower[i] <= median_hsv[i] <= upper[i] for i in range(3)):
                return label

        return "Unknown"
    """
    This function is redesigned by ChatGPT
    """


    """ 
    This function code is generated and refereced from ChatGPT
    """
    def classify_block_shape(self, contour, image):
        """ Classify the shape of a block based on contour properties. """

        # Compute bounding box and aspect ratio
        (x, y), (w, h), theta = cv2.minAreaRect(contour)

        if min(w, h) == 0:  # Prevent division by zero
            return "unknown"

        aspect_ratio = max(w, h) / min(w, h)

        # Area and Perimeter for shape identification
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)

        if perimeter == 0:
            return "unknown"

        circularity = (4 * np.pi * area) / (perimeter ** 2)

        #  **Circle Detection**: High circularity and aspect ratio ≈ 1
        if 0.85 < circularity < 1.2 and 0.9 < aspect_ratio < 1.1:
            return "circle"

        #  **Square & Rectangle Detection**: Uses aspect ratio
        if 0.9 < aspect_ratio < 1.1:  
            # Extract ROI from the original image and convert to grayscale
            x, y, w, h = cv2.boundingRect(contour)
            roi = image[y:y+h, x:x+w]

            if len(roi.shape) == 3:  # Convert to grayscale if it's a color image
                roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            else:
                roi_gray = roi  # Already grayscale

            # Apply Harris Corner Detection to confirm square (should have 4 corners)
            corners = cv2.goodFeaturesToTrack(roi_gray, maxCorners=4, qualityLevel=0.01, minDistance=10)

            if corners is not None and len(corners) >= 4:
                return "square"
            else:
                return "circle"  # If not enough corners, it's more likely a circle
    
        elif aspect_ratio > 1.2:
            return "rectangle"

        # **Check if the shape is an arch (not convex)**
        if not cv2.isContourConvex(contour):
            return "arch or semi-circle"

        return "unknown"
    """
    This function code is generated and refereced from ChatGPT
    """


    def detectBlockInColor(self):
        """!
        @brief      Detect blocks from color

                    TODO: Implement a blob detector to find blocks in the rgb image
        """


    def detectBlocksInDepthImage(self):
        """!
        @brief      Detect blocks from depth

                    TODO: Implement a blob detector to find blocks in the depth image
        """


    def projectGridInRGBImage(self):
        """!
        @brief      projects

                    TODO: Use the intrinsic and extrinsic matricies to project the gridpoints 
                    on the board into pixel coordinates. copy self.VideoFrame to self.GridFrame
                    and draw on self.GridFrame the grid intersection points from self.grid_points
                    (hint: use the cv2.circle function to draw circles on the image)
        """
        modified_image = self.VideoFrame.copy()

        all_points = np.stack([self.grid_points[0].ravel(), self.grid_points[1].ravel(), np.zeros_like(self.grid_points[0].ravel()), np.ones_like(self.grid_points[0].ravel())], axis = -1)

        if self.camera_calibrated is True:
            c_points = np.dot(self.extrinsic_matrix[0:3, :], all_points.T)
            w_points = np.dot(self.intrinsic_matrix, c_points)
            pix_points = self.homography @ w_points

            pix_x = pix_points[0, :] / pix_points[2, :]
            pix_y = pix_points[1, :] / pix_points[2, :]

            for px, py in zip(pix_x, pix_y):
                cv2.circle(modified_image, (int(px), int(py)), radius = 2, color = self.red, thickness = 2)
        
        self.GridFrame = modified_image
     
    
    def drawTagsInRGBImage(self, msg):
        """
        @brief      Draw tags from the tag detection

                    TODO: Use the tag detections output, to draw the corners/center/tagID of
                    the apriltags on the copy of the RGB image. And output the video to self.TagImageFrame.
                    Message type can be found here: /opt/ros/humble/share/apriltag_msgs/msg

                    center of the tag: (detection.centre.x, detection.centre.y) they are floats
                    id of the tag: detection.id
        """
        modified_image = self.VideoFrame.copy()
        # Write your code here

        for detection in msg.detections:
            tag_id = detection.id
            tag_center = (int(detection.centre.x), int(detection.centre.y))
            tag_corners = [(int(corner.x), int(corner.y)) for corner in detection.corners]

            if self.camera_calibrated is True:
                tag_center_3d = np.array([[tag_center[0]], [tag_center[1]], [1]])
                tag_corners_3d = np.array([[corner[0] for corner in tag_corners],
                                            [corner[1] for corner in tag_corners],
                                            [1, 1, 1, 1]])
                homo_center = self.homography @ tag_center_3d
                homo_corners = self.homography @ tag_corners_3d

                homo_center /= homo_center[2]
                warped_center = (int(homo_center[0]), int(homo_center[1]))

                warped_corners = []
                for i in range(4):
                    homo_corners[:, i] /= homo_corners[2, i]
                    warped_corners.append((int(homo_corners[0, i]), int(homo_corners[1, i])))

                tag_center = warped_center
                tag_corners = warped_corners


            cv2.putText(modified_image, f"ID: {tag_id}", (tag_center[0] + 25, tag_center[1] - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.red, 2)
            cv2.circle(modified_image, tag_center, radius = 2, color = self.green, thickness = 2)
            
            for i in range(len(tag_corners)):
                cv2.line(modified_image, tag_corners[i], tag_corners[(i + 1) % 4], color = self.blue, thickness = 2)

            
        self.TagImageFrame = modified_image

class ImageListener(Node):
    def __init__(self, topic, camera):
        super().__init__('image_listener')
        self.topic = topic
        self.bridge = CvBridge()
        self.image_sub = self.create_subscription(Image, topic, self.callback, 10)
        self.camera = camera

    def callback(self, data):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(data, data.encoding)
        except CvBridgeError as e:
            print(e)
        # modify the cv_image
        if self.camera.homography is not None:
            # homo_inv = np.linalg.inv(self.camera.homography)
            new_img = cv2.warpPerspective(cv_image, self.camera.homography, (cv_image.shape[1], cv_image.shape[0]))
            cv_image = new_img

        self.camera.VideoFrame = cv_image


class TagDetectionListener(Node):
    def __init__(self, topic, camera):
        super().__init__('tag_detection_listener')
        self.topic = topic
        self.tag_sub = self.create_subscription(
            AprilTagDetectionArray,
            topic,
            self.callback,
            10
        )
        self.camera = camera

    def callback(self, msg):
        self.camera.tag_detections = msg
        self.camera.tag_listening = True
        if np.any(self.camera.VideoFrame != 0):
            self.camera.drawTagsInRGBImage(msg)


class CameraInfoListener(Node):
    def __init__(self, topic, camera):
        super().__init__('camera_info_listener')  
        self.topic = topic
        self.tag_sub = self.create_subscription(CameraInfo, topic, self.callback, 10)
        self.camera = camera

    def callback(self, data):
        self.camera.intrinsic_matrix = np.reshape(data.k, (3, 3))
        # print(self.camera.intrinsic_matrix)


class DepthListener(Node):
    def __init__(self, topic, camera):
        super().__init__('depth_listener')
        self.topic = topic
        self.bridge = CvBridge()
        self.image_sub = self.create_subscription(Image, topic, self.callback, 10)
        self.camera = camera

    def callback(self, data):
        try:
            cv_depth = self.bridge.imgmsg_to_cv2(data, data.encoding)
            # cv_depth = cv2.rotate(cv_depth, cv2.ROTATE_180)
        except CvBridgeError as e:
            print(e)
        self.camera.DepthFrameRaw = cv_depth
        # self.camera.DepthFrameRaw = self.camera.DepthFrameRaw / 2
        # self.camera.calibrateDepth()
        self.camera.ColorizeDepthFrame()

        # Only transform the image to a new viewpoint when doing calibration
        # this transform gives warpped rgb and depth
        if self.camera.camera_calibrated is True:
            warped_rgb, warped_depth = self.camera.transform_images()

            # Assuming max_depth_value is the maximum depth value 
            max_depth_value = 1000   
            clipped_depth = np.clip(warped_depth, 0, max_depth_value)

            # Convert to 8-bit image to apply colormap
            scaled_depth = cv2.convertScaleAbs(clipped_depth, alpha=(255.0/max_depth_value))
            warped_depth_color = cv2.applyColorMap(scaled_depth, cv2.COLORMAP_JET)

            self.camera.DepthFrameRaw_warped = warped_depth
            self.camera.DepthFrameRGB = warped_depth_color


class VideoThread(QThread):
    updateFrame = pyqtSignal(QImage, QImage, QImage, QImage)

    def __init__(self, camera, parent=None):
        QThread.__init__(self, parent=parent)
        self.camera = camera
        image_topic = "/camera/color/image_raw"
        depth_topic = "/camera/aligned_depth_to_color/image_raw"
        camera_info_topic = "/camera/color/camera_info"
        tag_detection_topic = "/detections"
        image_listener = ImageListener(image_topic, self.camera)
        depth_listener = DepthListener(depth_topic, self.camera)
        camera_info_listener = CameraInfoListener(camera_info_topic,
                                                  self.camera)
        tag_detection_listener = TagDetectionListener(tag_detection_topic,
                                                      self.camera)
        
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(image_listener)
        self.executor.add_node(depth_listener)
        self.executor.add_node(camera_info_listener)
        self.executor.add_node(tag_detection_listener)

    def run(self):
        if __name__ == '__main__':
            cv2.namedWindow("Image window", cv2.WINDOW_NORMAL)
            cv2.namedWindow("Depth window", cv2.WINDOW_NORMAL)
            cv2.namedWindow("Tag window", cv2.WINDOW_NORMAL)
            cv2.namedWindow("Grid window", cv2.WINDOW_NORMAL)
            time.sleep(0.5)
        try:
            while rclpy.ok():
                if self.camera.camera_calibrated is True:
                    self.camera.processVideoFrame()

                start_time = time.time()
                rgb_frame = self.camera.convertQtVideoFrame()
                depth_frame = self.camera.convertQtDepthFrame()
                tag_frame = self.camera.convertQtTagImageFrame()
                self.camera.projectGridInRGBImage()
                
                grid_frame = self.camera.convertQtGridFrame()
                if ((rgb_frame != None) & (depth_frame != None)):
                    self.updateFrame.emit(
                        rgb_frame, depth_frame, tag_frame, grid_frame)
                self.executor.spin_once() # comment this out when run this file alone.
                elapsed_time = time.time() - start_time
                sleep_time = max(0.03 - elapsed_time, 0)
                time.sleep(sleep_time)

                if __name__ == '__main__':                        
                    cv2.imshow(
                        "Image window",
                        cv2.cvtColor(self.camera.VideoFrame, cv2.COLOR_RGB2BGR))
                    cv2.imshow("Depth window", self.camera.DepthFrameRGB)
                    cv2.imshow(
                        "Tag window",
                        cv2.cvtColor(self.camera.TagImageFrame, cv2.COLOR_RGB2BGR))
                    cv2.imshow("Grid window",
                        cv2.cvtColor(self.camera.GridFrame, cv2.COLOR_RGB2BGR))
                    cv2.waitKey(3)
                    time.sleep(0.03)
        except KeyboardInterrupt:
            pass
        
        self.executor.shutdown()




def main(args=None):
    rclpy.init(args=args)
    try:
        camera = Camera()
        videoThread = VideoThread(camera)
        videoThread.start()
        try:
            videoThread.executor.spin()
        finally:
            videoThread.executor.shutdown()
    finally:
        rclpy.shutdown()


if __name__ == '__main__':
    main()