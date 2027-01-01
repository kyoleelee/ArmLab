"""!
The state machine that implements the logic.
"""
from PyQt5.QtCore import QThread, Qt, pyqtSignal, pyqtSlot, QTimer
import time
import numpy as np
import rclpy
import cv2
from kinematics import *

class StateMachine():
    """!
    @brief      This class describes a state machine.

                TODO: Add states and state functions to this class to implement all of the required logic for the armlab
    """

    def __init__(self, rxarm, camera):
        """!
        @brief      Constructs a new instance.

        @param      rxarm   The rxarm
        @param      planner  The planner
        @param      camera   The camera
        """
        self.rxarm = rxarm
        self.camera = camera
        self.status_message = "State: Idle"
        self.current_state = "idle"
        self.next_state = "idle"
        self.grab_position = None
        self.drop_position = None

        self.waypoints = [
            [-np.pi/2,       -0.5,      -0.3,          0.0,        0.0],
            [0.75*-np.pi/2,   0.5,       0.3,     -np.pi/3,    np.pi/2],
            [0.5*-np.pi/2,   -0.5,      -0.3,      np.pi/2,        0.0],
            [0.25*-np.pi/2,   0.5,       0.3,     -np.pi/3,    np.pi/2],
            [0.0,             0.0,       0.0,          0.0,        0.0],
            [0.25*np.pi/2,   -0.5,      -0.3,          0.0,    np.pi/2],
            [0.5*np.pi/2,     0.5,       0.3,     -np.pi/3,        0.0],
            [0.75*np.pi/2,   -0.5,      -0.3,          0.0,    np.pi/2],
            [np.pi/2,         0.5,       0.3,     -np.pi/3,        0.0],
            [0.0,             0.0,       0.0,          0.0,        0.0]]
        self.recorded_joint_positions = [
            [ 0.3850292 , -0.08897088,  0.54302919,  1.1336118 ,  0.46019426],
            [0.45099038, 0.08743691, 0.51695156, 0.9909516 , 0.47706804], 
            [0.41264084, 0.02914564, 0.15493207, 1.39285457, 0.47706804], 
            [-1.30234969, -0.08897088,  0.33900976,  1.22565067,  0.37275735], 
            [-1.25479627,  0.13499032,  0.44332045,  0.98021376,  0.37735927], 
            [-1.32842743, -0.02300971,  0.33747578,  1.27627206,  0.25157285], 
            [-0.39116511, -0.08283497,  0.42644668,  1.19497108, -0.33900976], 
            [-0.40343696,  0.09203885,  0.54456317,  0.94186425, -0.41264084], 
            [-0.39423308, -0.00153398,  0.24390295,  1.32842743, -0.41264084], 
            [0.43411657, 0.00306796, 0.28992239, 1.32996142, 0.42798066], 
            [0.4310486 , 0.11811652, 0.47860202, 1.04003906, 0.43258259], 
            [0.40803891, 0.05829127, 0.0720971 , 1.4894954 , 0.41877678], 
            [-1.27627206, -0.16873789,  0.43718454,  1.13207781,  0.40957287], 
            [-1.282408  ,  0.10737866,  0.43871853,  1.01702929,  0.40957287], 
            [-1.25939822,  0.0398835 ,  0.10277671,  1.4296701 ,  0.40803891], 
            [-0.38042724,  0.00153398,  0.19481556,  1.41893232, -0.31906801], 
            [-0.3850292 ,  0.09050487,  0.52001953,  1.00782537, -0.44178647], 
            [-0.34207773, -0.03067962, -0.04601942,  1.282408  , -0.43565056]]  

        self.to_sky_joints_drop_pos = [
            [ 0.02454369, -0.11044662,  0.36355346,  1.33302939,  0.03374758],
            [ 0.02300971, -0.0398835 ,  0.39269909,  1.27473807,  0.02607767],
            [ 0.01533981, -0.06749516,  0.13192235,  1.57539833,  0.01840777],
            [ 0.01687379, -0.13652429,  0.03067962,  1.65363133,  0.02761165],
            [ 0.02300971, -0.03528156, -0.21782528,  1.86992264,  0.01687379],
            [ 0.01380583,  0.04295146, -0.58137876,  2.08467984,  0.00920388],
            [ 0.04295146, -1.05231082,  1.00322342,  0.0966408 , -0.01380583],
            [ 0.02607767, -1.01856327,  0.84522343,  0.21015537, -0.00920388],
            [ 0.02607767, -1.01856327,  0.84522343,  0.21015537, -0.00920388]]

        self.to_sky_joints_drop = [
            [0.02454369, 0.04448544, 0.55836904, 1.01856327, 0.02607767],
            [ 0.02300971, -0.00153398,  0.41264084,  1.22871864,  0.02454369],
            [ 0.01687379, -0.0398835 ,  0.26998064,  1.41893232,  0.02454369],
            [ 0.01687379, -0.04141748,  0.08283497,  1.62141776,  0.01687379],
            [ 0.02300971, -0.01380583, -0.14726216,  1.81776726,  0.01380583],
            [ 0.01380583,  0.04448544, -0.42031074,  2.02485466,  0.01840777],
            [ 0.00460194, -1.05691278,  1.13974774, -0.06749516,  0.02607767],
            [ 0.02607767, -1.05077684,  0.93266034,  0.15646605, -0.01533981]]

        self.ball_loader_joints = [
            [0, 0, -90*np.pi/180, 0, 0], 
            [ 1.0753206 ,  0.40803891, -0.63506806,  1.61988378, -0.54302919],
            [ 1.07378662,  0.52308744, -0.71483505,  1.60914588, -0.53689331],
            [ 1.09066033,  0.46172822, -0.54456317,  1.47415555, -0.38963112],
            [ 1.09066033,  0.58137876, -0.70869917,  1.58920419, -0.39269909],
            [ 1.09066033,  0.63813603, -0.7593205 ,  1.63215566, -0.39116511],
            [ 1.10906816,  0.38042724, -0.62279624,  1.58920419, -0.39576706],
            [0, 0, -90*np.pi/180, 0, 0]]


    def set_next_state(self, state):
        """!
        @brief      Sets the next state.

            This is in a different thread than run so we do nothing here and let run handle it on the next iteration.

        @param      state  a string representing the next state.
        """
        self.next_state = state

    def run(self):
        """!
        @brief      Run the logic for the next state

                    This is run in its own thread.

                    TODO: Add states and functions as needed.
        """

        # IMPORTANT: This function runs in a loop. If you make a new state, it will be run every iteration.
        #            The function (and the state functions within) will continuously be called until the state changes.

        if self.next_state == "initialize_rxarm":
            self.initialize_rxarm()

        if self.next_state == "idle":
            self.idle()

        if self.next_state == "estop":
            self.estop()

        if self.next_state == "execute":
            self.execute()

        if self.next_state == "calibrate":
            self.calibrate()

        if self.next_state == "detect":
            self.detect()

        if self.next_state == "manual":
            self.manual()

        if self.next_state == "record":
            self.record_joint_positions()

        if self.next_state == "clear":
            self.record_clear()
        
        if self.next_state == "execute_pick_and_place":  # New state for pick and place
            self.execute_pick_and_place()
        
        if self.next_state == "sort_and_stack":  # New state for pick and place
            self.sort_and_stack()
        
        if self.next_state == "line_them_up":  # New state for pick and place
            self.line_them_up()

        if self.next_state == "to_the_sky":  # New state for pick and place
            self.to_the_sky()

        if self.next_state == "capture a frame":  # New state for pick and place
            self.capture_a_frame()
        
        if self.next_state == "fk_error":  # New state for pick and place
            self.fk_error()
        
        if self.next_state == "launch_ball":  # New state for pick and place
            self.launch_ball()
        
        

    """Functions run for each state"""

    def manual(self):
        """!
        @brief      Manually control the rxarm
        """
        self.status_message = "State: Manual - Use sliders to control arm"
        self.current_state = "manual"

    def idle(self):
        """!
        @brief      Do nothing
        """
        self.status_message = "State: Idle - Waiting for input"
        self.current_state = "idle"

    def estop(self):
        """!
        @brief      Emergency stop disable torque.
        """
        self.status_message = "EMERGENCY STOP - Check rxarm and restart program"
        self.current_state = "estop"
        self.rxarm.disable_torque()

    def execute(self):
        """!
        @brief      Go through all waypoints
        TODO: Implement this function to execute a waypoint plan
              Make sure you respect estop signal
        """

        self.status_message = "State: Execute - Executing motion plan"

        self.rxarm.gripper.release()

        close_list = [1, 7, 13]
        open_list = [4, 10, 16]
        
        # for i in range(10):
        #     # self.rxarm.set_positions([0, 0, -90*np.pi/180, 0, 0])
        #     counter = 1
        #     for row in self.recorded_joint_positions:
        #         self.rxarm.set_positions(row)
        #         time.sleep(3)
        #         if counter in open_list:
        #             self.rxarm.gripper.release()
        #         if counter in close_list:
        #             self.rxarm.gripper.grasp()

        #         counter +=1  
        #     print("count: ", counter)     
        pose_for_fk = []
        counter = 0
        for row in self.recorded_joint_positions:
            self.rxarm.set_positions(row)
            
            time.sleep(3)

            ee_pose = self.rxarm.get_ee_pose()
            pose_for_fk.append(ee_pose)

            if counter in open_list:
                self.rxarm.gripper.release()
            if counter in close_list:
                self.rxarm.gripper.grasp()

            counter +=1  

        print("ee_pose: ")
        print(pose_for_fk)

        # sleep
        self.rxarm.sleep()

        self.next_state = "idle"
    
    def fk_error(self):
        """!
        @brief      Go through all waypoints
        TODO: Implement this function to execute a waypoint plan
              Make sure you respect estop signal
        """

        self.status_message = "State: Calculate Forward Kinematic Error"

  
        pose_for_fk = []

        for row in self.recorded_joint_positions:
            ee_T = FK_dh(self.rxarm.dh_params, row, self.rxarm.num_joints)
            ee_pose = get_pose_from_T(ee_T)
            pose_for_fk.append(ee_pose)

        print("ee_pose: ")
        print(pose_for_fk)

        self.next_state = "idle"

    def calibrate(self):
        """!
        @brief      Gets the user input to perform the calibration
        """
        self.current_state = "calibrate"

        """TODO Perform camera calibration routine here"""
        self.status_message = "Calibration - Completed Calibration"

        distCoeffs = self.camera.distortion.reshape((5,1))
        K = self.camera.intrinsic_matrix

        world_points = np.array([[-250, -25, 0], 
                                [250, -25, 0], 
                                [250, 275, 0], 
                                [-250, 275, 0]])
        
        image_points = []

        detection_id_to_world_points = {
            1: [335, 510, 0],
            2: [835, 510, 0], 
            3: [835, 210, 0],
            4: [335, 210, 0]
        }

        detection_id_2_uv = {}

        src_pts = []
        dest_pts = []

        for detection in self.camera.tag_detections.detections:
            tag_id = detection.id
            tag_center = [int(detection.centre.x), int(detection.centre.y)]
            detection_id_2_uv[tag_id] = tag_center
            image_points.append(tag_center)
        
        image_points = np.array(image_points)

        [_, R_exp, t] = cv2.solvePnP(world_points.astype(np.float32),
                                 image_points.astype(np.float32),
                                 K,
                                 distCoeffs,
                                 flags=cv2.SOLVEPNP_ITERATIVE)
        R, _ = cv2.Rodrigues(R_exp)

        extrinsic_from_pnp = np.row_stack((np.column_stack((R, t)), (0, 0, 0, 1)))
        # print("extrinsic_pnp:" , extrinsic_from_pnp)

        self.camera.extrinsic_matrix = extrinsic_from_pnp
        self.camera.extrinsic_matrix_inv = np.linalg.inv(extrinsic_from_pnp)


        for uvid in detection_id_2_uv:
            src_pts.append(detection_id_2_uv[uvid])
            dest_pts.append(detection_id_to_world_points[uvid])

        src_pts = np.array(src_pts).reshape((4,2))
        dest_pts = np.delete(dest_pts, -1, axis=1)

        ratio = (720 / 650) * 0.975
        dest_pts = dest_pts * ratio

        H = cv2.findHomography(src_pts, dest_pts)[0]
        self.camera.homography = H
        # print("homography: ", self.camera.homography)

        self.camera.camera_calibrated = True

        # new_img = cv2.warpPerspective(self.camera.VideoFrame, self.camera.homography, (self.camera.VideoFrame.shape[1], self.VideoFrame.shape[0]))
        # self.camera.VideoFrame = new_img
        
        self.next_state = "idle"


    def execute_pick_and_place(self):
        """!
        @brief Executes the pick-and-place sequence based on stored click positions.
        """
        if self.grab_position is None or self.drop_position is None:
            print("Error: Grab or drop position not set!")
            self.next_state = "idle"
            return

        self.status_message = "Executing Pick-and-Place"

        grab_x, grab_y, grab_z = self.grab_position
        drop_x, drop_y, drop_z = self.drop_position
        print("grab position: ", self.grab_position)
        print("drop position: ", self.drop_position)

        grab_step = 40
        drop_step = 85
        z_offset = 10
        drop_z_offset = 35

        psi_for_grab = self.camera.theta_for_grab * np.pi / 180
        joint_angles =[]

        def move_to_position(pose):
            """ Helper function to move the arm safely using IK """
            joint_angles = self.rxarm.get_ik_joints(pose, psi_for_grab)

            if joint_angles is None:
                print(f"Error: IK failed for pose {pose}, aborting operation.")
                self.rxarm.gripper.release()
                self.reset_grab_drop_position()
                self.next_state = "idle"
                return False

            self.rxarm.set_positions(joint_angles)

            print("joint angles: ", joint_angles)
            time.sleep(2)
            return True

        # Move to grab position (above the block)
        grab_pose = [grab_x, grab_y,(grab_z) + grab_step, np.pi/2, 0, 0]  
        if not move_to_position(grab_pose): return
        print("grab_pose[3]: ", grab_pose[3])


        # Turn the wrist
        if self.camera.theta_for_grab is not None :
            psi_for_grab = self.camera.theta_for_grab * np.pi / 180

        print("block angle (rad): ", psi_for_grab)

        if not move_to_position(grab_pose): return
        self.camera.theta_saved = False
        self.camera.theta_for_grab = 0

        # Move down slowly
        grab_pose[2] = (grab_z) + z_offset
        if not move_to_position(grab_pose): return

        # Close gripper
        self.rxarm.gripper.grasp()
        time.sleep(1)

        # Lift up
        grab_pose[2] = (grab_z) + drop_step
        if not move_to_position(grab_pose): return

        # Move to drop position (above)
        drop_pose = [drop_x, drop_y, (drop_z) + drop_step, np.pi/2, 0, 0]
        if not move_to_position(drop_pose): return

        # Move down slowly
        drop_pose[2] = (drop_z) + drop_z_offset
        if not move_to_position(drop_pose): return

        # Open gripper
        self.rxarm.gripper.release()
        time.sleep(1)

        # Lift up again
        drop_pose[2] = (drop_z) + drop_step
        if not move_to_position(drop_pose): return

        # Reset for next cycle
        self.reset_grab_drop_position()
        
    
    def reset_grab_drop_position(self):
        self.grab_position = None
        self.drop_position = None
        self.next_state = "initialize_rxarm"
        # self.next_state = "idle"

    ''' Event 1: Sort and Stack '''
    def unstack_blocks(self, stacked_block, block_size):
        if block_size == "large":
            drop_position = [0, 225, 0]
        else:
            drop_position = [0, 225, 0]

        grab_position = stacked_block["position"]
        print("world z: ", grab_position[-1])
        # grab_position[-1] = stacked_block["depth"]
        print("depth: ", stacked_block["depth"])

        self.rxarm.pick_and_place_event1(grab_position, drop_position, stacked_block["orientation"], block_size)


    def sort_and_stack(self):
        self.status_message = "Event 1: Sort and Stack Start!"
        self.current_state = "sort_and_stack"

        # level 1: 3 large blocks (R G and B), not stacked
        """
        Based on your selected level, 
        specific blocks (cubes) will be placed on the positive half-plane (in front of the robotic arm). 
        Your team needs to sort small blocks to the left 
        and large ones to the right of the arm in the negative half plane. 
        Depending on the level, you may need to stack them as well.
        """

        self.camera.frame_captured = True

        while (len(self.camera.detected_large_blocks) != 3):
            print("Error: Not all large blocks detected")
            print("large: ", len(self.camera.detected_large_blocks))
            print((self.camera.detected_large_blocks))

            for block in self.camera.detected_large_blocks:
                if block["depth"] > 45:
                    print("large block stacked")
                    print("stacked large color: ", block["color"])
                    self.unstack_blocks(block, "large")

            self.rxarm.set_positions([0, 0, -90*np.pi/180, 0, 0])
            time.sleep(0.5)

            if (len(self.camera.detected_large_blocks) == 3) :
                print()
                print("get all large!!!")
                print("large:")
                print(self.camera.detected_large_blocks)
                print()
                self.camera.frame_captured = False
            
        # delay for camera ready in RAM to pass to state machine
        time.sleep(0.5)

        # sort block by color
        sorted_large_blocks = self.sort_blocks_by_color(self.camera.detected_large_blocks)
        # generate target positions
        large_target_x, large_target_y = 225, -25
        large_target_positions = self.e1_l1_target_position(len(sorted_large_blocks), large_target_x, large_target_y, "large")

        
        # stack large blocks
        grab_position = None
        drop_position = None
        for i, block in enumerate(sorted_large_blocks):
            grab_position = block["position"]
            drop_position = large_target_positions[i]

            print("-------------------------------")
            print("block color:", block["color"])
            print("grab postion:", grab_position)
            print("drop postion:", drop_position)
            print("block ori", block["orientation"])
            print("-------------------------------")

            self.rxarm.pick_and_place_event1(grab_position, drop_position, block["orientation"], block_size = "large")
        

        self.camera.frame_captured = True

        while (len(self.camera.detected_small_blocks) != 3):
            print("Error: Not all small blocks detected")
            print("small: ", len(self.camera.detected_small_blocks))

            for block in self.camera.detected_small_blocks:
                if block["depth"] > 35:
                    print("small block stacked")
                    print("stacked small color: ", block["color"])
                    self.unstack_blocks(block, "small")

            self.rxarm.set_positions([0, 0, -90*np.pi/180, 0, 0])
            time.sleep(0.5)

            if (len(self.camera.detected_small_blocks) == 3):
                print()
                print("get all small!!!")
                print("small:")
                print(self.camera.detected_small_blocks)
                print()
                self.camera.frame_captured = False

        sorted_small_blocks = self.sort_blocks_by_color(self.camera.detected_small_blocks)
        small_target_x, small_target_y = -200, -50
        small_target_positions = self.e1_l1_target_position(len(sorted_small_blocks), small_target_x, small_target_y, "small")

        grab_position = None
        drop_position = None
        for i, block in enumerate(sorted_small_blocks):
            grab_position = block["position"]
            drop_position = small_target_positions[i]

            print("-------------------------------")
            print("block color:", block["color"])
            print("grab postion:", grab_position)
            print("drop postion:", drop_position)
            print("block ori", block["orientation"])
            print("-------------------------------")

            self.rxarm.pick_and_place_event1(grab_position, drop_position, block["orientation"], block_size = "small")
            
        print("Event 1 - Level 2: Completed!")

        self.reset_grab_drop_position()
        # self.next_state = "initialize"
        self.next_state = "idle"
    
    def e1_l1_target_position(self, num, pos_x, pos_y, block_size):
        # for large blocks
        if block_size == "large":
            z_step = 36
            z_init = 0
        # for small blocks
        if block_size == "small":
            z_step = 25
            z_init = 0

        position = []
        
        for i in range(num):
            x = pos_x
            y = pos_y
            z = z_init + i * z_step
            position.append((x, y, z))
        return position

    ''' functions for line them up'''
    def sort_blocks_by_color(self, blocks):
        color_order = ["red2", "orange","red", "yellow", "green", "blue", "violet"]
        sorted_blocks = sorted(blocks, key=lambda block : color_order.index(block["color"]))
        return sorted_blocks

    def generate_target_positions(self, num_blocks, start_x, start_y, spacing, small_offset):
        positions = []
        for i in range(num_blocks):
            x = start_x + i * spacing
            y = start_y
            z = 50 - small_offset
            positions.append((x, y, z))
        return positions

    def unstack_for_lineup(self, stacked_block, drop_position):
        grab_position = stacked_block["position"]
        self.rxarm.pick_and_place_lineup_fast(grab_position, drop_position, 0, 0)

        
    def line_them_up(self):
        self.status_message = "line them up task start"

        self.rxarm.set_positions([0, 0, -90*np.pi/180, 0, 0])
        time.sleep(2)

        # start line up the large blocks
        self.camera.frame_captured = True

        drop_large_y = 285
        while (len(self.camera.detected_large_blocks) != 6):
            print("Error: Not all large blocks detected")
            print("large: ", len(self.camera.detected_large_blocks))
            print((self.camera.detected_large_blocks))

            for block in self.camera.detected_large_blocks:
                if block["depth"] > 50:
                    print("large block stacked")
                    print("stacked large color: ", block["color"])
                    
                    drop_position = [260 , drop_large_y, 40]

                    self.unstack_for_lineup(block, drop_position)

                    drop_large_y += 50

            self.rxarm.set_positions([0, 0, -90*np.pi/180, 0, 0])
            time.sleep(1)

            if (len(self.camera.detected_large_blocks) == 6) :
                print()
                print("get all large!!!")
                print("large:")
                print(self.camera.detected_large_blocks)
                print()
                self.camera.frame_captured = False
                    
        time.sleep(0.5) # wait a little bit for self.camera.detected_large_blocks get filled by camera.py

        # sort block by color
        sorted_large_blocks = self.sort_blocks_by_color(self.camera.detected_large_blocks)

        # generate target positions
        start_x, start_y = 125, 0
        target_positions = self.generate_target_positions(len(sorted_large_blocks), start_x, start_y, 50, 11)

        # move the block 
        for i, block in enumerate(sorted_large_blocks):
            grab_position = block["position"]
            drop_position = target_positions[i]

            print("block color:", block["color"])
            print("grab postion:", grab_position)
            print("drop postion:", drop_position)
            print("block ori", block["orientation"])

            # pick and place block
            self.rxarm.pick_and_place_lineup(grab_position, drop_position, block["orientation"], 0)


        # start line up the small blocks    
        self.camera.frame_captured = True

        drop_small_y = 1
        while (len(self.camera.detected_small_blocks) != 6):
            print("Error: Not all small blocks detected")
            print("small: ", len(self.camera.detected_small_blocks))

            for block in self.camera.detected_small_blocks:
                if block["depth"] > 35:
                    print("small block stacked")
                    print("stacked small color: ", block["color"])
                    drop_position = [300, drop_small_y, 10]

                    self.unstack_for_lineup(block, drop_position)

                    drop_small_y += 50

            self.rxarm.set_positions([0, 0, -90*np.pi/180, 0, 0])
            time.sleep(0.5)

            if (len(self.camera.detected_small_blocks) == 6):
                print()
                print("get all small!!!")
                print("small:")
                print(self.camera.detected_small_blocks)
                print()
                self.camera.frame_captured = False

        # sort block by color
        sorted_small_blocks = self.sort_blocks_by_color(self.camera.detected_small_blocks)

        # generate target positions
        start_x, start_y = -125, 0
        target_positions = self.generate_target_positions(len(sorted_small_blocks), start_x, start_y, -40, 15)

        # move the block 
        for i, block in enumerate(sorted_small_blocks):
            grab_position = block["position"]
            drop_position = target_positions[i]

            print("block color:", block["color"])
            print("grab postion:", grab_position)
            print("drop postion:", drop_position)
            print("block ori", block["orientation"])

            # pick and place block
            self.rxarm.pick_and_place_lineup(grab_position, drop_position, block["orientation"], 10)
        
        
        print("line them up task is completed")
        self.next_state = "initialize_rxarm"

    def to_the_sky(self):
        self.status_message = "Event 3: To the Sky!"
        self.current_state = "to_the_sky"
        
        base_angle_grab = -np.pi/2
        base_angle_drop = 0
        grab_pose = [250, -25, 50, np.pi/2, 0, 0]
        drop_position = []
        drop_pose_before = []
        drop_pose_after = []
        
        for i in range(20):
            x = 0
            y = 175
            z = 0 + i * 41
            # drop_position.append((x, y, z))
            drop_pose_before.append([x, y, z, np.pi/2, 0, 0])
            drop_pose_after.append([x, y, z, 0, 0, 0])
        

        step0_to_grab_pos = []
        step1_grab = self.rxarm.get_ik_joints(grab_pose, np.pi/2)
        # close gripper
        step2_raise = [base_angle_grab, 0, -90*np.pi/180, 0, 0]
        step3_turn_base_to_drop = [base_angle_drop, 0, -90*np.pi/180, 0, 0]
   
        step8_turn_base_to_grab = [base_angle_grab, 0, -90*np.pi/180, 0, 0]
        # to step0 again

        def move_to_position(pose):
            joint_angles = self.rxarm.get_ik_joints(pose, 90)
            if joint_angles is None:
                print(f"Error: IK failed for pose {pose}, aborting operation.")
                self.rxarm.gripper.release()
                self.reset_grab_drop_position()
                self.next_state = "idle"
                return False
            self.rxarm.set_positions(joint_angles)
            time.sleep(2)
            return True

        

        for i in range(3):
            if i < 7:
                drop_pose = drop_pose_before[i]
            else:
                drop_pose = drop_pose_after[i]

            # 8: turn base to grab
            self.rxarm.set_positions(step8_turn_base_to_grab)
            time.sleep(2)

            # 1: grab
            self.rxarm.set_positions(step1_grab)
            time.sleep(2)

            self.rxarm.gripper.grasp()
            time.sleep(2)

            # 2: raise
            self.rxarm.set_positions(step2_raise)
            time.sleep(2)

            # 3: turn base to drop position
            self.rxarm.set_positions(step3_turn_base_to_drop)
            time.sleep(2)

            # 4: to drop position
            # drop_pose[2] += 50
            # joint_angles = self.rxarm.get_ik_joints(drop_pose, np.pi/2)
            # if not move_to_position(drop_pose): return
            self.rxarm.set_positions(self.to_sky_joints_drop_pos[i])
            time.sleep(2)

            # 5: drop
            # drop_pose[2] -= 20
            # joint_angles = self.rxarm.get_ik_joints(drop_pose, np.pi/2)
            # if not move_to_position(drop_pose): return
            self.rxarm.set_positions(self.to_sky_joints_drop[i])
            time.sleep(2)

            self.rxarm.gripper.release()
            time.sleep(2)

            # 6: raise theta_4
            joint_angles = self.to_sky_joints_drop[i]
            joint_angles[3] = 0
            self.rxarm.set_positions(joint_angles)
            time.sleep(2)

            # 7: raise all
            step7_raise_all = [base_angle_drop, 0, -90*np.pi/180, 0, 0]
            self.rxarm.set_positions(step7_raise_all)
            time.sleep(2)


        self.next_state = "idle"


    def launch_ball(self):
        self.status_message = "State Launch Ball"
        self.current_state = "launch_all"

        get_ball = None
        x = y = z = theta = 0
        pick_pos =[]
        joint_angles = []
        drop_j1 = [1.15355361, -0.30372819,  0.46479619, -0.02300971,  0.02454369]
        drop_j2 = [1.15201962,  0.26998064,  0.46172822, -0.44332045, -0.04295146]

        goback_j1 = [1.11367011,  0.19021362,  0.39116511, -0.51695156,  0.03067962]
        goback_j2 = [1.07838857, -0.15953401,  0.14112623,  0.05982525,  0.01380583] 
        goback_j3 = [0.41877678, 0.02147573, 0.05062137, 0.03528156, 0.01533981]



        time.sleep(1)
        while len(self.camera.detected_ball) != 1:
            get_ball = self.camera.detected_ball

        for ball in self.camera.detected_ball:
            x, y, z = ball["position"]
            theta = ball["orientation"]
            pick_pos = [x, y, z + 50, np.pi/2, 0, 0]
        
        print("x y z theta", x , y, z, theta)

        joint_angles = self.rxarm.get_ik_joints(pick_pos, theta*np.pi/180)
        self.rxarm.set_positions(joint_angles)
        time.sleep(2)

        pick_pos[2] = 25
        joint_angles = self.rxarm.get_ik_joints(pick_pos, theta*np.pi/180)
        self.rxarm.set_positions(joint_angles)
        time.sleep(1)

        self.rxarm.gripper.grasp()
        time.sleep(1)

        self.rxarm.set_positions([0, 0, -90*np.pi/180, 0, 0])
        time.sleep(2)

        self.rxarm.set_positions(drop_j1)
        time.sleep(3)
        self.rxarm.set_positions(drop_j2)
        time.sleep(2)

        self.rxarm.gripper.release()
        time.sleep(1)

        self.rxarm.set_positions(goback_j1)
        time.sleep(1.5)
        self.rxarm.set_positions(goback_j2)
        time.sleep(1.5)
        self.rxarm.set_positions(goback_j3)
        time.sleep(1.5)
        self.rxarm.set_positions([0, 0, -90*np.pi/180, 0, 0])
        time.sleep(1)

        self.camera.detected_ball = []
        self.next_state = "idle"





    """ TODO """
    def detect(self):
        """!
        @brief      Detect the blocks
        """
        time.sleep(1)

    def initialize_rxarm(self):
        """!
        @brief      Initializes the rxarm.
        """
        self.current_state = "initialize_rxarm"
        self.status_message = "RXArm Initialized!"
        if not self.rxarm.initialize():
            print('Failed to initialize the rxarm')
            self.status_message = "State: Failed to initialize the rxarm!"
            time.sleep(5)
        self.next_state = "idle"

    def record_joint_positions(self):
        postion = self.rxarm.get_positions()
        self.recorded_joint_positions.append(postion)
        self.status_message = "joint position recorded"

        # self.recorded_joint_positions = np.degrees(self.recorded_joint_positions)
        
        print(self.recorded_joint_positions)
        time.sleep(2)

        self.next_state = "idle"

    def record_clear(self):
        self.recorded_joint_positions = []

        print(self.recorded_joint_positions)

        self.rxarm.test_ik(0)
        
        self.next_state = "idle"

    def capture_a_frame(self):
        self.camera.frame_captured = True
        # blocks = self.camera.large_block_for_test[:39]
        print("number large block for test", len(self.camera.large_block_for_test))
        print("large block for test", self.camera.large_block_for_test)

        self.next_state = "idle"

class StateMachineThread(QThread):
    """!
    @brief      Runs the state machine
    """
    updateStatusMessage = pyqtSignal(str)
    
    def __init__(self, state_machine, parent=None):
        """!
        @brief      Constructs a new instance.

        @param      state_machine  The state machine
        @param      parent         The parent
        """
        QThread.__init__(self, parent=parent)
        self.sm=state_machine

    def run(self):
        """!
        @brief      Update the state machine at a set rate
        """
        while True:
            self.sm.run()
            self.updateStatusMessage.emit(self.sm.status_message)
            time.sleep(0.05)