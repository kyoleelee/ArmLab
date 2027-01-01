# ArmLab

A five-axis Interbotix RX200 arm uses an overhead Intel RealSense L515 to find colored blocks, pick them up, and build towers. We built the system for [ROB 550: Robotic Systems Laboratory](https://rob550-docs.github.io/docs/armlab/) at the University of Michigan.

| Separate stacks for large and small blocks | Building a single tall tower |
| :---: | :---: |
| ![RX200 stacking blocks by size](armlab-stacking-video_fast.gif) | ![RX200 placing blocks on a tall tower](unnamed.gif) |

[Read the full project report (PDF)](ROB_550_Armlab_Report.pdf) · Group 5 (PM) · Yung-Ching Sun, Rui Li, Sarah Adams

## From camera pixels to a grasp

1. **Calibrate the workspace.** AprilTags mark known points on the table. The control station uses them to align the camera view with the robot's coordinate system.
2. **Locate the blocks.** [Camera processing](src/camera.py) combines depth measurements with OpenCV contours and color information to estimate each block's position, size, orientation, and color.
3. **Plan the motion.** [Kinematics](src/kinematics.py) converts a desired gripper pose into joint angles. The [state machine](src/state_machine.py) sequences the approach, grasp, lift, transfer, and release through the [arm interface](src/rxarm.py).
4. **Choose the next placement.** The task determines whether a block goes onto a size-specific stack, into a rainbow-colored row, or onto a single tower.

The [control station](src/control_station.py) also supports manual joint control, teach-and-repeat playback, and click-to-grab and drop. The [recorded joint data and plots](media/) show how the arm moved during playback.

## Results and limitations

In practice, a small block sitting on a large one could hide the lower block and confuse color classification. The team also measured a base alignment error and applied a 5° correction to the first joint. Check that offset before using a different arm.

The tall-tower GIF shows a practice run. The team did not attempt that event in competition. The report covers the competition results, calibration measurements, and a separate basketball launcher experiment.

## Run on the lab hardware

Follow the [installation guide](install_scripts/README.md) to set up ROS 2, Interbotix, RealSense, and AprilTag detection. The launch scripts use GNOME Terminal and relative paths. Run each command from the repository root in a separate terminal.

**Terminal 1** starts the camera, tag detector, and RX200 driver.

```bash
cd launch
bash launch_armlab.sh
```

**Terminal 2** opens the control station after the drivers start.

```bash
cd launch
bash launch_control_station.sh
```

Initialize the arm and calibrate the camera before trying a pick-and-place task. Return the arm to its sleep position before stopping the driver. See the [launch guide](launch/README.md) for individual node commands and shutdown instructions.
