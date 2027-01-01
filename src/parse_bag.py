import rosbag2_py
import yaml
import matplotlib.pyplot as plt
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

direct = "../media/teach_and_repeat"
topic_name = "/rx200/joint_states"
reader = rosbag2_py.SequentialReader()

storage_opt = rosbag2_py.StorageOptions(uri=direct, storage_id="sqlite3")
conv_opt = rosbag2_py.ConverterOptions("cdr", "cdr")

reader.open(storage_opt, conv_opt)
topics_type = {topic_name: topic.type for topic in reader.get_all_topics_and_types()}

time_stamps = []
base = []
shoulder = []
elbow = []
wrist_angle = []
wrist_rotate = []
gripper = []
left_finger = []
right_finger = []

while reader.has_next():
    topic, data, timestamp = reader.read_next()
    msg_type = get_message(topics_type[topic])
    msg = deserialize_message(data, msg_type)
    time_stamps.append(timestamp)
    base.append(msg.position[0])
    shoulder.append(msg.position[1])
    elbow.append(msg.position[2])
    wrist_angle.append(msg.position[3])
    wrist_rotate.append(msg.position[4])
    gripper.append(msg.position[5])
    left_finger.append(msg.position[6])
    right_finger.append(msg.position[7])

plt.figure()
plt.ylim(-2, 3.5)
# plt.xlim(45.5, 51)
plt.plot(time_stamps, base, label = "Base")
plt.plot(time_stamps, shoulder, label = "Shoulder")
plt.plot(time_stamps, elbow, label = "Elbow")
plt.plot(time_stamps, wrist_angle, label = "Wrist Angle")
plt.plot(time_stamps, wrist_rotate, label= "Wrist Rotate")
plt.plot(time_stamps, gripper, label = "Gripper")
# plt.plot(time_stamps, left_finger , label = "Left Finger")
# plt.plot(time_stamps, right_finger, label = "Right Finger")
plt.xlabel("Time")
plt.ylabel("Joint Angle")
plt.legend(loc = 'upper left')
plt.grid()
# plt.title("Joint Angles")
plt.show()
