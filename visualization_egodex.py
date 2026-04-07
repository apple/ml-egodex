import sys
import pathlib
import time
import numpy as np
import tyro
import rerun as rr

from simple_dataset import SimpleDataset
from utils.data_utils import convert_to_camera_frame
from utils.skeleton_tfs import RIGHT_FINGERS, LEFT_FINGERS

QUERY_TFS = RIGHT_FINGERS + ['rightHand', 'rightForearm'] + LEFT_FINGERS + ['leftHand', 'leftForearm']

T_robot_avp = np.array([[0, 0, -1, 0], # rot z -90° and rot y -90° fixed axis: Roty(-90d)*Rotz(-90d)
                        [-1, 0, 0, 0],
                        [0, 1, 0, 0],
                        [0, 0, 0, 1]])

def log_transform_axes(name: str, transform: np.ndarray, scale: float = 0.03) -> None:
    """在 rerun 中记录一个 4x4 变换矩阵的三个坐标轴（红 X, 绿 Y, 蓝 Z）"""
    origin = transform[:3, 3]
    x_dir = transform[:3, 0]
    y_dir = transform[:3, 1]
    z_dir = transform[:3, 2]

    x_end = origin + scale * x_dir
    y_end = origin + scale * y_dir
    z_end = origin + scale * z_dir

    rr.log(
        f"{name}/axis_x",
        rr.LineStrips3D(np.array([[origin, x_end]]), colors=np.array([[255, 0, 0]])),
    )
    rr.log(
        f"{name}/axis_y",
        rr.LineStrips3D(np.array([[origin, y_end]]), colors=np.array([[0, 255, 0]])),
    )
    rr.log(
        f"{name}/axis_z",
        rr.LineStrips3D(np.array([[origin, z_end]]), colors=np.array([[0, 0, 255]])),
    )

def visualize_dataset(
    data_dir: str,
    num_episodes: int = 1,
    frame_skip: int = 1,
    fps: float = 15.0,
) -> None:
    """
    可视化 SimpleDataset 中的数据

    Args:
        data_dir: 数据集根目录
        num_episodes: 要可视化的 episode 数量（从第 0 个开始）
        frame_skip: 每隔多少帧显示一帧（加速预览）
        fps: 重放帧率（每秒帧数）
    """
    # 加载数据集
    dataset = SimpleDataset(data_dir, query_tfs=QUERY_TFS)
    if num_episodes > len(dataset.cumulative_len):
        num_episodes = len(dataset.cumulative_len)
    total_transitions = dataset.cumulative_len[num_episodes - 1]

    # 初始化 rerun，打开独立窗口
    rr.init("Egodex Hand Visualization", spawn=True)

    # 为了保持视觉稳定，可以记录一个固定的世界坐标系
    world_origin = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
            ])

    frame_duration = 1.0 / fps

    for i in range(0, total_transitions, frame_skip):
        tfs_temp, cam_ext, cam_int, cam_img, _, _ = dataset[i]

        tfs_cam = T_robot_avp @ tfs_temp # 从y up 转换到 z up的机器人坐标系

        log_transform_axes("world", world_origin, scale=0.1)

        # 将关节变换转换到相机坐标系（这样相机固定，手部运动更直观）
        # tfs_cam = convert_to_camera_frame(tfs, cam_ext)
        
        # 清除上一帧的内容（可选，避免堆积）
        # rr.set_time_sequence("frame", i)  # 使用时间轴，rerun 会自动保留历史，但也可手动清除
        # 更简单：为每一帧使用不同的时间点，rerun 会自动插值或保留所有帧，但为了清晰，我们记录到相同的时间序列中
        rr.set_time_sequence("frame", i)

        # 可视化左右手的每个关节
        # 使用 query_tfs 列表中的名称来索引 tfs_cam
        for name, mat in zip(QUERY_TFS, tfs_cam):
            # 区分左右手，使用不同的前缀
            if name.startswith("right"):
                prefix = "right_hand"
            elif name.startswith("left"):
                prefix = "left_hand"
            else:
                continue  # 不应该发生，因为 query_tfs 都是 left/right 开头

            # 记录关节坐标系
            log_transform_axes(f"{prefix}/{name}", mat, scale=0.02)

        # 可选：记录相机位置（相机外参的逆变换得到相机在世界中的位置）
        # cam_in_world = np.linalg.inv(cam_ext)
        # log_transform_axes("camera", cam_in_world, scale=0.1)

        # 控制播放速度
        time.sleep(frame_duration)

    print("可视化结束。")
    rr.save("egodex_visualization.rrd")  # 保存数据供以后查看

def main(
    data_dir: str,
    num_episodes: int = 1,
    frame_skip: int = 1,
    fps: float = 15.0,
) -> None:
    visualize_dataset(data_dir, num_episodes, frame_skip, fps)

if __name__ == "__main__":
    tyro.cli(main)