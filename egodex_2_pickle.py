'''
For licensing see accompanying LICENSE.txt file.
Copyright (C) 2025 Apple Inc. All Rights Reserved.

Script for reprojecting 3D skeletal annotations into the 2D video. 
Note that there may be some perspective error in the reprojection.
'''
import argparse
import pickle
import tqdm
from pathlib import Path
import numpy as np

from simple_dataset import SimpleDataset
from utils.skeleton_tfs import RIGHT_FINGERS, RIGHT_INDEX, RIGHT_THUMB, RIGHT_RING, RIGHT_MIDDLE, RIGHT_LITTLE
from utils.skeleton_tfs import LEFT_FINGERS, LEFT_INDEX, LEFT_THUMB, LEFT_RING, LEFT_MIDDLE, LEFT_LITTLE
from utils.draw_utils import draw_line_sequence, imgs_to_mp4, map_fingers_to_colors
from utils.data_utils import convert_to_camera_frame

QUERY_TFS = RIGHT_FINGERS + ['rightHand', 'rightForearm'] + LEFT_FINGERS + ['leftHand', 'leftForearm']

def main(args):
    # use simple pytorch dataset to load the data
    dataset = SimpleDataset(args.data_dir, query_tfs=QUERY_TFS)
    tf2idx = {k: i for i, k in enumerate(QUERY_TFS)}
    num_transitions = dataset.cumulative_len[int(args.num_episodes) - 1]

    def get_finger_pts(finger_tf_names, tfs_in_cam, right=True):
        hand_name = 'rightHand'
        if not right:
            hand_name = 'leftHand'
        
        finger_points = [tfs_in_cam[tf2idx[hand_name], :3, -1]] # grab 3D position from SE(3) pose
        for tfname in finger_tf_names:
            finger_points.append(tfs_in_cam[tf2idx[tfname], :3, -1])

        return finger_points
    
    right_dict = {'index': RIGHT_INDEX, 'thumb': RIGHT_THUMB, 'middle': RIGHT_MIDDLE, 'ring': RIGHT_RING, 'little': RIGHT_LITTLE}
    left_dict = {'index': LEFT_INDEX, 'thumb': LEFT_THUMB, 'middle': LEFT_MIDDLE, 'ring': LEFT_RING, 'little': LEFT_LITTLE}

    def draw_hand(hand_dict, tfs_in_cam, cam_img, cam_int, right=True):
        # draw fingers
        for finger in ['little', 'ring', 'middle', 'index', 'thumb']: # roughly stack lines so closer fingers are drawn on top
            points = get_finger_pts(hand_dict[finger], tfs_in_cam, right)
            draw_line_sequence(points, cam_img, cam_int,
                           color=map_fingers_to_colors([finger])[0].tolist())
        
        # draw forearm
        if right:
            forearm_points = [tfs_in_cam[tf2idx['rightForearm'], :3, -1]]
            forearm_points.append(tfs_in_cam[tf2idx['rightHand'], :3, -1])
        else:
            forearm_points = [tfs_in_cam[tf2idx['leftForearm'], :3, -1]]
            forearm_points.append(tfs_in_cam[tf2idx['leftHand'], :3, -1])
        draw_line_sequence(forearm_points, cam_img, cam_int,
                           color=map_fingers_to_colors(['middle'])[0].tolist())
        
    out_imgs = []
    collected_data = []  # 存储所有帧的核心数据

    # 逐帧提取数据（带进度条）
    with tqdm.tqdm(total=num_transitions) as pbar:
        for i in range(num_transitions):
            # 核心：提取 dataset[i] 所有信息
            tfs, cam_ext, cam_int, cam_img, _, _ = dataset[i]
            
            # 转换数据格式（张量转numpy，方便pickle保存）
            frame_data = {
                "frame_idx": i,
                "tfs": tfs.detach().cpu().numpy(),       # 3D关节变换矩阵
                "cam_ext": cam_ext.detach().cpu().numpy(), # 相机外参
                "cam_int": cam_int.detach().cpu().numpy(), # 相机内参
                "cam_img": cam_img.detach().cpu().numpy()  # 原始图像张量 (C, H, W)
            }
            collected_data.append(frame_data)

            # ===================== 原视频生成逻辑 =====================
            cam_img_np = cam_img.detach().cpu().numpy().transpose(1, 2, 0) # C x H x W -> H x W x C
            tfs_in_cam = convert_to_camera_frame(tfs, cam_ext)
            draw_hand(right_dict, tfs_in_cam, cam_img_np, cam_int, right=True)
            draw_hand(left_dict, tfs_in_cam, cam_img_np, cam_int, right=False)
            out_imgs.append(cam_img_np)

            pbar.update(1)

    # ===================== 1. 保存视频（原功能） =====================
    imgs_to_mp4(out_imgs, args.output_mp4)
    print('Done. Video saved to: {}'.format(args.output_mp4))

    # ===================== 2. Pickle 压缩保存数据（新增功能） =====================
    # 元数据：说明数据结构、顺序、含义
    meta_data = {
        "dataset_dir": args.data_dir,                # 数据集路径
        "num_episodes": int(args.num_episodes),      # 可视化的episode数
        "total_frames": num_transitions,             # 总帧数
        "query_tfs": QUERY_TFS,                      # 查询的关节名称列表
        "data_fields_order": [                        # 每帧数据的字段顺序/含义
            "frame_idx: 帧索引",
            "tfs: 3D关节变换矩阵 (SE3)",
            "cam_ext: 相机外参矩阵",
            "cam_int: 相机内参矩阵",
            "cam_img: 原始图像张量 (C, H, W)"
        ],
        "description": "EgoDex数据集逐帧标注数据（3D骨架+相机参数+图像）"
    }

    # 保存pickle文件（自动创建目录）
    pickle_path = Path(args.output_pkl)
    pickle_path.parent.mkdir(parents=True, exist_ok=True)
    with pickle_path.open("wb") as f:
        pickle.dump(
            {
                "data": collected_data,   # 所有帧的核心数据
                "meta_data": meta_data    # 元数据说明
            },
            f
        )
    print(f'Done. Pickle data saved to: {pickle_path}')

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', help='path to data directory', required=True)
    parser.add_argument('--num_episodes', help='number of episodes to visualize', default=1)
    parser.add_argument('--output_mp4', help='where to save the output video', default='output.mp4')
    parser.add_argument('--output_pkl', help='where to save the pickle data', default='egodex_data.pkl')  # 新增pickle保存路径
    args = parser.parse_args()

    try:
        main(args)
    except ValueError as exp:
        print("Error:", exp)
