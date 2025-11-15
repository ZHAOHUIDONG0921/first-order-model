import os
from skimage import io, img_as_float32
from skimage.color import gray2rgb
from sklearn.model_selection import train_test_split
from imageio import mimread

import numpy as np
from torch.utils.data import Dataset
import pandas as pd
from augmentation import AllAugmentationTransform
import glob

import cv2
import numpy as np

def read_video(path, frame_shape):
    """
    Read a video file and resize all frames while maintaining aspect ratio.
    Fill in black background to match the target shape.
    """
    video = cv2.VideoCapture(path)
    frames = []
    
    while video.isOpened():
        ret, frame = video.read()
        if not ret:
            break
        
        # Get the original dimensions
        h, w, _ = frame.shape
        
        # Calculate the scale to resize the image
        scale = min(frame_shape[0] / h, frame_shape[1] / w)
        new_h = int(h * scale)
        new_w = int(w * scale)
        
        # Resize the frame while maintaining the aspect ratio
        frame_resized = cv2.resize(frame, (new_w, new_h))
        
        # Create a black image to place the resized frame
        frame_padded = np.zeros((frame_shape[0], frame_shape[1], 3), dtype=np.uint8)
        
        # Calculate the position to center the resized image on the black background
        y_offset = (frame_shape[0] - new_h) // 2
        x_offset = (frame_shape[1] - new_w) // 2
        
        # Place the resized frame in the center of the black background
        frame_padded[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = frame_resized
        
        frames.append(frame_padded)
    
    video.release()
    
    # Convert list of frames to a numpy array
    video_array = np.array(frames)
    
    return video_array

class FramesDataset(Dataset):
    """
    Dataset of videos, each video can be represented as:
      - an image of concatenated frames
      - '.mp4' or '.gif'
      - folder with all frames
    """

    def __init__(self, root_dir, frame_shape=(256, 256, 3), id_sampling=False, is_train=True,
                 random_seed=0, pairs_list=None, augmentation_params=None):
        self.root_dir = root_dir
        self.videos = os.listdir(root_dir)
        self.frame_shape = tuple(frame_shape)
        self.pairs_list = pairs_list
        self.id_sampling = id_sampling
        if os.path.exists(os.path.join(root_dir, 'train')):
            assert os.path.exists(os.path.join(root_dir, 'test'))
            print("Use predefined train-test split.")
            if id_sampling:
                train_videos = {os.path.basename(video).split('#')[0] for video in
                                os.listdir(os.path.join(root_dir, 'train'))}
                train_videos = list(train_videos)
            else:
                train_videos = os.listdir(os.path.join(root_dir, 'train'))
            test_videos = os.listdir(os.path.join(root_dir, 'test'))
            self.root_dir = os.path.join(self.root_dir, 'train' if is_train else 'test')
        else:
            print("Use random train-test split.")
            train_videos, test_videos = train_test_split(self.videos, random_state=random_seed, test_size=0.2)

        if is_train:
            self.videos = train_videos
        else:
            self.videos = test_videos

        self.is_train = is_train

        if self.is_train:
            self.transform = AllAugmentationTransform(**augmentation_params)
        else:
            self.transform = None

    def __len__(self):
        return len(self.videos)
        
    def __getitem__(self, idx):
        # 判断是否为训练集并启用 id_sampling
        if self.is_train and self.id_sampling:
            name = self.videos[idx]
            candidates = glob.glob(os.path.join(self.root_dir, name + '*.mp4'))
            print(f"正在加载视频文件：{candidates}")  # 打印加载的视频路径
            if len(candidates) == 0:
                raise ValueError(f"No video files found for name {name} in {self.root_dir}")
            path = np.random.choice(candidates)  # 随机选择一个视频文件路径
        else:
            name = self.videos[idx]
            path = os.path.join(self.root_dir, name)  # 拼接路径


        # 确保加载的是视频文件
        if path.endswith('.mp4'):
            video_array = read_video(path, frame_shape=self.frame_shape)  # 使用 read_video 读取视频
        else:
            raise ValueError(f"加载的文件不是视频：{path}")

        # 如果有数据增强操作，应用它
        if self.transform is not None:
            video_array = self.transform(video_array)

        # 准备输出数据
        out = {}
        if self.is_train:
            source = np.array(video_array[0], dtype='float32')  # 源图像
            driving = np.array(video_array[1], dtype='float32')  # 驱动图像

            out['driving'] = driving.transpose((2, 0, 1))  # 转换为正确的格式
            out['source'] = source.transpose((2, 0, 1))  # 转换为正确的格式
        else:
            video = np.array(video_array, dtype='float32')  # 处理整个视频
            out['video'] = video.transpose((3, 0, 1, 2))  # 转换为正确的格式

        out['name'] = os.path.basename(path)  # 保存文件名

        return out

class DatasetRepeater(Dataset):
    """
    Pass several times over the same dataset for better i/o performance
    """

    def __init__(self, dataset, num_repeats=100):
        self.dataset = dataset
        self.num_repeats = num_repeats

    def __len__(self):
        return self.num_repeats * self.dataset.__len__()

    def __getitem__(self, idx):
        return self.dataset[idx % self.dataset.__len__()]


class PairedDataset(Dataset):
    """
    Dataset of pairs for animation.
    """

    def __init__(self, initial_dataset, number_of_pairs, seed=0):
        self.initial_dataset = initial_dataset
        pairs_list = self.initial_dataset.pairs_list

        np.random.seed(seed)

        if pairs_list is None:
            max_idx = min(number_of_pairs, len(initial_dataset))
            nx, ny = max_idx, max_idx
            xy = np.mgrid[:nx, :ny].reshape(2, -1).T
            number_of_pairs = min(xy.shape[0], number_of_pairs)
            self.pairs = xy.take(np.random.choice(xy.shape[0], number_of_pairs, replace=False), axis=0)
        else:
            videos = self.initial_dataset.videos
            name_to_index = {name: index for index, name in enumerate(videos)}
            pairs = pd.read_csv(pairs_list)
            
            # ✅ 修复：提取 CSV 中的文件名（去掉路径前缀）
            pairs['source_name'] = pairs['source'].str.split('/').str[-1].str.split('\\').str[-1]
            pairs['driving_name'] = pairs['driving'].str.split('/').str[-1].str.split('\\').str[-1]
            
            # 用提取出的文件名进行过滤
            pairs = pairs[np.logical_and(
                pairs['source_name'].isin(videos), 
                pairs['driving_name'].isin(videos)
            )]

            number_of_pairs = min(pairs.shape[0], number_of_pairs)
            self.pairs = []
            self.start_frames = []
            for ind in range(number_of_pairs):
                # ✅ 使用提取出的文件名而不是完整路径
                self.pairs.append(
                    (name_to_index[pairs['driving_name'].iloc[ind]], 
                     name_to_index[pairs['source_name'].iloc[ind]]))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        pair = self.pairs[idx]
        first = self.initial_dataset[pair[0]]
        second = self.initial_dataset[pair[1]]
        first = {'driving_' + key: value for key, value in first.items()}
        second = {'source_' + key: value for key, value in second.items()}

        return {**first, **second}
