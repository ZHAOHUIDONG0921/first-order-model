import os
import csv

# 文件路径
target_images_dir = "data/target_images"  # 源图像文件夹路径
video_dir = "data/mydata/mp4"  # 视频文件夹路径
output_file = "data/pairs_list.csv"  # 输出的csv文件路径

# 获取 target_images 目录中的文件
target_images = sorted(os.listdir(target_images_dir))  # 按照字母顺序排列文件
# 获取 video_dir 目录中的视频文件
videos = sorted(os.listdir(video_dir))  # 按照字母顺序排列文件

# 准备生成的pairs列表
pairs = []

# 遍历target_images和videos进行配对
for target_image in target_images:
    for video in videos:
        target_image_path = os.path.join(target_images_dir, target_image)
        video_path = os.path.join(video_dir, video)
        pairs.append([target_image_path, video_path])

# 写入到 csv 文件
with open(output_file, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerows(pairs)

# 输出文件生成完成信息
print(f"生成的pairs_list.csv文件已保存至 {output_file}")
