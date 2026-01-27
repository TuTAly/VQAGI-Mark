import os
import shutil

def copy_pt_files(source_folder, target_folder):
    os.makedirs(target_folder, exist_ok=True)

    for filename in os.listdir(source_folder):
        if filename.endswith(".pt"):
            source_path = os.path.join(source_folder, filename)
            target_path = os.path.join(target_folder, filename)
            shutil.copy(source_path, target_path)
            print(f"Copied: {filename} -> {target_folder}")

# 示例用法
if __name__ == "__main__":
    src_dir = "viking/detection/bm3d"   # 替换为你的源文件夹路径
    dst_dir = "viking/detection/different_attacks/jpeg_attacker_90"   # 替换为目标文件夹路径
    copy_pt_files(src_dir, dst_dir)
