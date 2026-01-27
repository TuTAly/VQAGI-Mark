import os
from PIL import Image
import argparse
from attack_val import image_distortion

def is_image_file(filename):
    return filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif'))

def apply_attacks(input_folder, output_folder, attack_type='jpeg', seed=123, jpeg_quality=70):
    os.makedirs(output_folder, exist_ok=True)
    image_files = [f for f in os.listdir(input_folder) if is_image_file(f)]

    for idx, filename in enumerate(image_files):
        image_path = os.path.join(input_folder, filename)
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"Failed to open {filename}: {e}")
            continue

        # random seed setting
        current_seed = seed + idx
        attacked_image = image_distortion(
            img_pil=image,
            seed=current_seed,
            attack=attack_type,
        )

        # 保持原扩展名保存
        name, ext = os.path.splitext(filename)
        save_path = os.path.join(output_folder, f"{name}{ext}")
        attacked_image.save(save_path)
        print(f"Saved attacked image to {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=str, default="path/Gen_Image_Test/Image_256")
    parser.add_argument("--output-dir", type=str, default="path/to/output_images")
    parser.add_argument("--attack-type", type=str, default='random_erase',
                        choices=['jpeg', 'cropping', 'blurring', 'noise', 'color_jitter', 'random_erase', 'none'])
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    apply_attacks(
        input_folder=args.input_dir,
        output_folder=args.output_dir,
        attack_type=args.attack_type,
        seed=args.seed,
    )
