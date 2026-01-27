from torch_fidelity import calculate_metrics
from PIL import Image
import os

def resize_images(input_dir, output_dir, size=(256, 256)):
    os.makedirs(output_dir, exist_ok=True)
    for fname in os.listdir(input_dir):
        if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
            path = os.path.join(input_dir, fname)
            try:
                img = Image.open(path).convert("RGB")
                img = img.resize(size, Image.BILINEAR)
                img.save(os.path.join(output_dir, fname))
            except Exception as e:
                print(f"Error processing {fname}: {e}")

# if image resolution is different, please resize image
# resize_images("input_dir", "output_dir")

metrics = calculate_metrics(
    input1='real_images_path',  # real images path
    input2='generated_images_path',  # generated images path
    cuda=True,
    isc=False,
    fid=True,
    kid=False,
    resize=True,
)
print("FID:", metrics['frechet_inception_distance'])
