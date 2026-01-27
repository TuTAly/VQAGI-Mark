import sys
import torch
import os
import argparse
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import gc
import json
import traceback
from PIL import Image
import torchvision.transforms as T
import numpy as np

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)
from tokenizer.tokenizer_image.vq_model import VQ_models
from generation import HierarchicalCodebook


def load_image_to_tensor(image_path, target_device='cpu'):
    pil_image = Image.open(image_path).convert('RGB')
    img_np_uint8 = np.array(pil_image)
    img_np_float01 = img_np_uint8.astype(np.float32) / 255.0
    img_np_float_neg1_pos1 = 2.0 * img_np_float01 - 1.0
    tensor_hwc = torch.from_numpy(img_np_float_neg1_pos1)
    tensor_chw = tensor_hwc.permute(2, 0, 1)
    tensor_nchw = tensor_chw.unsqueeze(0)
    reconstructed_tensor = tensor_nchw.to(target_device).float()
    return reconstructed_tensor


def Match_Up(tensor1, tensor2):
    assert tensor1.shape == tensor2.shape, "Shapes must match for comparison"
    match_mask = tensor1 == tensor2  # shape: same, bool tensor
    num_match = match_mask.sum().item()
    num_total = match_mask.numel()
    num_diff = num_total - num_match
    match_ratio = num_match / num_total
    return match_mask, match_ratio


def Match_Up_Patch(tensor1, tensor2, patch_size=16):
    assert tensor1.shape == tensor2.shape, "Shapes must match for comparison"
    assert tensor1.dim() == 1, "Input must be 1D (e.g., shape [L])"

    L = tensor1.shape[0]
    assert L % patch_size == 0, "Length must be divisible by 4"
    L_patch = L // patch_size

    def vote(t):
        t_reshaped = t.view(patch_size, L_patch)  # [4, L_patch]
        vote_result = (t_reshaped.sum(dim=0) > (patch_size // 2)).long()  # [L_patch]
        voted = vote_result.repeat(patch_size)  # [L]
        return voted

    voted1 = vote(tensor1)
    voted2 = vote(tensor2)

    match_mask = voted1 == voted2
    match_ratio = match_mask.sum().item() / match_mask.numel()

    return match_mask, match_ratio


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Text-to-Image AR Generation with Pairing-based Codebook Replacement")

    parser.add_argument("--vq-ckpt", type=str, default="path/vq_ds16_c2i.pt", help="Path to VQ model checkpoint")
    parser.add_argument("--mapping-save-path", type=str,
                        default="codebook_mwpm/codebook_index_mapping_knn10_mwpm_c2i.json",
                        help="Path to save/load the index mapping JSON file")
    parser.add_argument("--pairs-save-path", type=str, default="codebook_mwpm/codebook_pairs_knn10_mwpm_c2i.json",
                        help="Path to save/load the codebook pair list JSON file")
    parser.add_argument("--vq-model", type=str, choices=list(VQ_models.keys()) if VQ_models else ["VQ-16"],
                        default="VQ-16", help="VQ model architecture")
    parser.add_argument("--codebook-size", type=int, default=16384, help="Codebook size for VQ")
    parser.add_argument("--codebook-embed-dim", type=int, default=8, help="Codebook embedding dimension for VQ")
    parser.add_argument("--precision", type=str, default='bf16', choices=["none", "fp16", "bf16"],
                        help="Computation precision (none means fp32)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for reproducibility")
    parser.add_argument("--replacement-ratio", type=float, default=1.0,
                        help="Ratio of red-listed tokens to be replaced (0.0-1.0)")
    parser.add_argument("--load-mapping", action='store_true',
                        help="Attempt to load index mapping from file instead of recomputing")
    parser.add_argument("--load-pairs", action='store_true',
                        help="Attempt to load codebook pair list from file instead of recomputing")
    parser.add_argument("--index-encoder", type=str, default='path/Index_encoder_256_c2i.pt')
    # parser.add_argument("--index-encoder",type=str, default=None)
    # parser.add_argument("--index-encoder", type=str, default='Index_encoder/test/encoder_finetuned_target_zq_epoch_287.pt')
    parser.add_argument("--image-directory", type=str, default='path/Gen_Image_Test/Image_256')

    args, _ = parser.parse_known_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_grad_enabled(False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
        print("Warning: BF16 precision was requested, but is not supported on this GPU. Falling back to FP32.")
        args.precision = "none"

    hc = None
    codebook_weights = None

    try:
        print("Loading VQ model...")
        vq_model_class = VQ_models.get(args.vq_model)
        vq_model = vq_model_class(
            codebook_size=args.codebook_size,
            codebook_embed_dim=args.codebook_embed_dim).to(device)

        should_load_vq_weights = not (args.load_pairs and args.load_mapping and
                                      os.path.exists(args.pairs_save_path) and
                                      os.path.exists(args.mapping_save_path))

        checkpoint = torch.load(args.vq_ckpt, map_location="cpu")
        vq_model.load_state_dict(checkpoint["model"] if "model" in checkpoint else checkpoint["ema"])

        if args.index_encoder != None:
            # finetuned_checkpoint = torch.load(args.index_encoder, map_location="cpu")
            finetuned_checkpoint = torch.load(args.index_encoder, map_location="cpu", weights_only=False)
            encoder_state_dict = finetuned_checkpoint['encoder_state_dict']
            missing_keys, unexpected_keys = vq_model.encoder.load_state_dict(encoder_state_dict, strict=False)

        codebook_weights = vq_model.quantize.embedding.weight.data.cpu().numpy().astype(np.float32)
        print(f"Codebook weights extracted (shape: {codebook_weights.shape})")

        hc = HierarchicalCodebook(
            codebook_vectors=codebook_weights,
            replacement_ratio=args.replacement_ratio,
            mapping_save_path=args.mapping_save_path,
            pairs_save_path=args.pairs_save_path,
            load_mapping=True,
            load_pairs=True
        )

    except FileNotFoundError as e:
        print(f"Error: A required file was not found. {e}")
        sys.exit(1)
    except KeyError as e:
        print(f"Error: Missing an expected key in the checkpoint file. {e}")
        sys.exit(1)
    except Exception as e:
        print(f"An unexpected error occurred during initialization:")
        traceback.print_exc()
        sys.exit(1)

    if hc:
        print("\nHierarchicalCodebook ready.")
    else:
        print("\nError: HierarchicalCodebook failed to initialize.")
        sys.exit(1)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    all_ratios = []
    processed_image_count = 0
    image_directory = args.image_directory
    all_files = [f for f in os.listdir(image_directory) if os.path.isfile(os.path.join(image_directory, f))]
    image_files = [f for f in all_files if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif'))]

    for filename in image_files:
        image_path = os.path.join(image_directory, filename)

        pt_filename = os.path.splitext(filename)[0] + '.pt'
        pt_path = os.path.join(image_directory, pt_filename)

        x_input = load_image_to_tensor(image_path, target_device=device)

        with torch.no_grad():
            latent_orig, _, [_, _, indices_orig] = vq_model.encode(x_input)  # shape: [1, H, W]
            indices_flat = indices_orig.flatten()

            # 构建红绿标签：1 表示 green，0 表示 red
            color_mask_flat = torch.tensor(
                [1 if i.item() in hc.green_list else 0 for i in indices_flat],
                dtype=torch.long,
                device=device
            )

            # 恢复与 indices_orig 相同的形状
            token_color_mask = color_mask_flat.view_as(indices_orig)  # shape: [1, H, W]

            loaded_mask = torch.load(pt_path, map_location=device).view_as(indices_orig)
            _, ra = Match_Up_Patch(token_color_mask, loaded_mask)
            # print(ra)

            # 可选：计算比例
            total_indices = token_color_mask.numel()
            green = token_color_mask.sum().item()
            red = total_indices - green

            if total_indices > 0:
                current_ratio = green / total_indices
                # all_ratios.append(current_ratio)
                all_ratios.append(ra)
                processed_image_count += 1
            else:
                print(f"Warning: No indices found for image {filename}. Skipping.")

    if processed_image_count > 0:
        average_ratio = sum(all_ratios) / processed_image_count
        print("\n--- Results ---")
        print(f"Processed {processed_image_count} images.")
        print(f"Average bit accuracy: {average_ratio:.8f}")
    else:
        print("\nNo images were successfully processed.")
