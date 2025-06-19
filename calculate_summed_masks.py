import glob
import tifffile
import numpy as np
import argparse
from PIL import Image

def return_mask(tiles_folder_path):
    chip_file_paths = glob.glob(f'{tiles_folder_path}/*.tif')
    chips = [tifffile.imread(cp) for cp in chip_file_paths]

    # Filter out whole black images
    chips = [chip for chip in chips if not np.all(chip == 0)]

    if not chips:
        print("No non-black images found.")
        return None

    common_mask = np.zeros_like(chips[0][:, :, 0], dtype=np.uint8)

    # Initialize an empty mask with the same shape as the chips
    for chip in chips:
        # Assuming black pixels represent the masks
        mask = (chip[:, :, 2] == 0)  # Adjust the condition based on your actual chip representation
        common_mask |= mask

    print(common_mask.min(), common_mask.max())
    return common_mask

def main(tiles_folder_path, output_path):
    common_mask = return_mask(tiles_folder_path)
    if common_mask is not None:
        common_mask = common_mask.astype(int)
        np.save(output_path, common_mask)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Create a common mask from TIFF images.")
    parser.add_argument("--tiles_folder_path", type=str, required=True, help="Path to the folder containing TIF images.")
    parser.add_argument("--output_path", type=str, required=True, help="Path to save the common mask.")
    args = parser.parse_args()

    main(args.chip_folder_path, args.output_path)


if __name__ == '__main__':
    main()