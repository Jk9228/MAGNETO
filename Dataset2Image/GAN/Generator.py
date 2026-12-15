'''Generates synthetic attack images using a trained ACGAN generator to balance the training set.'''

import argparse
import os
import pickle

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import load_model

for _gpu in tf.config.list_physical_devices("GPU"):
    try:
        tf.config.experimental.set_memory_growth(_gpu, True)
    except RuntimeError:
        pass

import sys
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET2IMAGE_DIR = os.path.dirname(CURRENT_DIR)
if DATASET2IMAGE_DIR not in sys.path:
    sys.path.insert(0, DATASET2IMAGE_DIR)

try:
    from Dataset2Image.lib.io_utils import find_file_flexible, safe_load_pickle
except ImportError:
    from lib.io_utils import find_file_flexible, safe_load_pickle


def augment_with_acgan(
    dataset_dir=None,
    model_path=None,
    attack_label=0,
    mutual_info=True,
    image_size=10,
    dim=None,
    target_attack_ratio=0.5,
):
    if dataset_dir is None:
        dataset_dir = os.path.join(DATASET2IMAGE_DIR, "dataset", "AAGM")
    elif not os.path.isabs(dataset_dir) and not os.path.exists(dataset_dir):
        candidate = os.path.join(DATASET2IMAGE_DIR, dataset_dir)
        if os.path.exists(candidate):
            dataset_dir = candidate

    method = 'MI' if mutual_info else 'Mean'
    x_in_path = find_file_flexible(dataset_dir, [f"train_{image_size}x{image_size}_{method}.pickle"], subdirs=("", "image", "images"))
    if x_in_path is None:
        raise FileNotFoundError(f"Could not find train_{image_size}x{image_size}_{method}.pickle in {dataset_dir}")
    dataset_dir = os.path.dirname(x_in_path)

    y_in_path = find_file_flexible(dataset_dir, ["YTrain.pickle", "Ytrain.pickle"], subdirs=("",))
    if y_in_path is None:
        raise FileNotFoundError(f"Could not find YTrain.pickle in {dataset_dir}")

    if model_path is None:
        model_path = os.path.join(dataset_dir, "acgan_generator.h5")
        if not os.path.exists(model_path):
            model_path = "acgan_aagm.h5"

    x_list = list(safe_load_pickle(x_in_path))
    y_raw = safe_load_pickle(y_in_path)

    y_series = pd.Series(np.asarray(y_raw, dtype=int)).reset_index(drop=True)
    n_total = len(y_series)
    n_attacks = int((y_series == attack_label).sum())
    n_normals = n_total - n_attacks

    if dim is None:
        # Solve (n_attacks + dim) / (n_total + dim) = target_attack_ratio
        # For 50% balance (target_attack_ratio=0.5), dim = n_normals - n_attacks
        desired = int(round((target_attack_ratio * n_total - n_attacks) / (1.0 - target_attack_ratio)))
        dim = max(0, desired)

    print(f"Original samples: total={n_total}, normals={n_normals}, attacks={n_attacks}")
    print(f"Generating {dim} synthetic attack samples (attack_label={attack_label})...")

    if dim > 0:
        generator = load_model(model_path, compile=False)
        noise_input = np.random.uniform(-1.0, 1.0, size=[dim, 100])
        noise_label = np.zeros((dim, 2), dtype=np.float32)
        noise_label[:, attack_label] = 1.0

        generator.summary()
        predictions = generator.predict([noise_input, noise_label], verbose=0)
        predictions = np.reshape(predictions, [dim, image_size, image_size])
        x_list.extend(list(predictions))

        new_labels = pd.Series(np.full(dim, attack_label, dtype=int))
        # Replaced removed Series.append() (Pandas 2.0+) with pd.concat()
        y_augmented = pd.concat([y_series, new_labels], ignore_index=True)
    else:
        print("Dataset already meets or exceeds target attack ratio; no new samples needed.")
        y_augmented = y_series

    x_out_path = os.path.join(dataset_dir, "XTrain50A%.pickle")
    y_out_path = os.path.join(dataset_dir, "YTrain50A%.pickle")

    with open(x_out_path, 'wb') as f_myfile:
        pickle.dump(x_list, f_myfile)
    with open(y_out_path, 'wb') as f_myfile:
        pickle.dump(y_augmented, f_myfile)

    print(f"Saved augmented dataset ({len(x_list)} samples) to:\n  {x_out_path}\n  {y_out_path}")
    return x_out_path, y_out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic attack images with trained ACGAN")
    parser.add_argument("--dir", default=None, help="Dataset directory")
    parser.add_argument("--model", default=None, help="Path to trained ACGAN generator .h5 file")
    parser.add_argument("--attack-label", type=int, default=0, help="Integer label for the attack class (default: 0)")
    parser.add_argument("--dim", type=int, default=None, help="Exact number of samples to generate (default: auto 50%% balance)")
    parser.add_argument("--ratio", type=float, default=0.5, help="Target attack ratio in augmented training set (default: 0.5)")
    parser.add_argument("--mean-collision", action="store_true", help="Use Mean collision pickle instead of MI")
    args = parser.parse_args()

    augment_with_acgan(
        dataset_dir=args.dir,
        model_path=args.model,
        attack_label=args.attack_label,
        mutual_info=not args.mean_collision,
        dim=args.dim,
        target_attack_ratio=args.ratio,
    )
