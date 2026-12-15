import argparse
import json
import os
import re
import sys

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
import pandas as pd
from imblearn.over_sampling import ADASYN, SMOTE
from sklearn.preprocessing import MinMaxScaler

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(CURRENT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

try:
    from Dataset2Image.lib import train as train_module
    from Dataset2Image.lib.io_utils import find_file_flexible, load_encoder_model, safe_load_pickle
except ImportError:
    from lib import train as train_module
    from lib.io_utils import find_file_flexible, load_encoder_model, safe_load_pickle


def generate_demo_dataset(demo_dir, seed=180):
    """Generate a small synthetic imbalanced network-flow dataset (80% normal, 20% attack) for smoke testing."""
    os.makedirs(demo_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    n_features = 45

    def _make_split(n_normal, n_attack):
        z_norm = rng.normal(loc=0.35, scale=0.12, size=(n_normal, 5))
        z_att = rng.normal(loc=0.68, scale=0.15, size=(n_attack, 5))
        proj = rng.uniform(0.4, 1.2, size=(5, n_features))

        x_norm = z_norm @ proj + rng.normal(0, 0.08, size=(n_normal, n_features))
        x_att = z_att @ proj + rng.normal(0, 0.10, size=(n_attack, n_features))

        x_all = np.vstack([x_norm, x_att])
        y_all = np.concatenate([np.ones(n_normal, dtype=int), np.zeros(n_attack, dtype=int)])

        perm = rng.permutation(len(y_all))
        x_all = x_all[perm]
        y_all = y_all[perm]

        cols = [f"feat_{i}" for i in range(n_features)]
        df = pd.DataFrame(x_all, columns=cols)
        df["classification"] = y_all
        return df

    train_path = os.path.join(demo_dir, "DemoTrain.csv")
    test_path = os.path.join(demo_dir, "DemoTest.csv")
    if not (os.path.exists(train_path) and os.path.exists(test_path)):
        print(f"Generating synthetic imbalanced demo dataset in {demo_dir} ...")
        train_df = _make_split(n_normal=400, n_attack=100)
        test_df = _make_split(n_normal=200, n_attack=50)
        scaler = MinMaxScaler()
        feat_cols = [c for c in train_df.columns if c != "classification"]
        train_df[feat_cols] = scaler.fit_transform(train_df[feat_cols])
        test_df[feat_cols] = np.clip(scaler.transform(test_df[feat_cols]), 0.0, 1.0)
        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)
    return ["DemoTrain.csv"], ["DemoTest.csv"], "classification", 0, None, False, "gan"


def _pick_existing_dir(candidates):
    for d in candidates:
        if os.path.isdir(d):
            return d
    return candidates[0]


def resolve_dataset_config(dataset_id):
    """Return (ds_dir, train_candidates, test_candidates, label_col, attack_label, ae_file, default_ae, default_enhanced).

    Note on attack_label:
    Across ALL FOUR official Google Drive datasets (CICIDS2017, UNSW-NB15, KDDCUP99, AAGM17),
    class 0 is the Attack/Intrusion class and class 1 is the Normal class (verified against Paper Table 3).
    """
    dataset_root = os.path.join(CURRENT_DIR, "dataset")
    if dataset_id == 0:
        demo_dir = os.path.join(dataset_root, "DEMO")
        tr_files, te_files, label_col, att_lbl, ae_file, def_ae, def_enh = generate_demo_dataset(demo_dir)
        return demo_dir, tr_files, te_files, label_col, att_lbl, ae_file, def_ae, def_enh
    elif dataset_id == 1:
        ds_dir = _pick_existing_dir([
            os.path.join(dataset_root, "CICIDS2017"),
            os.path.join(dataset_root, "CICDS2017"),
        ])
        return (
            ds_dir,
            ["Train_standard.csv", "TrainOneCls.csv", "Train.csv"],
            ["Test.csv"],
            "Classification",
            0,
            None,
            False,
            "gan",
        )
    elif dataset_id == 2:
        ds_dir = _pick_existing_dir([
            os.path.join(dataset_root, "UNSW-NB15"),
            os.path.join(dataset_root, "UNSW_NB15"),
        ])
        return (
            ds_dir,
            ["Train.csv", "Train_standard.csv"],
            ["Test_UNSW_NB15.csv", "Test.csv"],
            "classification",
            0,
            "Autoencoder.h5",
            True,
            "None",  # Paper evaluates MAGNETO^-GAN on UNSW-NB15 (attacks are 55.1% > 50%)
        )
    elif dataset_id == 3:
        ds_dir = _pick_existing_dir([
            os.path.join(dataset_root, "KDD"),
            os.path.join(dataset_root, "KDDCUP99"),
        ])
        return (
            ds_dir,
            ["Train.csv", "Train_standard.csv"],
            ["Test.csv"],
            " classification.",
            0,
            "AutoencoderKDD.h5",
            True,
            "None",  # Paper evaluates MAGNETO^-GAN on KDDCUP99 (attacks are 80.3% > 50%)
        )
    elif dataset_id == 4:
        ds_dir = _pick_existing_dir([
            os.path.join(dataset_root, "AAGM"),
            os.path.join(dataset_root, "AAGM17"),
        ])
        return (
            ds_dir,
            ["AAGMTrain_OneClsNumeric.csv", "Train_standard.csv", "Train.csv"],
            ["AAGMTest_OneClsNumeric.csv", "AAGMTest_OneClsNumeric .csv", "Test.csv"],
            "classification",
            0,
            None,
            False,
            "gan",
        )
    else:
        raise ValueError(f"Unsupported dataset id: {dataset_id}.")


def load_csv_fast(csv_path, classif_label):
    """Load large CSV efficiently in C via pandas instead of high-memory csv.DictReader."""
    df = pd.read_csv(csv_path, low_memory=False)
    df.replace(["", np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)

    unnamed_cols = [c for c in df.columns if str(c).startswith("Unnamed:")]
    if unnamed_cols:
        df.drop(columns=unnamed_cols, inplace=True)

    actual_label = classif_label
    if actual_label not in df.columns:
        matched = [c for c in df.columns if c.strip().rstrip(".").lower() == classif_label.strip().rstrip(".").lower()]
        if matched:
            actual_label = matched[0]
        else:
            raise KeyError(f"Label column '{classif_label}' not found in {list(df.columns)}")

    y = df[actual_label].astype(float).astype(int).reset_index(drop=True)
    x = df.drop(columns=[actual_label]).astype(np.float32).reset_index(drop=True)
    return x, y


def _discover_pickle_pair(base_dir, preferred_size, method):
    """Locate (train_pickle, test_pickle, y_train_pickle, y_test_pickle, grid_size) inside base_dir / image / images."""
    preferred_train = f"train_{preferred_size}x{preferred_size}_{method}.pickle"
    train_pkl = find_file_flexible(base_dir, [preferred_train], subdirs=("", "image", "images"))
    grid_size = preferred_size

    if train_pkl is None:
        # Check if another grid size exists (e.g. UNSW-NB15/images/train_15x15_MI.pickle)
        for sub in ("", "image", "images"):
            folder = os.path.join(base_dir, sub) if sub else base_dir
            if not os.path.isdir(folder):
                continue
            for fname in sorted(os.listdir(folder)):
                m = re.match(rf"^train_(\d+)x\1_{re.escape(method)}\.pickle$", fname, flags=re.IGNORECASE)
                if m:
                    grid_size = int(m.group(1))
                    train_pkl = os.path.join(folder, fname)
                    break
            if train_pkl is not None:
                break

    if train_pkl is None:
        return None

    pickle_dir = os.path.dirname(train_pkl)
    test_pkl = find_file_flexible(pickle_dir, [f"test_{grid_size}x{grid_size}_{method}.pickle"], subdirs=("",))
    y_train_pkl = find_file_flexible(pickle_dir, ["YTrain.pickle", "Ytrain.pickle"], subdirs=("",))
    y_test_pkl = find_file_flexible(pickle_dir, ["YTest.pickle", "Ytest.pickle"], subdirs=("",))
    if not (test_pkl and y_train_pkl and y_test_pkl):
        return None
    return train_pkl, test_pkl, y_train_pkl, y_test_pkl, grid_size


def main():
    parser = argparse.ArgumentParser(description="Execute MAGNETO intrusion detection pipeline")
    parser.add_argument("--dataset", type=int, default=1, choices=[0, 1, 2, 3, 4],
                        help="Dataset ID: 0=Synthetic Demo, 1=CICIDS2017, 2=UNSW-NB15, 3=KDDCUP99, 4=AAGM17")
    parser.add_argument("--demo", action="store_true",
                        help="Run quick end-to-end smoke test on synthetic imbalanced dataset")
    parser.add_argument("--dir", default=None, help="Override dataset directory path")
    parser.add_argument("--mode", default="CNN2", choices=["CNN2", "CNN_Nature"],
                        help="2D CNN architecture: CNN2 (MAGNETO) or CNN_Nature (DeepInsight)")
    parser.add_argument("--enhanced", default="auto", choices=["auto", "gan", "smote", "adasyn", "None"],
                        help="Imbalance handling: auto (paper default per dataset), gan, smote, adasyn, or None")
    parser.add_argument("--mean-collision", action="store_true",
                        help="Use average collision handling instead of Mutual Info (default: Mutual Info)")
    parser.add_argument("--load-pickle", action="store_true",
                        help="Load pre-generated 2D image pickles (from image/ or images/) instead of encoding CSV")
    ae_group = parser.add_mutually_exclusive_group()
    ae_group.add_argument("--autoencoder", dest="autoencoder", action="store_true", default=None,
                          help="Force-enable pre-trained autoencoder dimensionality reduction")
    ae_group.add_argument("--no-autoencoder", dest="autoencoder", action="store_false",
                          help="Disable pre-trained autoencoder dimensionality reduction")
    parser.add_argument("--no-0-mi", action="store_true",
                        help="Drop zero-MI features listed in 0_MI.json if available")
    parser.add_argument("--norm", action="store_true",
                        help="Apply per-feature MinMaxScaler [0, 1] preprocessing")
    parser.add_argument("--attack-label", type=int, default=None, choices=[0, 1],
                        help="Override attack class integer label (default: 0 for all official datasets)")
    parser.add_argument("--image-size", type=int, default=10, help="2D grid height & width (default: 10)")
    parser.add_argument("--epochs", type=int, default=150, help="Max CNN training epochs (default: 150)")
    parser.add_argument("--evals", type=int, default=20, help="Hyperopt max evaluations (default: 20)")
    parser.add_argument("--gan-steps", type=int, default=40000, help="ACGAN training steps when enhanced=gan (default: 40000)")
    parser.add_argument("--gan-ratio", type=float, default=0.5, help="Target attack balance ratio for GAN (default: 0.5)")
    args = parser.parse_args()

    dataset_id = 0 if args.demo else args.dataset
    (
        ds_dir,
        train_candidates,
        test_candidates,
        classif_label,
        default_attack_label,
        ae_filename,
        default_ae,
        default_enhanced,
    ) = resolve_dataset_config(dataset_id)

    if args.dir is not None:
        ds_dir = args.dir

    attack_label = default_attack_label if args.attack_label is None else args.attack_label
    use_autoencoder = default_ae if args.autoencoder is None else args.autoencoder
    enhanced_mode = default_enhanced if args.enhanced == "auto" else args.enhanced

    epochs = 10 if (args.demo and args.epochs == 150) else args.epochs
    evals = 2 if (args.demo and args.evals == 20) else args.evals
    gan_steps = 200 if (args.demo and args.gan_steps == 40000) else args.gan_steps

    param = {
        "Max_A_Size": args.image_size,
        "Max_B_Size": args.image_size,
        "Dynamic_Size": False,
        "Metod": "tSNE",
        "ValidRatio": 0.2,
        "seed": 180,
        "dir": ds_dir,
        "Mode": args.mode,
        "LoadFromPickle": args.load_pickle,
        "mutual_info": not args.mean_collision,
        "hyper_opt_evals": evals,
        "epoch": epochs,
        "No_0_MI": args.no_0_mi,
        "autoencoder": use_autoencoder,
        "cut": None,
        "enhanced_dataset": enhanced_mode,
        "attack_label": attack_label,
        "gan_steps": gan_steps,
        "gan_batch_size": 64,
        "gan_ratio": args.gan_ratio,
    }

    method = 'MI' if param['mutual_info'] else 'Mean'

    if param["LoadFromPickle"]:
        discovered = _discover_pickle_pair(param["dir"], param["Max_A_Size"], method)
        if discovered is None:
            print(
                f"[Warning] Pre-encoded {method} pickles not found in {param['dir']}; "
                f"falling back to encoding from numeric CSVs..."
            )
            param["LoadFromPickle"] = False
        else:
            train_pkl, test_pkl, y_train_pkl, y_test_pkl, found_size = discovered
            pickle_dir = os.path.dirname(train_pkl)
            param["Max_A_Size"] = found_size
            param["Max_B_Size"] = found_size

            print(f"Loading pre-encoded testing pickles ({found_size}x{found_size}) from {pickle_dir} ...")
            x_test_loaded = safe_load_pickle(test_pkl)
            y_test_loaded = safe_load_pickle(y_test_pkl)

            # Guard against upstream Google Drive corruption in UNSW-NB15/images/test_15x15_MI.pickle
            # (where test_15x15_MI.pickle has 82,332 rows instead of 175,341 rows in Ytest.pickle)
            if len(x_test_loaded) != len(y_test_loaded):
                print(
                    f"[Warning] Upstream pickle mismatch detected in {pickle_dir}:\n"
                    f"  {os.path.basename(test_pkl)} has {len(x_test_loaded)} samples, "
                    f"but {os.path.basename(y_test_pkl)} has {len(y_test_loaded)} labels.\n"
                    f"  Automatically switching to CSV + Autoencoder (10x10) encoding to generate valid pickles..."
                )
                del x_test_loaded, y_test_loaded
                param["LoadFromPickle"] = False
                param["Max_A_Size"] = args.image_size
                param["Max_B_Size"] = args.image_size
            else:
                images = {
                    "Xtest": x_test_loaded,
                    "Ytest": y_test_loaded,
                }
                if param["enhanced_dataset"] == "gan":
                    y_tr_check = np.asarray(safe_load_pickle(y_train_pkl), dtype=int)
                    n_att = int((y_tr_check == param["attack_label"]).sum())
                    target_r = float(param.get("gan_ratio", 0.5))

                    if len(y_tr_check) > 0 and (n_att / len(y_tr_check)) >= target_r:
                        print(
                            f"Attack ratio ({n_att}/{len(y_tr_check)} = {n_att/len(y_tr_check):.1%}) already >= {target_r:.1%}; "
                            f"skipping GAN augmentation (running MAGNETO^-GAN as in paper)."
                        )
                        images["Xtrain"] = safe_load_pickle(train_pkl)
                        images["Classification"] = y_tr_check
                    else:
                        x_aug_path = os.path.join(pickle_dir, 'XTrain50A%.pickle')
                        y_aug_path = os.path.join(pickle_dir, 'YTrain50A%.pickle')
                        if not (os.path.exists(x_aug_path) and os.path.exists(y_aug_path)):
                            try:
                                from Dataset2Image.GAN.AGAN import build_and_train_models
                                from Dataset2Image.GAN.Generator import augment_with_acgan
                            except ImportError:
                                from GAN.AGAN import build_and_train_models
                                from GAN.Generator import augment_with_acgan

                            print(f"XTrain50A%.pickle not found in {pickle_dir}; training ACGAN on pre-encoded images first...")
                            gen_path = build_and_train_models(
                                dataset_dir=pickle_dir,
                                image_h=found_size,
                                image_w=found_size,
                                mutual_info=param["mutual_info"],
                                train_steps=int(param.get("gan_steps", 40000)),
                                batch_size=int(param.get("gan_batch_size", 64)),
                            )
                            x_aug_path, y_aug_path = augment_with_acgan(
                                dataset_dir=pickle_dir,
                                model_path=gen_path,
                                attack_label=param["attack_label"],
                                mutual_info=param["mutual_info"],
                                image_size=found_size,
                                target_attack_ratio=target_r,
                            )
                        print(f"Loading GAN-augmented training pickles from {pickle_dir} ...")
                        images["Xtrain"] = safe_load_pickle(x_aug_path)
                        images["Classification"] = safe_load_pickle(y_aug_path)
                else:
                    print(f"Loading pre-encoded training pickles ({found_size}x{found_size}) from {pickle_dir} ...")
                    images["Xtrain"] = safe_load_pickle(train_pkl)
                    images["Classification"] = safe_load_pickle(y_train_pkl)

                train_module.train_norm(param, images, norm=False)
                return

    # CSV -> Image Encoding -> (Optional GAN / SMOTE / ADASYN) -> 2D CNN path
    train_path = find_file_flexible(param["dir"], train_candidates, subdirs=("", "numeric"))
    test_path = find_file_flexible(param["dir"], test_candidates, subdirs=("", "numeric"))
    if train_path is None or test_path is None:
        raise FileNotFoundError(
            f"Dataset CSV not found inside {param['dir']} (or {param['dir']}/numeric/):\n"
            f"  Expected train one of: {train_candidates}\n"
            f"  Expected test  one of: {test_candidates}"
        )

    print(f"Loading training CSV: {train_path}")
    x_train_df, y_train_s = load_csv_fast(train_path, classif_label)
    print(f"Loaded train shape: X={x_train_df.shape}, y={y_train_s.shape}")

    print(f"Loading testing CSV:  {test_path}")
    x_test_df, y_test_s = load_csv_fast(test_path, classif_label)
    print(f"Loaded test shape:  X={x_test_df.shape}, y={y_test_s.shape}")

    if list(x_test_df.columns) != list(x_train_df.columns):
        common_cols = [c for c in x_train_df.columns if c in x_test_df.columns]
        x_train_df = x_train_df[common_cols]
        x_test_df = x_test_df[common_cols]

    data = {
        "Xtrain": x_train_df,
        "class": 2,
        "Classification": y_train_s,
        "Xtest": x_test_df,
        "Ytest": y_test_s,
    }

    if param["No_0_MI"] and not param["autoencoder"]:
        zero_mi_path = find_file_flexible(param["dir"], ["0_MI.json"], subdirs=("", "numeric"))
        if zero_mi_path:
            with open(zero_mi_path, "r") as f_z:
                drop_cols = [c for c in json.load(f_z) if c in data["Xtrain"].columns]
            if drop_cols:
                print(f"Dropping {len(drop_cols)} zero-MI features from 0_MI.json")
                data["Xtrain"] = data["Xtrain"].drop(columns=drop_cols)
                data["Xtest"] = data["Xtest"].drop(columns=drop_cols)

    if args.norm:
        scaler = MinMaxScaler()
        cols = data["Xtrain"].columns
        data["Xtrain"] = pd.DataFrame(scaler.fit_transform(data["Xtrain"]), columns=cols, dtype=np.float32)
        data["Xtest"] = pd.DataFrame(np.clip(scaler.transform(data["Xtest"]), 0.0, 1.0), columns=cols, dtype=np.float32)

    if param["autoencoder"]:
        ae_candidates = [ae_filename, "Autoencoder.h5", "AutoencoderKDD.h5"] if ae_filename else ["Autoencoder.h5"]
        ae_path = find_file_flexible(param["dir"], ae_candidates, subdirs=("", "numeric"))
        if ae_path is None:
            raise FileNotFoundError(f"Autoencoder file ({ae_candidates}) not found in {param['dir']}")
        print(f"Loading pre-trained autoencoder encoder ('encod2') from {ae_path} ...")
        encoder = load_encoder_model(ae_path, input_dim=data["Xtrain"].shape[1])
        enc_train = encoder.predict(data["Xtrain"].values, verbose=0)
        enc_test = encoder.predict(data["Xtest"].values, verbose=0)

        ae_scaler = MinMaxScaler()
        enc_train = ae_scaler.fit_transform(enc_train)
        enc_test = np.clip(ae_scaler.transform(enc_test), 0.0, 1.0)

        data["Xtrain"] = pd.DataFrame(enc_train, dtype=np.float32).add_prefix('feature_')
        data["Xtest"] = pd.DataFrame(enc_test, dtype=np.float32).add_prefix('feature_')
        print(f"Autoencoder reduced feature space to: train={data['Xtrain'].shape}, test={data['Xtest'].shape}")

    if param["enhanced_dataset"] == "smote":
        sm = SMOTE(random_state=42)
        data["Xtrain"], data["Classification"] = sm.fit_resample(data["Xtrain"], data["Classification"])
    elif param["enhanced_dataset"] == "adasyn":
        ada = ADASYN(random_state=42)
        data["Xtrain"], data["Classification"] = ada.fit_resample(data["Xtrain"], data["Classification"])

    train_module.train_norm(param, data, norm=False)


if __name__ == "__main__":
    main()
