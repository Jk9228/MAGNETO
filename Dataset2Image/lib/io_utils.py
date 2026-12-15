import os
import pickle
import sys
import types
import pandas as pd


def safe_load_pickle(path):
    """Load a pickle file safely across Pandas 1.x and Pandas 2.x (handling removed Int64Index)."""
    if "pandas.core.indexes.numeric" not in sys.modules:
        shim = types.ModuleType("pandas.core.indexes.numeric")
        shim.Int64Index = pd.Index
        shim.UInt64Index = pd.Index
        shim.Float64Index = pd.Index
        sys.modules["pandas.core.indexes.numeric"] = shim

    try:
        return pd.read_pickle(path)
    except Exception:
        with open(path, "rb") as f:
            return pickle.load(f)


def find_file_flexible(base_dir, filenames, subdirs=("", "numeric", "image", "images")):
    """Locate a file across candidate subdirectories with case-insensitive and whitespace-tolerant fallback."""
    # Pass 1: exact match
    for sub in subdirs:
        folder = os.path.join(base_dir, sub) if sub else base_dir
        if not os.path.isdir(folder):
            continue
        for fname in filenames:
            candidate = os.path.join(folder, fname)
            if os.path.exists(candidate):
                return candidate

    # Pass 2: case-insensitive & space-before-extension tolerant match (e.g. 'Ytrain.pickle', 'AAGMTest_OneClsNumeric .csv')
    def _norm(s):
        return s.replace(" ", "").lower()

    wanted = [_norm(f) for f in filenames]
    for sub in subdirs:
        folder = os.path.join(base_dir, sub) if sub else base_dir
        if not os.path.isdir(folder):
            continue
        existing = os.listdir(folder)
        norm_map = {_norm(e): e for e in existing}
        for w in wanted:
            if w in norm_map:
                return os.path.join(folder, norm_map[w])

    return None


def load_encoder_model(ae_path, input_dim=None):
    """Load the encoder bottleneck ('encod2') from either modern Keras or legacy Keras 2.3 .h5 files."""
    from tensorflow.keras import Input, Model
    from tensorflow.keras.layers import Dense
    from tensorflow.keras.models import load_model

    try:
        autoencoder = load_model(ae_path, compile=False)
        return Model(inputs=autoencoder.input, outputs=autoencoder.get_layer("encod2").output)
    except Exception as exc:
        # Fallback for legacy Keras 2.3.1 HDF5 files (containing deprecated 'batch_input_shape' in InputLayer)
        import h5py

        def _extract_dense_weights(h5_obj, layer_name):
            found = {}

            def _visitor(name, obj):
                parts = name.split("/")
                if layer_name in parts and isinstance(obj, h5py.Dataset):
                    leaf = parts[-1]
                    if leaf.startswith("kernel"):
                        found["kernel"] = obj[()]
                    elif leaf.startswith("bias"):
                        found["bias"] = obj[()]

            h5_obj.visititems(_visitor)
            if "kernel" not in found or "bias" not in found:
                raise RuntimeError(f"Could not extract weights for layer '{layer_name}' from {ae_path}") from exc
            return [found["kernel"], found["bias"]]

        with h5py.File(ae_path, "r") as h5f:
            w1 = _extract_dense_weights(h5f, "encod1")
            w2 = _extract_dense_weights(h5f, "encod2")

        inferred_in = w1[0].shape[0]
        if input_dim is not None and input_dim != inferred_in:
            raise ValueError(
                f"Autoencoder {ae_path} expects {inferred_in} input features, but dataset has {input_dim} features."
            )

        inp = Input(shape=(inferred_in,))
        x = Dense(w1[0].shape[1], activation="relu", name="encod1")(inp)
        out = Dense(w2[0].shape[1], activation="relu", name="encod2")(x)
        encoder = Model(inputs=inp, outputs=out, name="legacy_encoder")
        encoder.get_layer("encod1").set_weights(w1)
        encoder.get_layer("encod2").set_weights(w2)
        return encoder
