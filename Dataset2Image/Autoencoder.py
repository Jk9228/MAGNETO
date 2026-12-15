import argparse
import os
import numpy as np
import pandas as pd
from hyperopt import STATUS_OK, Trials, fmin, hp, tpe
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras import callbacks
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical

np.random.seed(12)

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))


def load_data(dataset_dir=None, train_file="Train.csv", test_file="Test_UNSW_NB15.csv", label_prefix="classification"):
    if dataset_dir is None:
        dataset_dir = os.path.join(CURRENT_DIR, "dataset", "UNSW_NB15")
    train_df = pd.read_csv(os.path.join(dataset_dir, train_file))
    test_df = pd.read_csv(os.path.join(dataset_dir, test_file))

    target_cols = [c for c in train_df.columns if c.strip().lower().startswith(label_prefix.strip().lower())]
    if not target_cols:
        raise ValueError(f"Could not find label column matching '{label_prefix}' in {list(train_df.columns)}")

    y_train = to_categorical(train_df[target_cols[0]].values.astype(int), num_classes=2)
    y_test = to_categorical(test_df[target_cols[0]].values.astype(int), num_classes=2)

    scaler = MinMaxScaler()
    x_train = scaler.fit_transform(train_df.drop(columns=target_cols).values.astype(np.float32))
    x_test = scaler.transform(test_df.drop(columns=target_cols).values.astype(np.float32))
    return x_train, y_train, x_test, y_test


def build_and_train_autoencoder(x_train, params):
    input_dim = x_train.shape[1]
    inp = Input(shape=(input_dim,))

    encoded = Dense(128, activation='relu', kernel_initializer='glorot_uniform', name='encod1')(inp)
    encoded = Dense(64, activation='relu', kernel_initializer='glorot_uniform', name='encod2')(encoded)
    encoded = Dropout(float(params['dropout']))(encoded)
    decoded = Dense(128, activation='relu', kernel_initializer='glorot_uniform', name='decoder1')(encoded)
    decoded = Dense(input_dim, activation='linear', kernel_initializer='glorot_uniform', name='decoder3')(decoded)

    model = Model(inputs=inp, outputs=decoded)
    optimizer = Adam(learning_rate=float(params['lr']))
    model.compile(loss='mse', optimizer=optimizer)

    cb = [
        callbacks.EarlyStopping(
            monitor='val_loss',
            min_delta=0.0001,
            patience=10,
            restore_best_weights=True,
        )
    ]

    history = model.fit(
        x_train,
        x_train,
        batch_size=int(params['batch_size']),
        epochs=int(params.get('epochs', 150)),
        verbose=2,
        validation_split=0.2,
        callbacks=cb,
    )

    best_val_loss = float(np.amin(history.history['val_loss']))
    return model, best_val_loss, len(history.history['loss'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train MAGNETO Autoencoder with Hyperopt")
    parser.add_argument("--dir", default=os.path.join(CURRENT_DIR, "dataset", "UNSW_NB15"), help="Dataset directory")
    parser.add_argument("--train", default="Train.csv", help="Training CSV filename")
    parser.add_argument("--test", default="Test_UNSW_NB15.csv", help="Testing CSV filename")
    parser.add_argument("--label", default="classification", help="Label column prefix")
    parser.add_argument("--evals", type=int, default=50, help="Hyperopt max evaluations (Table 2)")
    parser.add_argument("--epochs", type=int, default=150, help="Max training epochs")
    parser.add_argument("--out", default="AutoencoderN.h5", help="Output .h5 path for best autoencoder")
    args = parser.parse_args()

    x_train, y_train, x_test, y_test = load_data(args.dir, args.train, args.test, args.label)

    best_state = {"loss": np.inf, "model": None}

    def objective(params):
        params["epochs"] = args.epochs
        model, val_loss, n_epochs = build_and_train_autoencoder(x_train, params)
        print(f"Trial val_loss: {val_loss:.6f}")
        if val_loss < best_state["loss"]:
            best_state["loss"] = val_loss
            best_state["model"] = model
            model.save(args.out)
        return {'loss': val_loss, 'status': STATUS_OK, 'n_epochs': n_epochs}

    space = {
        "batch_size": hp.choice("batch_size", [32, 64, 128, 256, 512]),
        "lr": hp.uniform("lr", 0.0001, 0.001),
        "dropout": hp.uniform("dropout", 0.0, 1.0),
    }

    trials = Trials()
    best_run = fmin(fn=objective, space=space, algo=tpe.suggest, max_evals=args.evals, trials=trials)

    print("Evaluation of best performing autoencoder on test set:")
    if best_state["model"] is not None:
        print("Test MSE:", best_state["model"].evaluate(x_test, x_test, verbose=0))
    print("Best hyper-parameters:", best_run)
