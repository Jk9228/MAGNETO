import csv
import json
import os
import pickle
import time

import matplotlib
matplotlib.use("Agg")
import numpy as np
from hyperopt import STATUS_OK, Trials, fmin, hp, tpe
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from tensorflow.keras import backend as K
from tensorflow.keras.utils import to_categorical

try:
    from Dataset2Image.lib.Cart2Pixel import Cart2Pixel
    from Dataset2Image.lib.ConvPixel import ConvPixel
    from Dataset2Image.lib.deep import CNN2, CNN_Nature
    from Dataset2Image.lib.io_utils import safe_load_pickle
except ImportError:
    from lib.Cart2Pixel import Cart2Pixel
    from lib.ConvPixel import ConvPixel
    from lib.deep import CNN2, CNN_Nature
    from lib.io_utils import safe_load_pickle

XGlobal = []
YGlobal = []

XTestGlobal = []
YTestGlobal = []

SavedParameters = []
Mode = ""
Name = ""
best_val_acc = -1.0

attack_label = 0


def fix(f):
    a = f["TN_val"]
    b = f["FP_val"]
    c = f["FN_val"]
    d = f["TP_val"]
    f["TN_val"] = d
    f["TP_val"] = a
    f["FP_val"] = c
    f["FN_val"] = b
    return f


def fix_test(f):
    a = f["TN_test"]
    b = f["FP_test"]
    c = f["FN_test"]
    d = f["TP_test"]
    f["TN_test"] = d
    f["TP_test"] = a
    f["FP_test"] = c
    f["FN_test"] = b
    return f


def res(cm, val):
    tp = float(cm[0][0])  # attacks predicted as attacks
    fn = float(cm[0][1])  # attacks predicted as normal
    fp = float(cm[1][0])  # normal predicted as attacks
    tn = float(cm[1][1])  # normal predicted as normal
    attacks = tp + fn
    normals = fp + tn
    total = attacks + normals
    print(f"attacks={int(attacks)}, normals={int(normals)}")

    OA = (tp + tn) / total if total > 0 else 0.0
    tpr_part = (tp / attacks) if attacks > 0 else 0.0
    tnr_part = (tn / normals) if normals > 0 else 0.0
    AA = (tpr_part + tnr_part) / 2.0
    P = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    R = tp / attacks if attacks > 0 else 0.0
    F1 = 2.0 * ((P * R) / (P + R)) if (P + R) > 0 else 0.0
    FAR = fp / normals if normals > 0 else 0.0
    TPR = R
    r = [OA, AA, P, R, F1, FAR, TPR]
    return True, r


# hyperopt function to optimize
def hyperopt_fcn(params):
    if Mode == "CNN_Nature" and params["filter"] == params["filter2"]:
        return {'loss': np.inf, 'status': STATUS_OK}
    global SavedParameters, best_val_acc
    start_time = time.time()
    print("start train")
    if Mode == "CNN_Nature":
        model, val = CNN_Nature(XGlobal, YGlobal, params)
    elif Mode == "CNN2":
        model, val = CNN2(XGlobal, YGlobal, params)
    else:
        raise ValueError(f"Unknown Mode: {Mode}")
    print("start predict")

    y_predicted = model.predict(XTestGlobal, verbose=0)
    y_predicted = np.argmax(y_predicted, axis=1)
    elapsed_time = time.time() - start_time
    cf = confusion_matrix(YTestGlobal, y_predicted, labels=[0, 1])

    SavedParameters.append(val)

    if Mode == "CNN_Nature":
        SavedParameters[-1].update({
            "balanced_accuracy_test": float(balanced_accuracy_score(YTestGlobal, y_predicted) * 100),
            "TP_test": int(cf[0][0]),
            "FN_test": int(cf[0][1]),
            "FP_test": int(cf[1][0]),
            "TN_test": int(cf[1][1]),
            "kernel": int(params["kernel"]),
            "learning_rate": float(params["learning_rate"]),
            "batch": int(params["batch"]),
            "filter1": int(params["filter"]),
            "filter2": int(params["filter2"]),
            "time": time.strftime("%H:%M:%S", time.gmtime(elapsed_time)),
        })
    elif Mode == "CNN2":
        SavedParameters[-1].update({
            "balanced_accuracy_test": float(balanced_accuracy_score(YTestGlobal, y_predicted) * 100),
            "TP_test": int(cf[0][0]),
            "FN_test": int(cf[0][1]),
            "FP_test": int(cf[1][0]),
            "TN_test": int(cf[1][1]),
            "kernel": int(params["kernel"]),
            "learning_rate": float(params["learning_rate"]),
            "batch": int(params["batch"]),
            "dropout1": float(params["dropout1"]),
            "dropout2": float(params["dropout2"]),
            "time": time.strftime("%H:%M:%S", time.gmtime(elapsed_time)),
        })

    # If attack_label == 1 (e.g. UNSW-NB15, KDDCUP99), swap class 0 and class 1 in confusion matrix
    # so TP always corresponds to the attack class.
    if attack_label == 1:
        fix(SavedParameters[-1])
        fix_test(SavedParameters[-1])

    cm_val = [
        [SavedParameters[-1]["TP_val"], SavedParameters[-1]["FN_val"]],
        [SavedParameters[-1]["FP_val"], SavedParameters[-1]["TN_val"]],
    ]
    _, r_val = res(cm_val, True)
    SavedParameters[-1].update({
        "OA_val": r_val[0],
        "P_val": r_val[2],
        "R_val": r_val[3],
        "F1_val": r_val[4],
        "FAR_val": r_val[5],
        "TPR_val": r_val[6],
    })

    cm_test = [
        [SavedParameters[-1]["TP_test"], SavedParameters[-1]["FN_test"]],
        [SavedParameters[-1]["FP_test"], SavedParameters[-1]["TN_test"]],
    ]
    _, r_test = res(cm_test, False)
    SavedParameters[-1].update({
        "OA_test": r_test[0],
        "P_test": r_test[2],
        "R_test": r_test[3],
        "F1_test": r_test[4],
        "FAR_test": r_test[5],
        "TPR_test": r_test[6],
    })

    current_f1_val = SavedParameters[-1]["F1_val"]

    # Save model when validation F1 improves
    if current_f1_val > best_val_acc:
        print("new saved model:" + str(SavedParameters[-1]))
        model.save(Name.replace(".csv", "_model.h5"))
        best_val_acc = current_f1_val

    K.clear_session()

    SavedParameters = sorted(SavedParameters, key=lambda i: i['F1_val'], reverse=True)

    try:
        os.makedirs(os.path.dirname(Name) or ".", exist_ok=True)
        with open(Name, 'w', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=SavedParameters[0].keys())
            writer.writeheader()
            writer.writerows(SavedParameters)
    except IOError:
        print("I/O error")
    return {'loss': -current_f1_val, 'status': STATUS_OK}


def train_norm(param, dataset, norm):
    global YGlobal, YTestGlobal, XGlobal, XTestGlobal, SavedParameters, best_val_acc, attack_label, Mode, Name
    SavedParameters = []
    best_val_acc = -1.0

    np.random.seed(param["seed"])
    print("modelling dataset")
    YGlobal = to_categorical(np.asarray(dataset["Classification"], dtype=int), num_classes=2)
    del dataset["Classification"]
    YTestGlobal = to_categorical(np.asarray(dataset["Ytest"], dtype=int), num_classes=2)
    del dataset["Ytest"]

    if not param["LoadFromPickle"]:
        Out = {}
        if norm:
            print('NORM Min-Max')
            Out["Max"] = float(dataset["Xtrain"].max().max())
            Out["Min"] = float(dataset["Xtrain"].min().min())
            denom = (Out["Max"] - Out["Min"]) if (Out["Max"] - Out["Min"]) != 0 else 1.0
            dataset["Xtrain"] = (dataset["Xtrain"] - Out["Min"]) / denom
            dataset["Xtrain"] = dataset["Xtrain"].fillna(0)
            dataset["Xtest"] = (dataset["Xtest"] - Out["Min"]) / denom
            dataset["Xtest"] = dataset["Xtest"].fillna(0)

        print("transposing")
        q = {
            "data": np.array(dataset["Xtrain"].values).transpose(),
            "method": param["Metod"],
            "max_A_size": param["Max_A_Size"],
            "max_B_size": param["Max_B_Size"],
            "y": np.argmax(YGlobal, axis=1),
        }
        print(q["method"])
        print(q["max_A_size"])
        print(q["max_B_size"])

        # generate training images
        XGlobal, image_model, toDelete = Cart2Pixel(
            q,
            q["max_A_size"],
            q["max_B_size"],
            param["Dynamic_Size"],
            mutual_info=param["mutual_info"],
            params=param,
            only_model=False,
        )

        del q["data"]
        print("Train Images done!")

        # generate testing set images
        if param["mutual_info"] and toDelete:
            dataset["Xtest"] = dataset["Xtest"].drop(dataset["Xtest"].columns[toDelete], axis=1)

        x = image_model["xp"]
        y = image_model["yp"]
        cols = dataset["Xtest"].columns
        coor_model = {
            "coord": ["xp: " + str(i) + ",yp :" + str(z) + ":" + str(c) for i, z, c in zip(x, y, cols)]
        }
        with open(os.path.join(param["dir"], "MI_model.json"), "w") as f:
            json.dump(coor_model, f)

        dataset["Xtest"] = np.array(dataset["Xtest"]).transpose()
        print("generating Test Images")
        print(dataset["Xtest"].shape)

        if image_model["custom_cut"] is not None:
            XTestGlobal = [
                ConvPixel(
                    dataset["Xtest"][:, i],
                    np.array(image_model["xp"]),
                    np.array(image_model["yp"]),
                    image_model["A"],
                    image_model["B"],
                    custom_cut=range(0, image_model["custom_cut"]),
                )
                for i in range(0, dataset["Xtest"].shape[1])
            ]
        else:
            XTestGlobal = [
                ConvPixel(
                    dataset["Xtest"][:, i],
                    np.array(image_model["xp"]),
                    np.array(image_model["yp"]),
                    image_model["A"],
                    image_model["B"],
                )
                for i in range(0, dataset["Xtest"].shape[1])
            ]

        print("Test Images done!")

        # saving testing set
        name = "_" + str(int(image_model["A"])) + "x" + str(int(image_model["B"]))
        if param.get("No_0_MI"):
            name = name + "_No_0_MI"
        if param["mutual_info"]:
            name = name + "_MI"
        else:
            name = name + "_Mean"
        if image_model["custom_cut"] is not None:
            name = name + "_Cut" + str(image_model["custom_cut"])
        filename = os.path.join(param["dir"], "test" + name + ".pickle")
        with open(filename, 'wb') as f_file:
            pickle.dump(XTestGlobal, f_file)

        # Save YTrain.pickle and YTest.pickle for ACGAN / LoadFromPickle
        with open(os.path.join(param["dir"], "YTrain.pickle"), 'wb') as f_ytr:
            pickle.dump(np.argmax(YGlobal, axis=1), f_ytr)
        with open(os.path.join(param["dir"], "YTest.pickle"), 'wb') as f_yte:
            pickle.dump(np.argmax(YTestGlobal, axis=1), f_yte)

        # Run ACGAN training + synthetic attack generation when enhanced_dataset == "gan"
        if param.get("enhanced_dataset") == "gan":
            y_tr_int = np.argmax(YGlobal, axis=1)
            n_att = int((y_tr_int == param["attack_label"]).sum())
            target_r = float(param.get("gan_ratio", 0.5))
            if len(y_tr_int) > 0 and (n_att / len(y_tr_int)) >= target_r:
                print(
                    f"Attack ratio ({n_att}/{len(y_tr_int)} = {n_att/len(y_tr_int):.1%}) already >= {target_r:.1%}; "
                    f"skipping GAN augmentation (running MAGNETO^-GAN as in paper)."
                )
            else:
                try:
                    from Dataset2Image.GAN.AGAN import build_and_train_models
                    from Dataset2Image.GAN.Generator import augment_with_acgan
                except ImportError:
                    from GAN.AGAN import build_and_train_models
                    from GAN.Generator import augment_with_acgan

                print("Starting ACGAN training for minority attack augmentation...")
                gen_path = build_and_train_models(
                    dataset_dir=param["dir"],
                    image_h=int(image_model["A"]),
                    image_w=int(image_model["B"]),
                    mutual_info=param["mutual_info"],
                    train_steps=int(param.get("gan_steps", 40000)),
                    batch_size=int(param.get("gan_batch_size", 64)),
                )
                x_aug_path, y_aug_path = augment_with_acgan(
                    dataset_dir=param["dir"],
                    model_path=gen_path,
                    attack_label=param["attack_label"],
                    mutual_info=param["mutual_info"],
                    image_size=int(image_model["A"]),
                    target_attack_ratio=target_r,
                )
                XGlobal = safe_load_pickle(x_aug_path)
                YGlobal = to_categorical(np.asarray(safe_load_pickle(y_aug_path), dtype=int), num_classes=2)
    else:
        XGlobal = dataset["Xtrain"]
        XTestGlobal = dataset["Xtest"]

    del dataset["Xtrain"]
    del dataset["Xtest"]
    XGlobal = np.array(XGlobal, dtype=np.float32)
    XTestGlobal = np.array(XTestGlobal, dtype=np.float32)
    image_size1, image_size2 = XTestGlobal.shape[1], XTestGlobal.shape[2]
    XTestGlobal = np.reshape(XTestGlobal, [-1, image_size1, image_size2, 1])
    YTestGlobal = np.argmax(YTestGlobal, axis=1)

    if param["Mode"] == "CNN_Nature":
        hyperparameters_to_optimize = {
            "kernel": hp.choice("kernel", [2, 3, 4]),
            "filter": hp.choice("filter", [16, 32, 64, 128]),
            "filter2": hp.choice("filter2", [16, 32, 64, 128]),
            "batch": hp.choice("batch", [32, 64, 128, 256, 512]),
            "learning_rate": hp.uniform("learning_rate", 0.0001, 0.01),
            "epoch": param["epoch"],
        }
    elif param["Mode"] == "CNN2":
        hyperparameters_to_optimize = {
            "kernel": hp.choice("kernel", [2, 3, 4]),
            "batch": hp.choice("batch", [32, 64, 128, 256, 512]),
            "dropout1": hp.uniform("dropout1", 0, 1),
            "dropout2": hp.uniform("dropout2", 0, 1),
            "learning_rate": hp.uniform("learning_rate", 0.0001, 0.001),
            "epoch": param["epoch"],
        }
    else:
        raise ValueError(f"Unsupported Mode: {param['Mode']}")

    attack_label = param["attack_label"]
    Mode = param["Mode"]

    Name = os.path.join(
        param["dir"],
        "res_" + str(int(param["Max_A_Size"])) + "x" + str(int(param["Max_B_Size"])),
    )
    if param.get("No_0_MI"):
        Name = Name + "_No_0_MI"
    if param["mutual_info"]:
        Name = Name + "_MI"
    else:
        Name = Name + "_Mean"
    if param.get("enhanced_dataset") and param["enhanced_dataset"] != "None":
        Name = Name + "_" + str(param["enhanced_dataset"]).upper()
    Name = Name + "_" + Mode + ".csv"

    trials = Trials()
    fmin(
        hyperopt_fcn,
        hyperparameters_to_optimize,
        trials=trials,
        algo=tpe.suggest,
        max_evals=int(param["hyper_opt_evals"]),
    )

    print("done! Results saved to:", Name)
    return 1
