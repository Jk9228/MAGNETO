import json
import math
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA, KernelPCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.manifold import TSNE

try:
    from Dataset2Image.lib.MinRect import minimum_bounding_rectangle
    from Dataset2Image.lib.ConvPixel import ConvPixel
except ImportError:
    from lib.MinRect import minimum_bounding_rectangle
    from lib.ConvPixel import ConvPixel

plt.rcParams.update({'font.size': 14})


def find_duplicate(zp):
    dup = {}
    for i in range(len(zp[0, :])):
        for j in range(i + 1, len(zp[0])):
            if int(zp[0, i]) == int(zp[0, j]) and int(zp[1, i]) == int(zp[1, j]):
                dup.setdefault(str(zp[0, i]) + "-" + str(zp[1, i]), {i}).add(j)
    total = 0
    for ind in dup.keys():
        total = total + (len(dup[ind]) - 1)
    return total


def dataset_with_best_duplicates(X, y, zp):
    X = X.transpose()
    dup = {}
    for i in range(len(zp[0, :])):
        for j in range(i + 1, len(zp[0])):
            if int(zp[0, i]) == int(zp[0, j]) and int(zp[1, i]) == int(zp[1, j]):
                dup.setdefault(str(zp[0, i]) + "-" + str(zp[1, i]), {i}).add(j)

    toDelete = []
    for index in dup.keys():
        candidates = sorted(list(dup[index]))
        x_new = X[:, candidates]
        mi = mutual_info_classif(x_new, y, random_state=42)
        best_idx = int(np.argmax(mi))
        keep_feat = candidates[best_idx]
        for feat_idx in candidates:
            if feat_idx != keep_feat:
                toDelete.append(int(feat_idx))

    toDelete = sorted(set(toDelete))
    if toDelete:
        X = np.delete(X, toDelete, axis=1)
        zp = np.delete(zp, toDelete, axis=1)
    return X.transpose(), zp, toDelete


def count_model_col(rotatedData, Q, r1, r2, params=None):
    tot = []
    for f in range(r1 - 1, r2):
        A = int(f * 2 / 3)
        B = f
        xp = np.round(
            1 + (A * (rotatedData[0, :] - min(rotatedData[0, :])) / (max(rotatedData[0, :]) - min(rotatedData[0, :])))
        )
        yp = np.round(
            1 + (-B) * (rotatedData[1, :] - max(rotatedData[1, :])) / (max(rotatedData[1, :]) - min(rotatedData[1, :]))
        )
        zp = np.array([xp, yp])
        A = int(max(xp))
        B = int(max(yp))

        dup_count = str(find_duplicate(zp))
        print("Collisions: " + dup_count)
        tot.append([A, B, dup_count])
        a = ConvPixel(Q["data"][:, 0], zp[0], zp[1], A, B)
        plt.figure()
        plt.imshow(a, cmap="gray")
        if params is not None:
            plt.savefig(os.path.join(params["dir"], f"{A}x{B}.png"))
        else:
            plt.savefig(f"{A}.png")
        plt.close()

    if params is not None:
        pd.DataFrame(tot, columns=["indexA", "indexB", "collisions"]).to_csv(
            os.path.join(params["dir"], "Collisionmezzi.csv"), index=False
        )
    else:
        pd.DataFrame(tot, columns=["indexA", "indexB", "collisions"]).to_csv("Collision.csv", index=False)


def Cart2Pixel(Q=None, A=None, B=None, dynamic_size=False, mutual_info=False, only_model=False, params=None):
    if A is not None:
        A = A - 1
    if B is not None:
        B = B - 1

    os.makedirs(params["dir"], exist_ok=True)

    feat_cols = ["col-" + str(i + 1) for i in range(Q["data"].shape[1])]
    df = pd.DataFrame(Q["data"], columns=feat_cols)
    if Q["method"] == 'pca':
        pca = PCA(n_components=2, random_state=params.get("seed", 180))
        Y = pca.fit_transform(df)
    elif Q["method"] == 'tSNE':
        perplexity = min(30, max(2, len(df) - 1))
        tsne = TSNE(n_components=2, method="exact", perplexity=perplexity, random_state=params.get("seed", 180))
        Y = tsne.fit_transform(df)
    elif Q["method"] == 'kpca':
        kpca = KernelPCA(n_components=2, kernel='linear')
        Y = kpca.fit_transform(df)
    else:
        raise ValueError(f"Unsupported dimensionality reduction method: {Q['method']}")

    x = Y[:, 0]
    y = Y[:, 1]
    n, n_sample = Q["data"].shape

    plt.figure()
    plt.scatter(x, y)
    bbox = minimum_bounding_rectangle(Y)
    plt.fill(bbox[:, 0], bbox[:, 1], alpha=0.2)

    # rotation (using ndarray @ instead of removed np.matrix / np.asmatrix)
    dx = bbox[1, 0] - bbox[0, 0]
    grad = (bbox[1, 1] - bbox[0, 1]) / (dx if abs(dx) > 1e-12 else 1e-12)
    theta = np.arctan(grad)
    R = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
    bboxMatrix = np.asarray(bbox)
    zrect = (R @ bboxMatrix.T).T
    plt.fill(zrect[:, 0], zrect[:, 1], alpha=0.2)

    coord = np.array([x, y])
    rotatedData = R @ coord

    plt.scatter(rotatedData[0, :], rotatedData[1, :])
    plt.axis('square')
    plt.savefig(os.path.join(params["dir"], "feature_projection.png"))
    plt.close()

    # find exact coordinate duplicates
    for i in range(len(rotatedData[0, :])):
        for j in range(i + 1, len(rotatedData[0])):
            if rotatedData[0, i] == rotatedData[0, j] and rotatedData[1, i] == rotatedData[1, j]:
                print("duplicate:" + str(i) + " " + str(j))

    # nearest point
    min_dist = np.inf
    min_p1 = 0
    min_p2 = 0
    for p1 in range(n):
        for p2 in range(p1 + 1, n):
            d = (rotatedData[0, p1] - rotatedData[0, p2]) ** 2 + (rotatedData[1, p1] - rotatedData[1, p2]) ** 2
            if min_dist > d > 0 and p1 != p2:
                min_p1 = p1
                min_p2 = p2
                min_dist = d

    dmin = np.linalg.norm(rotatedData[:, min_p1] - rotatedData[:, min_p2])
    rec_x_axis = abs(zrect[0, 0] - zrect[1, 0])
    rec_y_axis = abs(zrect[1, 1] - zrect[2, 1])
    if only_model:
        count_model_col(rotatedData, Q, 5, 50, params)

    if dynamic_size and dmin > 0:
        precision_old = math.sqrt(2)
        A = math.ceil(rec_x_axis * precision_old / dmin)
        B = math.ceil(rec_y_axis * precision_old / dmin)
        print("Dynamic [A:" + str(A) + " ; B:" + str(B) + "]")
        if A > Q["max_A_size"] or B > Q["max_B_size"]:
            precision = precision_old * (Q["max_A_size"] / A) * (Q["max_B_size"] / B)
            A = math.ceil(rec_x_axis * precision / dmin)
            B = math.ceil(rec_y_axis * precision / dmin)

    # cartesian coordinates to pixels
    x_span = max(rotatedData[0, :]) - min(rotatedData[0, :])
    y_span = max(rotatedData[1, :]) - min(rotatedData[1, :])
    x_span = x_span if abs(x_span) > 1e-12 else 1.0
    y_span = y_span if abs(y_span) > 1e-12 else 1.0

    xp = np.round(1 + (A * (rotatedData[0, :] - min(rotatedData[0, :])) / x_span))
    yp = np.round(1 + (-B) * (rotatedData[1, :] - max(rotatedData[1, :])) / y_span)

    cut = params.get("cut")
    if cut is not None and len(xp) > 59:
        xp[59] = cut
    zp = np.array([xp, yp])
    A = int(max(xp))
    B = int(max(yp))

    print("Collisions: " + str(find_duplicate(zp)))

    images = []
    toDelete = []
    name = "_" + str(int(A)) + 'x' + str(int(B))
    if params.get("No_0_MI"):
        name = name + "_No_0_MI"
    if mutual_info:
        Q["data"], zp, toDelete = dataset_with_best_duplicates(Q["data"], Q["y"], zp)
        name = name + "_MI"
    else:
        name = name + "_Mean"
    if cut is not None:
        name = name + "_Cut" + str(cut)

    image_model = {
        "xp": [float(v) for v in zp[0].tolist()],
        "yp": [float(v) for v in zp[1].tolist()],
        "A": int(A),
        "B": int(B),
        "custom_cut": cut,
        "toDelete": [int(v) for v in toDelete],
    }
    with open(os.path.join(params["dir"], "model" + name + ".json"), "w") as f:
        json.dump(image_model, f)

    if only_model:
        sample_img = ConvPixel(Q["data"][:, 0], zp[0], zp[1], A, B)
        plt.figure()
        plt.imshow(sample_img, cmap="gray")
        plt.savefig(os.path.join(params["dir"], f"sample{name}.png"))
        plt.close()
    else:
        sample_img = ConvPixel(Q["data"][:, 0], zp[0], zp[1], A, B, index=0)
        plt.figure()
        plt.imshow(sample_img, cmap="gray")
        plt.savefig(os.path.join(params["dir"], f"sample{name}.png"))
        plt.close()

        if cut is not None:
            images = [
                ConvPixel(Q["data"][:, idx], zp[0], zp[1], A, B, custom_cut=cut - 1, index=idx)
                for idx in range(0, n_sample)
            ]
        else:
            images = [
                ConvPixel(Q["data"][:, idx], zp[0], zp[1], A, B, index=idx)
                for idx in range(0, n_sample)
            ]

        filename = os.path.join(params["dir"], "train" + name + ".pickle")
        with open(filename, 'wb') as f_myfile:
            pickle.dump(images, f_myfile)

    return images, image_model, toDelete
