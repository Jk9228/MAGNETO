import argparse
import csv
import os
import pandas as pd


def fix(f):
    a = list(f["TN_val"])
    b = list(f["FP_val"])
    c = list(f["FN_val"])
    d = list(f["TP_val"])
    f["TN_val"] = list(d)
    f["TP_val"] = list(a)
    f["FP_val"] = list(c)
    f["FN_val"] = list(b)
    return f


def fix_test(f):
    a = list(f["TN_test"])
    b = list(f["FP_test"])
    c = list(f["FN_test"])
    d = list(f["TP_test"])
    f["TN_test"] = list(d)
    f["TP_test"] = list(a)
    f["FP_test"] = list(c)
    f["FN_test"] = list(b)
    return f


def compute_metrics(cm):
    tp = cm[0][0]
    fn = cm[0][1]
    fp = cm[1][0]
    tn = cm[1][1]
    attacks = tp + fn
    normals = fp + tn
    OA = (tp + tn) / (attacks + normals)
    AA = ((tp / attacks) + (tn / normals)) / 2
    P = tp / (tp + fp)
    R = tp / (tp + fn)
    F1 = 2 * ((P * R) / (P + R))
    FAR = fp / (fp + tn)
    TPR = tp / (tp + fn)
    return [OA, AA, P, R, F1, FAR, TPR]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Recompute evaluation metrics on a MAGNETO result CSV")
    parser.add_argument("csv_path", help="Path to res_*.csv file")
    parser.add_argument("--swap-labels", action="store_true", help="Swap class 0 and class 1 before computing metrics")
    args = parser.parse_args()

    with open(args.csv_path, 'r') as file:
        f = pd.DataFrame(list(csv.DictReader(file)))

    elapsed = f["time"]
    del f["time"]
    f = f.astype(float)

    if args.swap_labels:
        f = fix(f)
        f = fix_test(f)

    cm_val = [[f["TP_val"], f["FN_val"]], [f["FP_val"], f["TN_val"]]]
    r_val = compute_metrics(cm_val)
    f["OA_val"], f["P_val"], f["R_val"], f["F1_val"], f["FAR_val"], f["TPR_val"] = (
        r_val[0], r_val[2], r_val[3], r_val[4], r_val[5], r_val[6]
    )

    cm_test = [[f["TP_test"], f["FN_test"]], [f["FP_test"], f["TN_test"]]]
    r_test = compute_metrics(cm_test)
    f["OA_test"], f["P_test"], f["R_test"], f["F1_test"], f["FAR_test"], f["TPR_test"] = (
        r_test[0], r_test[2], r_test[3], r_test[4], r_test[5], r_test[6]
    )

    f["time"] = elapsed
    base, ext = os.path.splitext(args.csv_path)
    out_path = f"{base}_recomputed{ext}"
    f.to_csv(out_path, index=False)
    print("Saved recomputed results to:", out_path)
