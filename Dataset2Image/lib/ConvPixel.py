import numpy as np


def ConvPixel(FVec, xp, yp, A, B, base=1, custom_cut=None, index=0):
    FVec = np.asarray(FVec)
    n = len(FVec)
    M = np.ones([int(A), int(B)]) * base
    for j in range(0, n):
        M[int(xp[j]) - 1, int(yp[j]) - 1] = FVec[j]
    zp = np.array([xp, yp])

    dup = {}
    # find duplicate (colliding features at the same pixel)
    for i in range(len(zp[0, :])):
        for j in range(i + 1, len(zp[0])):
            if int(zp[0, i]) == int(zp[0, j]) and int(zp[1, i]) == int(zp[1, j]):
                dup.setdefault(str(zp[0, i]) + "-" + str(zp[1, i]), {i}).add(j)

    # When mutual_info=False (Mean mode), colliding features remain in zp and are averaged here.
    # When mutual_info=True (MI mode), colliding features were already filtered in Cart2Pixel, so dup is empty.
    for idx_key in dup.keys():
        x, y = idx_key.split("-")
        indices = list(dup[idx_key])
        M[int(float(x)) - 1, int(float(y)) - 1] = float(np.sum(FVec[indices])) / len(indices)

    if custom_cut is not None:
        if isinstance(custom_cut, int):
            M = np.delete(M, range(0, custom_cut), 0)
        else:
            M = np.delete(M, custom_cut, 0)
    return M.astype(np.float32)
