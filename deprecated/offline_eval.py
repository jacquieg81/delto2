import numpy as np
import scipy.io


def tansig(x):
    return np.tanh(x)


def load_npz_weights(npz_path):
    d = np.load(npz_path, allow_pickle=True)
    W1 = np.asarray(d["arr_0"], dtype=np.float32)
    b1 = np.asarray(d["arr_1"], dtype=np.float32).reshape(-1)
    W2 = np.asarray(d["arr_2"], dtype=np.float32)
    b2 = np.asarray(d["arr_3"], dtype=np.float32).reshape(-1)
    delays = np.asarray(d["arr_6"]).astype(int).reshape(-1).tolist()
    return W1, b1, W2, b2, delays


def build_tapped_features_from_Xs(Xs_2xN, delays):
    Xs = np.asarray(Xs_2xN, dtype=np.float32)
    N = Xs.shape[1]
    maxD = int(max(delays))

    feats = []
    for t in range(maxD, N):
        parts = [Xs[:, t - dly] for dly in delays]   # each (2,)
        feats.append(np.concatenate(parts, axis=0))  # (30,)
    return np.stack(feats, axis=1)  # (30, N-maxD)


def _as_flat(a):
    return np.asarray(a, dtype=np.float32).reshape(-1)


def _get_settings_struct(process_settings):
    """
    SciPy loadmat can return:
      - a dict (already simplified)
      - a numpy void / mat_struct-like
      - a list/tuple with one element
    This normalizes to a python mapping-like object.
    """
    if isinstance(process_settings, (list, tuple)):
        if len(process_settings) != 1:
            raise ValueError(f"Expected 1 processSettings entry, got {len(process_settings)}")
        return process_settings[0]
    return process_settings


def _keys_of_struct(s):
    if isinstance(s, dict):
        return list(s.keys())
    # mat_struct often exposes _fieldnames
    if hasattr(s, "_fieldnames"):
        return list(s._fieldnames)
    # numpy void: dtype.names
    if hasattr(s, "dtype") and getattr(s.dtype, "names", None):
        return list(s.dtype.names)
    return []


def _get_field(s, name):
    if isinstance(s, dict):
        return s[name]
    if hasattr(s, name):
        return getattr(s, name)
    if hasattr(s, "dtype") and s.dtype.names and name in s.dtype.names:
        return s[name]
    raise KeyError(name)


def mapminmax_apply(x, settings):
    """
    x: (n,) or (n,N)
    settings: mapminmax processSettings struct in either:
      - xmin/xmax/ymin/ymax
      - xoffset/gain/ymin (and maybe ymax)
    """
    keys = set(_keys_of_struct(settings))

    if {"xmin", "xmax", "ymin", "ymax"}.issubset(keys):
        xmin = _as_flat(_get_field(settings, "xmin"))
        xmax = _as_flat(_get_field(settings, "xmax"))
        ymin = float(_as_flat(_get_field(settings, "ymin"))[0])
        ymax = float(_as_flat(_get_field(settings, "ymax"))[0])

        if x.ndim == 2:
            xmin = xmin[:, None]
            xmax = xmax[:, None]

        denom = (xmax - xmin)
        denom = np.where(np.abs(denom) < 1e-12, 1.0, denom)
        return (x - xmin) * ((ymax - ymin) / denom) + ymin

    # common internal representation
    if {"xoffset", "gain", "ymin"}.issubset(keys):
        xoffset = _as_flat(_get_field(settings, "xoffset"))
        gain = _as_flat(_get_field(settings, "gain"))
        ymin = _as_flat(_get_field(settings, "ymin"))

        # broadcast shapes
        if x.ndim == 2:
            xoffset = xoffset[:, None]
            gain = gain[:, None]
            ymin = ymin[:, None]

        return (x + xoffset) * gain + ymin

    raise ValueError(f"Unsupported mapminmax settings fields. Have keys: {sorted(keys)}")


def mapminmax_reverse(y, settings):
    keys = set(_keys_of_struct(settings))

    if {"xmin", "xmax", "ymin", "ymax"}.issubset(keys):
        xmin = _as_flat(_get_field(settings, "xmin"))
        xmax = _as_flat(_get_field(settings, "xmax"))
        ymin = float(_as_flat(_get_field(settings, "ymin"))[0])
        ymax = float(_as_flat(_get_field(settings, "ymax"))[0])

        if y.ndim == 2:
            xmin = xmin[:, None]
            xmax = xmax[:, None]

        denom = (ymax - ymin)
        denom = np.where(np.abs(denom) < 1e-12, 1.0, denom)
        return (y - ymin) * ((xmax - xmin) / denom) + xmin

    if {"xoffset", "gain", "ymin"}.issubset(keys):
        xoffset = _as_flat(_get_field(settings, "xoffset"))
        gain = _as_flat(_get_field(settings, "gain"))
        ymin = _as_flat(_get_field(settings, "ymin"))

        if y.ndim == 2:
            xoffset = xoffset[:, None]
            gain = gain[:, None]
            ymin = ymin[:, None]

        gain_safe = np.where(np.abs(gain) < 1e-12, 1.0, gain)
        return (y - ymin) / gain_safe - xoffset

    raise ValueError(f"Unsupported mapminmax settings fields. Have keys: {sorted(keys)}")


def mlp_with_proc(W1, b1, W2, b2, X, in_settings, out_settings):
    Xn = mapminmax_apply(X, in_settings)
    H = tansig(W1 @ Xn + b1[:, None])
    Yn = W2 @ H + b2[:, None]
    Y = mapminmax_reverse(Yn, out_settings)
    return Y


def main():
    npz_path = "torque_model_export_34.npz"
    golden_path = "golden_preparets_export.mat"
    runtime_v7_mat = "timedelaynet_j34_runtime_with_proc_v7.mat"  # your Option A file

    W1, b1, W2, b2, delays = load_npz_weights(npz_path)

    mat_g = scipy.io.loadmat(golden_path, simplify_cells=True)
    golden = mat_g["golden"]
    Xs = golden["Xs"]
    Yhat_matlab = golden["Yhat"]

    X = build_tapped_features_from_Xs(Xs, delays)

    mat_r = scipy.io.loadmat(runtime_v7_mat, simplify_cells=True)
    rt = mat_r["runtime"]

    in_ps = _get_settings_struct(rt["in_processSettings"])
    out_ps = _get_settings_struct(rt["out_processSettings"])

    # Print keys once so you can see what's in there
    print("Input mapminmax keys:", sorted(_keys_of_struct(in_ps)))
    print("Output mapminmax keys:", sorted(_keys_of_struct(out_ps)))

    Y_py = mlp_with_proc(W1, b1, W2, b2, X, in_ps, out_ps)

    maxD = int(max(delays))
    Yhat_aligned = np.asarray(Yhat_matlab, dtype=np.float32)[:, maxD:]

    diff = Y_py - Yhat_aligned
    print("Y_py shape:", Y_py.shape, "Yhat_aligned shape:", Yhat_aligned.shape)
    print("Max abs error:", float(np.max(np.abs(diff))))
    print("RMSE:", float(np.sqrt(np.mean(diff**2))))


if __name__ == "__main__":
    main()