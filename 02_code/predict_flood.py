"""
General hourly flood-depth prediction from CombiPrecip with a trained CNN.
Everything case-specific (DEM, weights, rain file, domain, names) comes from the command line,
so the same script works for Bellinzona, Zell or any other case.

Example:
  python predict_flood.py \
      --dem     /storage/.../01_data/dem/Bellinzona_2m_sce.dem \
      --weights /storage/.../03_models/final/Bellinzona_model_final.h5 \
      --nc      /storage/.../01_data/Combiprecip_input/CPC_21219_5.nc \
      --start 2022-05-05T12:05:00 --end 2022-05-05T22:00:00 \
      --domain 2717970.154 2727967.065 1111970.236 1122996.729 \
      --stats mean max p95 \
      --out_dir /storage/.../05_predictions/combiprecip_domain \
      --prefix Bellinzona --suffix _cum
"""
import os, sys, time, pickle, argparse, requests
import numpy as np, pandas as pd, xarray as xr
import matplotlib
matplotlib.use("Agg")                       # no display on the cluster
import matplotlib.pyplot as plt
from io import BytesIO
from PIL import Image
from matplotlib.colors import ListedColormap, BoundaryNorm


# ================================================================ arguments
ap = argparse.ArgumentParser(description="Hourly flood maps from CombiPrecip + trained CNN")
# case
ap.add_argument("--dem", required=True, help="DEM (.dem, ESRI ASCII) the model predicts on")
ap.add_argument("--weights", required=True, help="trained model weights (.h5)")
ap.add_argument("--nc", required=True, help="CombiPrecip NetCDF")
ap.add_argument("--start", required=True, help="first 5-min timestamp, e.g. 2022-05-05T12:05:00")
ap.add_argument("--end", required=True, help="last 5-min timestamp, e.g. 2022-05-05T22:00:00")
ap.add_argument("--domain", nargs=4, type=float, required=True,
                metavar=("XMIN", "XMAX", "YMIN", "YMAX"), help="rain box in LV95 (EPSG:2056)")
ap.add_argument("--stats", nargs="+", default=["mean"],
                help="mean max min median p95 p99 p99.9 (one or more)")
ap.add_argument("--out_dir", required=True)
ap.add_argument("--prefix", required=True, help="name in output files, e.g. Bellinzona")
ap.add_argument("--suffix", default="", help="optional file ending, e.g. _cum")
ap.add_argument("--var", default="precip", help="variable name in the NetCDF")
ap.add_argument("--patch_file", default=None, help="optional saved patch locations (pickle/npy)")
# framework / training constants (same as training unless the model was trained differently)
ap.add_argument("--code_dir", default="/storage/homefs/ge24z347/SWF_deeplearning/02_code")
ap.add_argument("--patch", type=int, default=256)
ap.add_argument("--pad", type=int, default=640)
ap.add_argument("--pr_std", type=float, default=230.41)
ap.add_argument("--n_steps", type=int, default=20)
ap.add_argument("--xstd_max", type=float, default=2.88, help="max X_std seen in training (warning only)")
ap.add_argument("--batch", type=int, default=None, help="patches per model call (default 64 GPU / 32 CPU)")
ap.add_argument("--no_background", action="store_true", help="skip swisstopo background")
ap.add_argument("--mode", choices=["hourly", "cumulative"], default="hourly",
                help="hourly: one map per separate hour (12 steps). "
                     "cumulative: one map every 5 min, rain from START up to that step "
                     "(at most n_steps, i.e. the last 100 min)")
ap.add_argument("--max_steps", type=int, default=None,
                help="cumulative mode: longest rain series given to the model. "
                     "Default = n_steps (as in training). 0 = no limit (whole event since START; "
                     "experimental, longer than anything seen in training)")
A = ap.parse_args()

sys.path.insert(0, A.code_dir)
import tensorflow as tf
import auxilary_functions as af, model_architecture

for g in tf.config.list_physical_devices('GPU'):
    tf.config.experimental.set_memory_growth(g, True)
GPUS = tf.config.list_physical_devices('GPU')
P, PAD = A.patch, A.pad
B = A.batch or (64 if GPUS else 32)


# ================================================================ terrain + model
def _load_patch_file(path):
    """Patch corners saved earlier: (N,2) [h,w] or (N,6) [h1,w1,h2,w2,h4,w4]."""
    try:
        with open(path, "rb") as f:
            c = pickle.load(f)
    except Exception:
        c = np.load(path, allow_pickle=True)
    c = np.asarray(c).astype(int)
    if c.ndim != 2 or c.shape[1] not in (2, 6):
        raise ValueError(f"unexpected patch array shape {c.shape} in {path}")
    if c.shape[1] == 2:
        c = np.column_stack((c, af.multi_scale_patches(c, P, 1, 2),
                             af.multi_scale_patches(c, P, 1, 4))).astype(int)
    return c


def setup():
    t = time.time()
    dem = af.pad_dem(af.load_dem(A.dem), PAD, 4)
    mask = (dem != -9999).astype(np.float32)
    feat = lambda d, m: np.stack((d, *af.features(d, m)[:5]), axis=2)
    d2, m2 = af.lower_res_inputs(dem, mask, 2)
    d4, m4 = af.lower_res_inputs(dem, mask, 4)

    if A.patch_file:
        c = _load_patch_file(A.patch_file)
        print(f"Patch locations read from {A.patch_file}")
    else:
        xy = np.array([[h, w] for h in range(PAD-P, mask.shape[0]-PAD, 128)
                       for w in range(PAD-P, mask.shape[1]-PAD, 128)
                       if mask[h:h+P, w:w+P].sum() >= 0.1*P*P])
        c = np.column_stack((xy, af.multi_scale_patches(xy, P, 1, 2),
                             af.multi_scale_patches(xy, P, 1, 4))).astype(int)
        print("Patch locations computed from the DEM mask")
    X1, X2, X4 = feat(dem, mask), feat(d2, m2), feat(d4, m4)

    mm = af.minmax_normalization
    I1 = np.stack([mm(mask[j[0]:j[0]+P, j[1]:j[1]+P], X1[j[0]:j[0]+P, j[1]:j[1]+P]) for j in c]).astype(np.float32)
    I2 = np.stack([mm(m2[j[2]:j[2]+P, j[3]:j[3]+P],   X2[j[2]:j[2]+P, j[3]:j[3]+P]) for j in c]).astype(np.float32)
    I4 = np.stack([mm(m4[j[4]:j[4]+P, j[5]:j[5]+P],   X4[j[4]:j[4]+P, j[5]:j[5]+P]) for j in c]).astype(np.float32)
    S = np.zeros(mask.shape)
    for j in c:
        S[j[0]:j[0]+P, j[1]:j[1]+P] += 1

    shp = [P, P, X1.shape[-1]]
    model = model_architecture.build_cnn(shp, shp, shp, [None, 1], (1,), [4, 4],
                                         tf.keras.initializers.glorot_normal, 'zeros',
                                         tf.nn.leaky_relu, None, [2, 2], 0.5)
    model.load_weights(A.weights)

    hdr = {k.lower(): float(v) for k, v in (l.split() for l in open(A.dem).readlines()[:6])}
    nr, nc = int(hdr['nrows']), int(hdr['ncols'])
    ext = (hdr['xllcorner'], hdr['xllcorner'] + nc*hdr['cellsize'],
           hdr['yllcorner'], hdr['yllcorner'] + nr*hdr['cellsize'])
    bg = None
    if not A.no_background:
        try:                                # compute nodes may have no internet
            r = requests.get("https://wms.geo.admin.ch/", timeout=20, params={
                "SERVICE": "WMS", "REQUEST": "GetMap", "VERSION": "1.3.0",
                "LAYERS": "ch.swisstopo.swisstlm3d-karte-grau",
                "BBOX": f"{ext[0]},{ext[2]},{ext[1]},{ext[3]}", "CRS": "EPSG:2056",
                "WIDTH": int((ext[1]-ext[0])/2), "HEIGHT": int((ext[3]-ext[2])/2), "FORMAT": "image/png"})
            bg = Image.open(BytesIO(r.content))
        except Exception:
            print("swisstopo background not available (maps without background)")

    print(f"Setup done in {time.time()-t:.0f} s: {len(c)} patches, batch size {B}, GPUs: {len(GPUS)}")
    return dict(mask=mask, I1=I1, I2=I2, I4=I4, S=S, c=c, model=model,
                nr=nr, nc=nc, ext=ext, bg=bg)


# ================================================================ rain series
def domain_series(stat):
    xmin, xmax, ymin, ymax = A.domain
    with xr.open_dataset(A.nc) as ds:
        pr = ds[A.var].sel(time=slice(A.start, A.end))
        ysl = slice(ymax, ymin) if pr.y[0] > pr.y[-1] else slice(ymin, ymax)
        box = pr.sel(x=slice(xmin, xmax), y=ysl)
        if box.sizes["x"] == 0 or box.sizes["y"] == 0:      # box smaller than a 1-km cell
            box = pr.sel(x=[(xmin + xmax) / 2], y=[(ymin + ymax) / 2], method="nearest")
        box = box.load()
    box = box.where(~np.isinf(box), 0.0)                     # undetect (inf) = no rain = 0

    dims = ("x", "y")
    if stat in ("mean", "max", "min", "median"):
        s = getattr(box, stat)(dim=dims, skipna=True)
    elif stat.startswith("p"):
        s = box.quantile(float(stat[1:]) / 100, dim=dims, skipna=True)
    else:
        raise ValueError("stat must be mean, max, min, median, p95, p99 or p99.9")
    print(f"[{stat}] {box.sizes['x']} x {box.sizes['y']} CombiPrecip cells used")
    return pd.Series(s.values, index=pd.to_datetime(s.time.values)).sort_index()


# ================================================================ prediction
def predict(Z, row, x_std):
    c = Z["c"]
    y = np.zeros(Z["mask"].shape)
    for b in range(0, len(c), B):
        k = len(c[b:b+B])
        X = [Z["I1"][b:b+B], Z["I2"][b:b+B], Z["I4"][b:b+B],
             np.tile(row, (k, 1)).astype(np.float32), np.full((k, 1), x_std, np.float32)]
        pred = Z["model"](X, training=False).numpy().reshape(k, P, P)
        for i, j in enumerate(c[b:b+k]):
            y[j[0]:j[0]+P, j[1]:j[1]+P] += pred[i]
    S = Z["S"]
    y[S > 0] /= S[S > 0]
    return y


def run(Z, stat):
    s = domain_series(stat)
    os.makedirs(A.out_dir, exist_ok=True)
    tag = stat.replace(".", "")
    s.rename(f"{tag}_mmh").to_csv(f"{A.out_dir}/combiprecip_series_{A.prefix}_{tag}.csv")

    cmap = ListedColormap(["#e0f3db","#ccebc5","#a8ddb5","#7dccc4","#4fb3d3","#2c8ebe","#08599e","#5f2c97"])
    cmap.set_under((1, 1, 1, 0)); cmap.set_bad((1, 1, 1, 0))
    norm = BoundaryNorm([0.1, 0.3, 0.5, 1, 1.5, 2, 2.5, 3], cmap.N, extend="max")
    ext, nr, nc = Z["ext"], Z["nr"], Z["nc"]

    if A.mode == "hourly":                  # separate hours, 12 steps each
        windows = [s.iloc[h*12:(h+1)*12] for h in range(len(s) // 12)]
    else:                                   # every 5 min, rain since START (max L steps)
        L = A.n_steps if A.max_steps is None else (A.max_steps or len(s))
        windows = [s.iloc[max(0, i + 1 - L): i + 1] for i in range(len(s))]
        if len(s) > L:
            print(f"note: event has {len(s)} steps > {L}; from step {L+1} on "
                  f"only the last {L} steps ({L*5} min) are given to the model")
        if L > A.n_steps:
            print(f"EXPERIMENTAL: rain series up to {L} steps ({L*5} min); "
                  f"the model was trained with at most {A.n_steps} steps ({A.n_steps*5} min)")

    n = 0
    for win in windows:
        t0, t1 = win.index[0], win.index[-1]
        if (t1 - t0 != pd.Timedelta(minutes=5*(len(win)-1))) or win.isna().any():
            print(f"skip window ending {t1}: missing or NaN timesteps")
            continue
        stamp = f"{t1:%Y_%m_%d_%H}UTC" if A.mode == "hourly" else f"{t1:%Y_%m_%d_%H%M}UTC"
        name = f"wd_{A.prefix}_{stamp}_{tag}{A.suffix}"
        rain = win.values.astype(float)
        row = np.full(max(A.n_steps, len(rain)), -9999.0); row[:len(rain)] = rain
        if len(rain) > A.n_steps:
            warn_len = f"  [{len(rain)} steps > training {A.n_steps}]"
        else:
            warn_len = ""
        x_std = rain.sum() / A.pr_std
        warn = f"  <-- outside training range (max {A.xstd_max})" if x_std > A.xstd_max else ""

        t = time.time()
        try:
            y = predict(Z, row, x_std)
        except Exception as e:
            if len(row) > A.n_steps:
                sys.exit(f"\nThe model does not accept a rain series of {len(row)} steps "
                         f"(it needs exactly {A.n_steps}). Use --max_steps {A.n_steps} or remove --max_steps.\n"
                         f"Original error: {e}")
            raise
        warn += warn_len
        with open(f"{A.out_dir}/{name}.pkl", "wb") as f:
            pickle.dump(y, f)
        depth = np.where(Z["mask"][PAD:PAD+nr, PAD:PAD+nc] == 1, y[PAD:PAD+nr, PAD:PAD+nc], np.nan)

        fig, ax = plt.subplots(figsize=(10, 8))
        if Z["bg"] is not None:
            ax.imshow(Z["bg"], extent=ext)
        im = ax.imshow(depth, cmap=cmap, norm=norm, extent=ext, interpolation="nearest")
        plt.colorbar(im, ax=ax, label="Water depth (m)", extend="max")
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
        ax.set_xlabel("E (LV95, m)"); ax.set_ylabel("N (LV95, m)")
        ax.set_title(f"{A.prefix} — predicted flood depth "
                     f"{t0 - pd.Timedelta('5min'):%Y-%m-%d %H:%M}–{t1:%H:%M} UTC "
                     f"({stat}, {rain.sum()/12:.1f} mm)")
        fig.savefig(f"{A.out_dir}/{name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        n += 1
        print(f"{name}: peak {rain.max():.1f} mm/h, total {rain.sum()/12:.1f} mm, "
              f"X_std = {x_std:.2f}{warn}  ({time.time()-t:.1f} s)", flush=True)

    if A.mode == "hourly" and len(s) % 12:
        print(f"note: last {len(s) % 12} steps did not fill a full hour and were not used")
    print(f"[{stat}] {n} maps written to {A.out_dir}")


if __name__ == "__main__":
    t_all = time.time()
    print(f"Case {A.prefix}: DEM {A.dem}\n  weights {A.weights}\n  rain {A.nc} ({A.start} -> {A.end})")
    Z = setup()                             # once, reused for every statistic
    for stat in A.stats:
        run(Z, stat)
    print(f"All done in {(time.time()-t_all)/60:.1f} min")
