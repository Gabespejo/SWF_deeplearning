# -*- coding: utf-8 -*-
"""
CombiPrecip (5-min, mm/h) -> hourly flood maps for Zell with the trained CNN.

Example (terminal or Slurm job):
python run_cpc_Zell.py \
  --nc_path  /storage/homefs/ge24z347/SWF_deeplearning/01_data/Combiprecip_input/CPC_22125_5.nc \
  --shp_path /storage/homefs/ge24z347/SWF_deeplearning/01_data/catchment/geo_ezgg_2km_ge.shp \
  --id_field objectid --id_value 11143 \
  --start 2022-05-05T12:05:00 --end 2022-05-05T22:00:00 --stat mean
"""
import os, sys, time, pickle, argparse, requests
import matplotlib; matplotlib.use("Agg")          # no screen on compute nodes
import numpy as np, pandas as pd, xarray as xr, geopandas as gpd
import tensorflow as tf, matplotlib.pyplot as plt
from io import BytesIO
from PIL import Image
from matplotlib.colors import ListedColormap, BoundaryNorm

BASE = '/storage/homefs/ge24z347/SWF_deeplearning'
sys.path.insert(0, f'{BASE}/02_code')
import auxilary_functions as af, model_architecture

DEM_PATH = f'{BASE}/01_data/dem/Zell_2m_sce.dem'
WEIGHTS  = f'{BASE}/03_models/final/Zell_model_final.h5'
BG_FILE  = f'{BASE}/01_data/swisstopo_bg_Zell.png'   # saved once (compute nodes have no internet)
P, PAD, PR_STD, N_STEPS = 256, 640, 230.41, 20        # fixed by training

# use the CPUs Slurm gave us, and the GPU if there is one
_ncpu = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count()))
tf.config.threading.set_intra_op_parallelism_threads(_ncpu)
tf.config.threading.set_inter_op_parallelism_threads(2)
GPUS = tf.config.list_physical_devices('GPU')
B = 64 if GPUS else 32                                 # patches per model call
print(f"GPU: {GPUS}  |  CPU threads: {_ncpu}  |  batch: {B}", flush=True)


def _setup():
    dem = af.pad_dem(af.load_dem(DEM_PATH), PAD, 4)
    mask = (dem != -9999).astype(np.float32)
    feat = lambda d, m: np.stack((d, *af.features(d, m)[:5]), axis=2)
    d2, m2 = af.lower_res_inputs(dem, mask, 2)
    d4, m4 = af.lower_res_inputs(dem, mask, 4)
    xy = np.array([[h, w] for h in range(PAD-P, mask.shape[0]-PAD, 128)
                   for w in range(PAD-P, mask.shape[1]-PAD, 128)
                   if mask[h:h+P, w:w+P].sum() >= 0.1*P*P])
    c = np.column_stack((xy, af.multi_scale_patches(xy, P, 1, 2),
                         af.multi_scale_patches(xy, P, 1, 4))).astype(int)
    X1, X2, X4 = feat(dem, mask), feat(d2, m2), feat(d4, m4)

    # terrain patches: cut + normalised ONCE, reused for every hour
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
    model.load_weights(WEIGHTS)

    hdr = {k.lower(): float(v) for k, v in (l.split() for l in open(DEM_PATH).readlines()[:6])}
    nr, nc = int(hdr['nrows']), int(hdr['ncols'])
    ext = (hdr['xllcorner'], hdr['xllcorner'] + nc*hdr['cellsize'],
           hdr['yllcorner'], hdr['yllcorner'] + nr*hdr['cellsize'])

    bg = None
    if os.path.exists(BG_FILE):
        bg = Image.open(BG_FILE)
    else:                                     # works only where there is internet (login node)
        try:
            r = requests.get("https://wms.geo.admin.ch/", timeout=60, params={
                "SERVICE": "WMS", "REQUEST": "GetMap", "VERSION": "1.3.0",
                "LAYERS": "ch.swisstopo.swisstlm3d-karte-grau",
                "BBOX": f"{ext[0]},{ext[2]},{ext[1]},{ext[3]}", "CRS": "EPSG:2056",
                "WIDTH": int((ext[1]-ext[0])/2), "HEIGHT": int((ext[3]-ext[2])/2), "FORMAT": "image/png"})
            bg = Image.open(BytesIO(r.content)); bg.save(BG_FILE)
        except Exception:
            print("swisstopo background not available -> plotting without it", flush=True)

    return dict(mask=mask, I1=I1, I2=I2, I4=I4, S=S, c=c, model=model,
                nr=nr, nc=nc, ext=ext, bg=bg)


def _catchment_series(nc_path, shp_path, start, end, stat, id_field, id_value, var):
    """Spatial statistic of the CombiPrecip rate (mm/h) over the catchment bounding box, per 5-min step."""
    gdf = gpd.read_file(shp_path).to_crs("EPSG:2056")
    if id_field is not None:
        gdf = gdf[gdf[id_field] == id_value]
        if gdf.empty:
            raise ValueError(f"No polygon with {id_field} == {id_value}")
    geom = gdf.geometry.union_all()
    xmin, ymin, xmax, ymax = geom.bounds

    pr = xr.open_dataset(nc_path)[var].sel(time=slice(start, end))
    ysl = slice(ymax, ymin) if pr.y[0] > pr.y[-1] else slice(ymin, ymax)
    box = pr.sel(x=slice(xmin, xmax), y=ysl)
    if box.sizes["x"] == 0 or box.sizes["y"] == 0:          # catchment smaller than a 1-km cell
        box = pr.sel(x=[geom.centroid.x], y=[geom.centroid.y], method="nearest")
    box = box.where(~np.isinf(box), 0.0)                     # undetect (inf) = no rain = 0

    dims = ("x", "y")
    if stat in ("mean", "max", "min", "median"):
        s = getattr(box, stat)(dim=dims, skipna=True)
    elif stat.startswith("p"):                               # 'p95', 'p99', 'p99.9'
        s = box.quantile(float(stat[1:]) / 100, dim=dims, skipna=True)
    else:
        raise ValueError("stat must be mean, max, min, median, p95, p99 or p99.9")
    print(f"{box.sizes['x']} x {box.sizes['y']} CombiPrecip cells used", flush=True)
    return pd.Series(s.values, index=pd.to_datetime(s.time.values)).sort_index()


def _predict(Z, row, x_std):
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


def run_combiprecip_hourly(nc_path, shp_path, start, end, stat="mean",
                           id_field=None, id_value=None, var="precip",
                           out_dir=f"{BASE}/05_predictions/combiprecip_steps", window=12,
                           cumulative=False):
    """window = 5-min steps fed to the model for each map, ending at every full hour
    (12 = only that hour; up to 20 = that hour + up to 40 min of rain before it).
    cumulative=True (EXPERIMENTAL): each map gets ALL the rain from `start` up to that hour
    (12, 24, 36, ... steps). Longer than any training event -> the model extrapolates."""
    if not cumulative and not 12 <= window <= N_STEPS:
        raise ValueError(f"window must be between 12 and {N_STEPS} steps")
    t_start = time.time()
    Z = _setup()
    print(f"Setup done: {len(Z['c'])} patches ({time.time()-t_start:.0f} s)", flush=True)
    s = _catchment_series(nc_path, shp_path, start, end, stat, id_field, id_value, var)
    os.makedirs(out_dir, exist_ok=True)
    tag = stat.replace(".", "")
    s.rename(f"{tag}_mmh").to_csv(f"{out_dir}/combiprecip_series_{tag}.csv")

    cmap = ListedColormap(["#e0f3db","#ccebc5","#a8ddb5","#7dccc4","#4fb3d3","#2c8ebe","#08599e","#5f2c97"])
    cmap.set_under((1, 1, 1, 0)); cmap.set_bad((1, 1, 1, 0))
    norm = BoundaryNorm([0.1, 0.3, 0.5, 1, 1.5, 2, 2.5, 3], cmap.N, extend="max")
    ext, nr, nc = Z["ext"], Z["nr"], Z["nc"]

    n_done = 0
    w = 12 if cumulative else window
    ends = [t for t in s.index if t.minute == 0 and t - s.index[0] >= pd.Timedelta(minutes=5*(w-1))]
    for t1 in ends:
        t0 = s.index[0] if cumulative else t1 - pd.Timedelta(minutes=5*(window-1))
        win = s.loc[t0:t1]
        n_exp = int((t1 - t0) / pd.Timedelta("5min")) + 1
        if len(win) != n_exp or win.isna().any():
            print(f"skip hour ending {t1}: missing or NaN timesteps", flush=True)
            continue
        th = time.time()
        suffix = "_cum" if cumulative else ("" if window == 12 else f"_w{window}")
        name = f"{t1:%Y_%m_%d_%H}UTC_{tag}{suffix}"
        rain = win.values.astype(float)
        if cumulative:
            row = rain.copy()                       # all rain from start -> this hour (no padding)
        else:
            row = np.full(N_STEPS, -9999.0); row[:window] = rain
        x_std = rain.sum() / PR_STD
        warn = "  <-- outside training range (max 2.88)" if x_std > 2.88 else ""

        y = _predict(Z, row, x_std)
        pickle.dump(y, open(f"{out_dir}/wd_Zell_{name}.pkl", "wb"))
        depth = np.where(Z["mask"][PAD:PAD+nr, PAD:PAD+nc] == 1, y[PAD:PAD+nr, PAD:PAD+nc], np.nan)

        fig, ax = plt.subplots(figsize=(10, 8))
        if Z["bg"] is not None:
            ax.imshow(Z["bg"], extent=ext)
        im = ax.imshow(depth, cmap=cmap, norm=norm, extent=ext, interpolation="nearest")
        plt.colorbar(im, ax=ax, label="Water depth (m)", extend="max")
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
        ax.set_xlabel("E (LV95, m)"); ax.set_ylabel("N (LV95, m)")
        ax.set_title(f"Predicted flood depth — {t0 - pd.Timedelta('5min'):%Y-%m-%d %H:%M}–{t1:%H:%M} UTC "
                     f"({stat}{', cumulative' if cumulative else ''}, {rain.sum()/12:.1f} mm)")
        fig.savefig(f"{out_dir}/wd_Zell_{name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        n_done += 1
        print(f"{name}: {len(rain)} steps, peak {rain.max():.1f} mm/h, total {rain.sum()/12:.1f} mm, "
              f"X_std = {x_std:.2f}{warn}  ({time.time()-th:.0f} s)", flush=True)

    print(f"Done: {n_done} maps in {out_dir}  (total {time.time()-t_start:.0f} s)", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="CombiPrecip 5-min -> hourly flood maps (Zell CNN)")
    p.add_argument("--nc_path",  required=True)
    p.add_argument("--shp_path", required=True)
    p.add_argument("--id_field", default=None, help="e.g. objectid (omit = all polygons)")
    p.add_argument("--id_value", default=None, help="e.g. 11143")
    p.add_argument("--start",    required=True, help="first 5-min timestamp, e.g. 2022-05-05T12:05:00")
    p.add_argument("--end",      required=True, help="last 5-min timestamp, e.g. 2022-05-05T22:00:00")
    p.add_argument("--stat",     default="mean",
                   choices=["mean", "max", "min", "median", "p95", "p99", "p99.9"])
    p.add_argument("--var",      default="precip")
    p.add_argument("--out_dir",  default=f"{BASE}/05_predictions/combiprecip_steps")
    p.add_argument("--window",   type=int, default=12,
                   help="5-min steps per map, ending at each full hour (12 = 1 h, max 20 = 1 h 40 min)")
    p.add_argument("--cumulative", action="store_true",
                   help="EXPERIMENTAL: each map uses all rain from --start up to that hour")
    a = p.parse_args()

    idv = a.id_value
    if idv is not None:
        try:
            idv = int(idv)
        except ValueError:
            pass
    run_combiprecip_hourly(a.nc_path, a.shp_path, a.start, a.end, a.stat,
                           a.id_field, idv, a.var, a.out_dir, a.window, a.cumulative)