# -*- coding: utf-8 -*-
"""
Flood map generation script for Zell — adapted from flood_map_generation.py.
Changes from the original are marked with "# CHANGED".
 
Loads the trained Zell model and generates predicted flood maps for one or
more rainfall events, saving each as a .pkl in 05_predictions/.
 
CHANGED: meant to be run from a notebook (%run flood_map_generation_Zell.py),
not via sbatch -- the swisstopo background needs internet access, which the
Slurm batch compute nodes on UBELIX don't have but the notebook session does.
"""
 
#%% LIBRARIES AND AUXILARY FUNCTIONS
import auxilary_functions
import model_architecture
 
import numpy as np
import tensorflow as tf
from tensorflow import keras
import keras.backend as K
import pickle
import warnings
import os
from matplotlib import pyplot as plt, cm
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
import requests
from io import BytesIO
from PIL import Image
warnings.filterwarnings("ignore", category=np.VisibleDeprecationWarning)
 
rnd_seed = 42
rnd_gen = np.random.default_rng(rnd_seed)
 
 
#%% CHANGED: patch_locations() inlined here since supplementary_functions.py
# was never actually included in the GitHub repo -- this is the function
# from the note in the Zenodo README that says it's required to run this
# script.
def patch_locations(dem, mask, padding, patch_size, step, min_area_prop):
    x_min = padding - patch_size
    y_min = padding - patch_size
    x_max, y_max = np.add(mask.shape, -padding)
    xy_patch = [[h, w] for h in range(x_min, x_max, step) for w in range(y_min, y_max, step)]
    I = []
    for i, j in enumerate(xy_patch):
        x = j[0]
        y = j[1]
        if np.count_nonzero(mask[x:x+patch_size, y:y+patch_size]) < min_area_prop*patch_size*patch_size:
            I = I + [i]
    xy_patch = np.delete(xy_patch, I, axis=0)
    return xy_patch
 
 
#%% CONFIG -- the only block you need to edit to switch between
# "evaluate on the test events" and "predict a new (e.g. CombiPrecip) event".
import sys
 
base_dir = '/storage/homefs/ge24z347/SWF_deeplearning'
dem_path = f'{base_dir}/01_data/dem/Zell_2m_sce.dem'
 
# MODE A (default): the 4 held-out test events, rainfall = training file.
# MODE B: pass "combiprecip" as first argument (python flood_map_generation_Zell.py combiprecip)
#         -> rainfall = the *inference* file built in the notebook (training rows +
#         your new event rows appended at the END, so row 0 = tr2 stays the same and
#         pr_std, the accumulated-rain normaliser, is identical to training).
mode = sys.argv[1] if len(sys.argv) > 1 else 'test'
 
if mode == 'combiprecip':
    rainfall_file_path = f'{base_dir}/01_data/rainfall/Zell_rainfall_patterns_inference.txt'
    # names of the appended rows (see the notebook); e.g. 'cpc_evento1_s1', 'cpc_evento1_s2', ...
    events_to_predict = sys.argv[2:] if len(sys.argv) > 2 else []
    if not events_to_predict:
        raise SystemExit('Give the event names, e.g.: python flood_map_generation_Zell.py combiprecip cpc_evento1_s1 cpc_evento1_s2 cpc_evento1_s3')
    output_dir = f'{base_dir}/05_predictions/combiprecip'
else:
    rainfall_file_path = f'{base_dir}/01_data/rainfall/Zell_rainfall_patterns_training.txt'
    events_to_predict = ['tr2-3', 'tr10-3', 'tr100-2', 'tr5']
    output_dir = f'{base_dir}/05_predictions/test'
 
# CHANGED: use the FINAL model (copied by train_Zell.py when training finished).
# It is a full-model .h5 (architecture + weights + optimizer); we rebuild the
# architecture below and load only the weights from it.
model_weights = f'{base_dir}/03_models/final/Zell_model_final.h5'
 
os.makedirs(output_dir, exist_ok=True)
 
 
#%% LOADING AND PRE-PROCESSING IMAGE DATA
res_original = 1
resx2 = 2
resx4 = 4
res_xmax = 4
patch_size = 256
padding = round(patch_size/2*(res_xmax-1))+patch_size
 
dem = auxilary_functions.load_dem(dem_path)
dem = auxilary_functions.pad_dem(dem, padding, res_xmax)
 
mask = np.ones_like(dem, dtype=np.float32)
mask[dem == -9999] = 0
 
 
#%% CHANGED: real-world (LV95 / EPSG:2056) georeferencing + swisstopo background
# Read the ASCII grid header directly (auxilary_functions.load_dem skips it).
with open(dem_path, "r") as _f:
    _hdr = {}
    for _ in range(6):
        _k, _v = _f.readline().split()
        _hdr[_k.lower()] = float(_v)
ORIG_NCOLS, ORIG_NROWS = int(_hdr["ncols"]), int(_hdr["nrows"])
XLLCORNER, YLLCORNER, CELLSIZE = _hdr["xllcorner"], _hdr["yllcorner"], _hdr["cellsize"]
 
# Extent of the ORIGINAL (unpadded) grid -> (left, right, bottom, top) for imshow.
# The plotted arrays are cropped to exactly this grid before plotting (see below).
PLOT_EXTENT = (XLLCORNER, XLLCORNER + ORIG_NCOLS * CELLSIZE,
               YLLCORNER, YLLCORNER + ORIG_NROWS * CELLSIZE)
 
def get_swisstopo_background_image(xmin, xmax, ymin, ymax, resolution_m=2,
                                    layer="ch.swisstopo.swisstlm3d-karte-grau",
                                    max_pixels=10_000_000):
    xmin, xmax = float(min(xmin, xmax)), float(max(xmin, xmax))
    ymin, ymax = float(min(ymin, ymax)), float(max(ymin, ymax))
    dx, dy = xmax - xmin, ymax - ymin
    res = float(resolution_m)
    while True:
        width_px = int(np.ceil(dx / res))
        height_px = int(np.ceil(dy / res))
        if width_px * height_px <= max_pixels:
            break
        res *= 2
    bbox = f"{xmin},{ymin},{xmax},{ymax}"
    params = {"SERVICE": "WMS", "REQUEST": "GetMap", "VERSION": "1.3.0",
              "LAYERS": layer, "BBOX": bbox, "CRS": "EPSG:2056",
              "WIDTH": width_px, "HEIGHT": height_px,
              "FORMAT": "image/png", "TRANSPARENT": "TRUE"}
    headers = {"User-Agent": "Mozilla/5.0", "Accept": "image/png,image/*,*/*;q=0.8"}
    r = requests.get("https://wms.geo.admin.ch/", params=params, headers=headers, timeout=60)
    if r.status_code != 200:
        print("Failed to fetch WMS:", r.status_code)
        return None, res
    ctype = r.headers.get("Content-Type", "")
    if "image" not in ctype.lower():
        print("WMS returned non-image content:", ctype)
        print(r.text[:250])
        return None, res
    return Image.open(BytesIO(r.content)).convert("RGBA"), res
 
# CHANGED: fetched ONCE, reused for every event -- the terrain background
# doesn't change, only the flood layer on top of it does. If there's no
# internet access this fails gracefully and we fall back to a plain
# background (see try/except below) instead of crashing the whole script.
try:
    BACKGROUND_IMG, _bg_res = get_swisstopo_background_image(*PLOT_EXTENT[:2], *PLOT_EXTENT[2:])
except Exception as e:
    print(f"Could not fetch swisstopo background ({e}); plotting without it.")
    BACKGROUND_IMG = None
 
 
dem_resx2, mask_resx2 = auxilary_functions.lower_res_inputs(dem, mask, 2)
dem_resx4, mask_resx4 = auxilary_functions.lower_res_inputs(dem, mask, 4)
 
def multiple_feature_img(input_dem, input_mask):
    features = auxilary_functions.features(input_dem, input_mask)
    sin = features[0]
    cos = features[1]
    sinks = features[2]
    slope = features[3]
    curv = features[4]
    X_img = np.stack((input_dem, sin, cos, sinks, slope, curv), axis=2)
    return X_img
 
# CHANGED: only computed once, reused across every event in events_to_predict
# (this is expensive -- no reason to redo it per event).
X_img = multiple_feature_img(dem, mask)
X_img_resx2 = multiple_feature_img(dem_resx2, mask_resx2)
X_img_resx4 = multiple_feature_img(dem_resx4, mask_resx4)
 
 
#%% LOADING RAINFALL EVENTS
X_pr, pattern_names = auxilary_functions.load_rainfall(rainfall_file_path)
pr_std = np.sum(X_pr[0, :][X_pr[0, :] != -9999])
 
 
#%% GENERATING PATCH LOCATION ON REGULAR GRID
# CHANGED: also only computed once, reused across events (doesn't depend on
# the rainfall event, only on the terrain).
min_area_prop = 0.1
step = 128
X_coord_resx1 = patch_locations(dem, mask, padding, patch_size, step, min_area_prop)
X_coord_resx2 = auxilary_functions.multi_scale_patches(X_coord_resx1, patch_size, res_original, resx2)
X_coord_resx4 = auxilary_functions.multi_scale_patches(X_coord_resx1, patch_size, res_original, resx4)
X_coord_base = np.column_stack((X_coord_resx1, X_coord_resx2, X_coord_resx4)).astype(int)
 
 
#%% MODEL'S HYPERPARAMETERS INPUT DIMENSIONS
n_features = X_img.shape[-1]
X_img_shape = [patch_size, patch_size, n_features]
X_img2_shape = X_img_shape
X_img3_shape = X_img_shape
X_rainfall_shape = [None, 1]
pr_std_shape = (1,)
 
params = {'n_channels': n_features,
          'batch_size': 1,
          'patch_size': 256}
 
learning_rate = 0.0001
optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
 
 
#%% LOADING THE MODEL ARCHITECTURE AND ITS WEIGHTS, AND COMPILING THE MODEL
# CHANGED: build the architecture and load weights into it, instead of
# keras.models.load_model(...) on the checkpoint directly. train_Zell.py's
# ModelCheckpoint saves weights only (a .h5 weights file, since the model
# uses a Lambda layer for the rainfall mask that keras.models.load_model
# can have trouble deserializing without custom_objects covering it fully).
multi_model = model_architecture.build_cnn(X_img_shape, X_img_shape, X_img_shape,
                                           X_rainfall_shape, pr_std_shape,
                                           [4, 4], tf.keras.initializers.glorot_normal,
                                           'zeros', tf.nn.leaky_relu, None,
                                           [2, 2], 0.5)
multi_model.load_weights(model_weights)
multi_model.compile(loss='mse', optimizer=optimizer, metrics=['mae'])
 
 
#%% DATA GENERATOR
# Identical to training's DataGenerator except it doesn't produce a target y
# (the true flood map isn't known -- that's what we're predicting).
class DataGenerator(keras.utils.Sequence):
    def __init__(self, X_img, X_img_resx2, X_img_resx4, X_pr, pr_std, padding,
                 comb_coord_pair, mask_resx1, mask_resx2, mask_resx4, n_channels,
                 batch_size, patch_size):
        self.X_img = X_img
        self.X_img_resx2 = X_img_resx2
        self.X_img_resx4 = X_img_resx4
        self.X_pr = X_pr
        self.pr_std = pr_std
        self.padding = padding
        self.comb_coord_pair = comb_coord_pair
        self.mask_resx1 = mask_resx1
        self.mask_resx2 = mask_resx2
        self.mask_resx4 = mask_resx4
        self.n_channels = n_channels
        self.batch_size = batch_size
        self.patch_size = patch_size
        self.on_epoch_end()
 
    def __len__(self):
        return int(np.floor(len(self.comb_coord_pair) / self.batch_size))
 
    def __getitem__(self, index):
        indices = self.indices[index*self.batch_size:(index+1)*self.batch_size]
        comb_coord_pair_temp = [self.comb_coord_pair[k] for k in indices]
        X = self.__data_generation(comb_coord_pair_temp)
        return X
 
    def on_epoch_end(self):
        self.indices = np.arange(len(self.comb_coord_pair))
 
    def __data_generation(self, comb_coord_pair_temp):
        X_resx1 = np.empty((self.batch_size, self.patch_size, self.patch_size, self.n_channels))
        X_resx2 = np.empty((self.batch_size, self.patch_size, self.patch_size, self.n_channels))
        X_resx4 = np.empty((self.batch_size, self.patch_size, self.patch_size, self.n_channels))
        X1 = np.empty((self.batch_size, self.X_pr.shape[1]))
        X_std = np.empty((self.batch_size, 1))
 
        for i, j in enumerate(comb_coord_pair_temp):
            X_resx1[i,] = auxilary_functions.minmax_normalization(
                                    np.array(self.mask_resx1[j[0]:j[0]+self.patch_size, j[1]:j[1]+self.patch_size]),
                                    np.array(self.X_img[j[0]:j[0]+self.patch_size, j[1]:j[1]+self.patch_size]))
            X_resx2[i,] = auxilary_functions.minmax_normalization(
                                    np.array(self.mask_resx2[j[2]:j[2]+self.patch_size, j[3]:j[3]+self.patch_size]),
                                    np.array(self.X_img_resx2[j[2]:j[2]+self.patch_size, j[3]:j[3]+self.patch_size]))
            X_resx4[i,] = auxilary_functions.minmax_normalization(
                                    np.array(self.mask_resx4[j[4]:j[4]+self.patch_size, j[5]:j[5]+self.patch_size]),
                                    np.array(self.X_img_resx4[j[4]:j[4]+self.patch_size, j[5]:j[5]+self.patch_size]))
            X1[i,] = self.X_pr[j[-1]]
            X_std[i,] = np.sum(self.X_pr[j[-1]][self.X_pr[j[-1]] != -9999])/self.pr_std
 
        X = [X_resx1, X_resx2, X_resx4, X1, X_std]
        return X
 
 
#%% GENERATING THE FLOOD MAP(S)
# CHANGED: loop over events_to_predict instead of a single hardcoded `pr`.
for pr in events_to_predict:
    print(f"\n===== Generating flood map for event: {pr} =====")
 
    pr_index = np.where(pattern_names == pr)
    X_coord = np.column_stack((X_coord_base, np.squeeze(np.tile(pr_index, len(X_coord_base)))))
 
    data_generator = DataGenerator(X_img, X_img_resx2, X_img_resx4, X_pr, pr_std, padding,
                                   X_coord, mask, mask_resx2, mask_resx4, **params)
 
    y = np.zeros((X_img.shape[0], X_img.shape[1]))
    S = np.zeros((X_img.shape[0], X_img.shape[1]))
    for i, j in enumerate(X_coord):
        y[j[0]:j[0]+patch_size, j[1]:j[1]+patch_size] += np.squeeze(multi_model.predict(data_generator[i], verbose=0))
        S[j[0]:j[0]+patch_size, j[1]:j[1]+patch_size] += np.ones((patch_size, patch_size))
        if i % 50 == 0:
            print(f"  patch {i}/{len(X_coord)}")
    y[S > 0] = y[S > 0]/S[S > 0]
 
    # Saving the results
    out_path = f"{output_dir}/wd_Zell_{pr}.pkl"
    with open(out_path, 'wb') as f:
        pickle.dump(y, f)
    print(f"Saved: {out_path}")
 
    # Quick-look figure. CHANGED: crop the padded prediction back to the
    # original DEM grid so it lines up with PLOT_EXTENT and the background
    # (same as the comparison script). The .pkl above stays padded.
    plt.rcParams['font.size'] = 12
 
    CLASS_BOUNDS = [0.10, 0.30, 0.50, 1.00, 1.50, 2.00, 2.50, 3.00]
    CLASS_COLORS = ["#e0f3db", "#ccebc5", "#a8ddb5", "#7dccc4",
                    "#4fb3d3", "#2c8ebe", "#08599e", "#5f2c97"]  # same as comparison script
    CLASS_LABELS = ["0.10–0.30", "0.30–0.50", "0.50–1.00", "1.00–1.50",
                    "1.50–2.00", "2.00–2.50", "2.50–3.00", ">3.00"]
 
    cmap = ListedColormap(CLASS_COLORS)
    cmap.set_under((1, 1, 1, 0))   # depth < 0.10 m -> transparent
    cmap.set_bad((1, 1, 1, 0))     # outside study area -> transparent
    norm = BoundaryNorm(CLASS_BOUNDS, cmap.N, extend='max')
 
    r0, c0 = padding, padding
    y_crop = y[r0:r0 + ORIG_NROWS, c0:c0 + ORIG_NCOLS]
    valid = mask[r0:r0 + ORIG_NROWS, c0:c0 + ORIG_NCOLS] == 1
    y_masked = np.where(valid, y_crop, np.nan)
 
    fig, ax1 = plt.subplots(figsize=(10, 8))
    if BACKGROUND_IMG is not None:
        ax1.imshow(BACKGROUND_IMG, extent=PLOT_EXTENT)
    ax1.imshow(y_masked, cmap=cmap, norm=norm, extent=PLOT_EXTENT, interpolation='nearest')
    ax1.set_xlim(PLOT_EXTENT[0], PLOT_EXTENT[1])
    ax1.set_ylim(PLOT_EXTENT[2], PLOT_EXTENT[3])
    ax1.set_xlabel("E (LV95, m)")
    ax1.set_ylabel("N (LV95, m)")
    ax1.set_title(f"Predicted flood depth — {pr}")
    ax1.legend(handles=[Patch(facecolor=c, edgecolor='k', label=l)
                        for c, l in zip(CLASS_COLORS, CLASS_LABELS)],
               title="Water depth (m)", loc="lower right", fontsize=9)
    fig.savefig(f"{output_dir}/wd_Zell_{pr}.png", dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {output_dir}/wd_Zell_{pr}.png")
 
print("\nAll flood maps generated.")