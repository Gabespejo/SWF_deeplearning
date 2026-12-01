# -*- coding: utf-8 -*-
"""
Training script for Bellinzona_2m_sce, adapted from the Zell training script.
IMPORTANT: Check the Bellinzona rainfall file and defs_Bellinzona.py before training.
"""

#%% LIBRARIES AND AUXILARY FUNCTIONS
import auxilary_functions
import defs_Bellinzona
import model_architecture

import numpy as np
import tensorflow as tf
import pickle
import warnings
import multiprocessing
import itertools
from functools import partial
import os

# CHANGED: removed tf.config.run_functions_eagerly(True) — it forces eager
# execution and will noticeably slow down GPU training. Only turn it back on
# if you need to debug a graph-mode error.
warnings.filterwarnings("ignore", category=getattr(np, "VisibleDeprecationWarning", Warning))

# To make the outputs stable across runs
rnd_seed = 42
rnd_gen = np.random.default_rng(rnd_seed)


#%% FILE PATHS
# Bellinzona data paths. CONFIRM that the rainfall file below exists.
base_dir = '/storage/homefs/ge24z347/SWF_deeplearning'
dem_path = f'{base_dir}/01_data/dem/Bellinzona_2m_sce.dem'
rainfall_file_path = f'{base_dir}/01_data/rainfall/Bellinzona_rainfall_patterns_training.txt'
waterdepth_file_path = f'{base_dir}/01_data/simulations_max_Bellinzona/'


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

X_img = multiple_feature_img(dem, mask)
X_img_resx2 = multiple_feature_img(dem_resx2, mask_resx2)
X_img_resx4 = multiple_feature_img(dem_resx4, mask_resx4)


#%% LOADING AND SPLITTING RAINFALL EVENTS INTO TRAIN-TEST SETS
# The rainfall filename is a candidate: verify its actual name on the cluster.
for required_path in (dem_path, rainfall_file_path, waterdepth_file_path):
    if not os.path.exists(required_path):
        raise FileNotFoundError(
            f"Missing Bellinzona input: {required_path}. "
            "Check the path before launching training."
        )

X_pr, pattern_names = auxilary_functions.load_rainfall(rainfall_file_path)

# IMPORTANT: These indices are from Zell. Reuse ONLY if the Bellinzona rainfall file has
# exactly the same 25 pattern names, including three padded rows and P0.
# Zell rainfall file had 25 rows
# in this order (0-indexed):
#  0 tr2      1 tr5      2 tr10     3 tr20     4 tr30     5 tr50     6 tr100
#  7 tr2-2    8 tr5-2    9 tr10-2  10 tr20-2  11 tr30-2  12 tr50-2  13 tr100-2
# 14 tr2-3   15 tr5-3   16 tr10-3  17 tr20-3  18 tr30-3  19 tr50-3  20 tr100-3
# 21 tr100-3_pad  22 tr2_pad  23 tr30-3_pad  24 P0
#
# Test/valid events chosen by name (not raw Zurich indices, which don't
# apply here) to mirror the paper's methodology: each return period is held
# out by only ONE of its 3 shape variants, not all 3, so most return
# periods keep 2/3 of their events in training.
pattern_list = [str(p) for p in pattern_names]
expected_patterns = [
    'tr2', 'tr5', 'tr10', 'tr20', 'tr30', 'tr50', 'tr100',
    'tr2-2', 'tr5-2', 'tr10-2', 'tr20-2', 'tr30-2', 'tr50-2', 'tr100-2',
    'tr2-3', 'tr5-3', 'tr10-3', 'tr20-3', 'tr30-3', 'tr50-3', 'tr100-3',
    'tr100-3_pad', 'tr2_pad', 'tr30-3_pad', 'P0'
]
if pattern_list != expected_patterns:
    raise ValueError(
        "Bellinzona rainfall patterns are not in the assumed Zell order. "
        f"Found: {pattern_list}. Review the train/validation split and "
        "the correspondence with .max files before training."
    )

# 4 test / 3 valid (out of 21 base events). Slightly further from the
# paper's exact 22%/11% than a 5/2 split, but gives a more statistically
# stable validation set (3 events instead of 2) -- train stays at 14/21=66.7%
# either way, matching the paper's ~67% almost exactly.
test_names  = ['tr2-3', 'tr10-3', 'tr100-2', 'tr5']
valid_names = ['tr30-2', 'tr50-2', 'tr20-2']

pr_test_index  = [pattern_list.index(n) for n in test_names]
pr_valid_index = [pattern_list.index(n) for n in valid_names]
pr_train_index = [i for i in range(21)
                   if i not in pr_test_index + pr_valid_index]

# The same Zell augmentation scheme is used here only after checking the
# Bellinzona rainfall names and ordering. Added P0 and three padded rows.
# Rationale: model_architecture.py masks the RNN input on values == -9999,
# not on zero. The "_pad" rows use leading zeros (not -9999), so the RNN
# actually processes them as "storm starts later in the window" -- a
# legitimate timing-augmentation of an event already in the split, mapped
# (via defs.f_zell) to the same flood-depth file as its un-padded version.
# P0 is an explicit all-zero-rain -> all-zero-flood baseline example.
# None of these are independent held-out events, so they go into train only.
# IMPORTANT: none of tr2, tr30-3, tr100-3 (the events that got padded) were
# selected above for test/valid, so there's no leakage between the padded
# training copies and the held-out test/valid events.
pr_train_index = pr_train_index + [21, 22, 23, 24]

ratio_rain = len(pr_valid_index)/len(pr_train_index)

pr_std = np.sum(X_pr[0, :][X_pr[0, :] != -9999])


#%% LOADING THE 'TARGET' WATERDEPTHS
Y_paths = sorted(f for f in os.listdir(waterdepth_file_path) if f.endswith('.max'))
if not Y_paths:
    raise FileNotFoundError(f"No .max files found in {waterdepth_file_path}")
print(f"Found {len(Y_paths)} Bellinzona maximum water-depth files")
Y_train = []
Y_valid = []
ij_train = list(itertools.product(pattern_names[pr_train_index], Y_paths))
ij_valid = list(itertools.product(pattern_names[pr_valid_index], Y_paths))

# TODO: defs_Bellinzona.py must define f_bellinzona(pattern, filename,
# waterdepth_file_path=..., padding=..., dem=...), following the same return
# convention as defs_Zell.f_zell. Check names TR100_s1 vs tr100, etc.
# This is REQUIRED before training. The function must also define how P0
# (zero rainfall) is handled.
if __name__ == '__main__':
    with multiprocessing.Pool(processes=min(4, os.cpu_count() or 1)) as pool:
        Y_train = pool.map(partial(defs_Bellinzona.f_bellinzona,
                                   waterdepth_file_path=waterdepth_file_path,
                                   padding=padding, dem=dem), ij_train)
        Y_valid = pool.map(partial(defs_Bellinzona.f_bellinzona,
                                   waterdepth_file_path=waterdepth_file_path,
                                   padding=padding, dem=dem), ij_valid)

Y_train = list(filter(lambda x: len(x) != 0, Y_train))
Y_valid = list(filter(lambda x: len(x) != 0, Y_valid))

# The generator assumes exactly one target per selected rainfall pattern,
# in pattern order. Check this before combining the datasets.
if len(Y_train) != len(pr_train_index) or len(Y_valid) != len(pr_valid_index):
    raise ValueError(
        f"Water-depth/pattern mismatch: train maps={len(Y_train)} vs "
        f"rainfall patterns={len(pr_train_index)}; "
        f"validation maps={len(Y_valid)} vs "
        f"rainfall patterns={len(pr_valid_index)}. "
        "Inspect defs_Bellinzona.f_bellinzona and .max filenames."
    )

# Preserve Zell's existing validation setup, which adds training events to
# validation at separate coordinates. Review this if you need event-held-out
# validation rather than spatially-held-out validation.
Y_valid = Y_valid + Y_train
pr_valid_index = pr_valid_index + pr_train_index


#%% LOADING THE PATCH LOCATIONS, SPLITTING INTO TRAIN-VALIDATION SETS AND IMPLEMENTING PATCH AUGMENTATIONS
# Bellinzona patch coordinates
with open(f'{base_dir}/01_data/patch_locations/final_patch_location_Bellinzona', "rb") as f:
    X_coords = pickle.load(f)

ratio_patch = 0.1
X_coords_train = X_coords[int(len(X_coords)*ratio_patch):]
X_coords_valid = X_coords[:int(len(X_coords)*ratio_patch)]

data_augmentation = [1, 2, 3, 4, 5, 6, 7, 8]
train_comb0 = np.column_stack((np.repeat(X_coords_train, len(data_augmentation), axis=0),
                              np.tile(data_augmentation, len(X_coords_train))))
valid_comb0 = np.column_stack((np.repeat(X_coords_valid, len(data_augmentation), axis=0),
                              np.tile(data_augmentation, len(X_coords_valid))))

train_comb = np.column_stack((np.repeat(train_comb0, len(pr_train_index), axis=0),
                              np.tile(pr_train_index, len(train_comb0))))
valid_comb = np.column_stack((np.repeat(valid_comb0, len(pr_valid_index), axis=0),
                              np.tile(pr_valid_index, len(valid_comb0))))

ratio_valid = 0.2
N_pr_valid_only = len(pr_valid_index)-len(pr_train_index)
ratio = (len(valid_comb)*(ratio_valid-1)+0.2*len(train_comb))/(N_pr_valid_only*len(train_comb0)*(1-ratio_valid))

np.random.shuffle(train_comb0)
new_valid_comb0 = train_comb0[:int(len(train_comb0)*ratio)]
pr_valid_only = pr_valid_index[:N_pr_valid_only]
new_valid_comb = np.column_stack((np.repeat(new_valid_comb0, len(pr_valid_only), axis=0),
                                  np.tile(pr_valid_only, len(new_valid_comb0))))
valid_comb = np.concatenate((valid_comb, new_valid_comb))


#%% MODEL'S HYPERPAREMETERS AND INPUT DIMENSIONS
kernel_size = [4, 4]
kernel_init = tf.keras.initializers.glorot_normal
bias_init = 'zeros'
activ_layer = tf.nn.leaky_relu
activ_layer_last = None
pooling_size = [2, 2]
dropout_rate = 0.5

n_features = X_img.shape[-1]
X_img_shape = [patch_size, patch_size, n_features]
X_img2_shape = X_img_shape
X_img3_shape = X_img_shape
X_rainfall_shape = [None, 1]
pr_std_shape = (1,)

params = {'n_channels': n_features,
         'batch_size': 32,
         'patch_size': 256}


#%% BUILDING AND COMPILING THE MODEL
# CHANGED: MirroredStrategy instead of MultiWorkerMirroredStrategy — the
# latter needs a TF_CONFIG multi-node cluster spec. Use this for a single
# Slurm job with one or more GPUs on the same node. If you actually plan to
# request multiple nodes, put MultiWorkerMirroredStrategy back and set
# TF_CONFIG accordingly in your Slurm script.
strategy = tf.distribute.MirroredStrategy()
with strategy.scope():
    multi_model = model_architecture.build_cnn(X_img_shape,
                                               X_img2_shape,
                                               X_img3_shape,
                                               X_rainfall_shape,
                                               pr_std_shape,
                                               kernel_size,
                                               kernel_init,
                                               bias_init,
                                               activ_layer,
                                               activ_layer_last,
                                               pooling_size,
                                               dropout_rate)

    learning_rate = 0.0001
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    multi_model.compile(loss='mse',
                        optimizer=optimizer,
                        metrics=['mae'])


#%% DATA GENERATOR
class DataGenerator(tf.keras.utils.Sequence):
    def __init__(self, X_img, X_img_resx2, X_img_resx4, X_pr, pr_std,
                 waterdepth_img, padding, pr_index, comb_coord_pair,
                 mask_resx1, mask_resx2, mask_resx4, n_channels, batch_size, patch_size):

        self.X_img = X_img
        self.X_img_resx2 = X_img_resx2
        self.X_img_resx4 = X_img_resx4
        self.X_pr = X_pr
        self.pr_std = pr_std
        self.waterdepth_img = waterdepth_img
        self.padding = padding
        self.pr_index = pr_index
        self.comb_coord_pair = comb_coord_pair
        self.pattern_names = pattern_names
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
        X, y = self.__data_generation(comb_coord_pair_temp)
        return X, y

    def on_epoch_end(self):
        self.indices = np.arange(len(self.comb_coord_pair))
        np.random.shuffle(self.indices)

    def __data_generation(self, comb_coord_pair_temp):
        X_resx1 = np.empty((self.batch_size, self.patch_size, self.patch_size, self.n_channels))
        X_resx2 = np.empty((self.batch_size, self.patch_size, self.patch_size, self.n_channels))
        X_resx4 = np.empty((self.batch_size, self.patch_size, self.patch_size, self.n_channels))
        X1 = np.empty((self.batch_size, self.X_pr.shape[1]))
        X_std = np.empty((self.batch_size, 1))
        y = np.empty((self.batch_size, self.patch_size, self.patch_size, 1))

        for i, j in enumerate(comb_coord_pair_temp):
            X_resx1[i,] = auxilary_functions.patch_augmentation(
                                    auxilary_functions.minmax_normalization(
                                        np.array(self.mask_resx1[j[0]:j[0]+self.patch_size, j[1]:j[1]+self.patch_size]),
                                        np.array(self.X_img[j[0]:j[0]+self.patch_size, j[1]:j[1]+self.patch_size])),
                                    j[-2])
            X_resx2[i,] = auxilary_functions.patch_augmentation(
                                    auxilary_functions.minmax_normalization(
                                        np.array(self.mask_resx2[j[2]:j[2]+self.patch_size, j[3]:j[3]+self.patch_size]),
                                        np.array(self.X_img_resx2[j[2]:j[2]+self.patch_size, j[3]:j[3]+self.patch_size])),
                                    j[-2])
            X_resx4[i,] = auxilary_functions.patch_augmentation(
                                    auxilary_functions.minmax_normalization(
                                        np.array(self.mask_resx4[j[4]:j[4]+self.patch_size, j[5]:j[5]+self.patch_size]),
                                        np.array(self.X_img_resx4[j[4]:j[4]+self.patch_size, j[5]:j[5]+self.patch_size])),
                                    j[-2])
            X1[i,] = self.X_pr[j[-1]]
            X_std[i,] = np.sum(self.X_pr[j[-1]][self.X_pr[j[-1]] != -9999])/self.pr_std
            y[i,] = auxilary_functions.patch_augmentation(
                                    self.waterdepth_img[self.pr_index.index(j[-1])][j[0]:j[0]+self.patch_size,
                                                                                          j[1]:j[1]+self.patch_size][..., np.newaxis],
                                    j[-2])

        X = [X_resx1, X_resx2, X_resx4, X1, X_std]
        return X, y


#%% TRAINING THE MODEL
train_generator = DataGenerator(X_img, X_img_resx2, X_img_resx4, X_pr, pr_std,
                                Y_train, padding, pr_train_index, train_comb,
                                mask, mask_resx2, mask_resx4, **params)
valid_generator = DataGenerator(X_img, X_img_resx2, X_img_resx4, X_pr, pr_std,
                                Y_valid, padding, pr_valid_index, valid_comb,
                                mask, mask_resx2, mask_resx4, **params)

early_stopping_cb = tf.keras.callbacks.EarlyStopping(patience=10)

# Write Bellinzona checkpoints separately from Zell
os.makedirs(f"{base_dir}/03_models/checkpoints", exist_ok=True)
os.makedirs(f"{base_dir}/03_models/final", exist_ok=True)
os.makedirs(f"{base_dir}/04_logs", exist_ok=True)
checkpoint_path = f"{base_dir}/03_models/checkpoints/Bellinzona_best_weights.h5"
checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(
    checkpoint_path,
    save_best_only=True,
    monitor='val_loss')

# CHANGED: resume support -- if a checkpoint from a previous (timed-out)
# Slurm job already exists, load it before continuing training instead of
# starting from scratch. Needed because job_gpu on UBELIX caps at 24h and
# 500 epochs may not fit in a single job.
if os.path.exists(checkpoint_path):
    print(f"Found existing checkpoint at {checkpoint_path}, resuming training from it.")
    # ModelCheckpoint below saves the complete model; Keras supports loading
    # weights from this HDF5 model file when architectures are compatible.
    multi_model.load_weights(checkpoint_path)
else:
    print("No existing checkpoint found, starting training from scratch.")

history = multi_model.fit(train_generator,
                          epochs=500,
                          validation_data=valid_generator,
                          callbacks=[early_stopping_cb,
                                      checkpoint_cb])

# CHANGED: signal that training genuinely finished (either EarlyStopping
# triggered or all 500 epochs completed) rather than being killed by
# Slurm's 24h time limit mid-training. The .slurm script checks for this
# flag to decide whether to resubmit itself.
with open(f"{base_dir}/04_logs/training_done_Bellinzona.flag", "w") as f:
    f.write("done")

# CHANGED: once training genuinely finished, copy the best checkpoint into
# 03_models/final/ as the definitive result -- checkpoints/ keeps getting
# overwritten by future runs, final/ is meant to stay untouched.
import shutil
final_path = f"{base_dir}/03_models/final/Bellinzona_model_final.h5"
shutil.copy(checkpoint_path, final_path)
print(f"Training complete. Final model copied to {final_path}")
