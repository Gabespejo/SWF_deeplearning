# -*- coding: utf-8 -*-
"""
Created on Fri Oct 27 12:02:58 2023

@author: tcache1
"""

"""
- Script that extracts the patches for training (and validation) of the model
- The user must define:
        1. the city
        2. the number of patches to generate
"""

import numpy as np
import matplotlib.pyplot as plt
import auxilary_functions

city = 'Bellinzona_2m_sce'


#%% SOME FUNCTIONS

def checks(new_point, points, r_threshold, mask, min_area_prop, patch_size):
    for point in points:
        dist = np.sqrt(np.sum(np.square(new_point-point)))
        x = new_point[0]
        y = new_point[1]

        if dist < r_threshold or np.count_nonzero(mask[x:x+patch_size,y:y+patch_size]) < min_area_prop*patch_size*patch_size:
            return False

    print(new_point)
    return True


def RandX(N, r_threshold, mask, min_area_prop, patch_size, padding):
    xy_min = padding-patch_size
    xy_max = padding
    scope = np.arange(xy_min,max(mask.shape)-xy_max,1)

    points = [np.random.choice(scope, 2)]

    while len(points) < N:
        new_point = np.random.choice(scope, 2)

        if checks(new_point, points, r_threshold, mask, min_area_prop, patch_size):
            points.append(new_point)

    return points


def dist_points(points):
    dists = []

    for point_eval in points:
        dist = 10000

        for point in points:
            if (point_eval!=point).any():
                dist_new = np.sqrt(np.sum(np.square(point_eval-point)))

                if dist_new < dist:
                    dist = dist_new

        dists.append(dist)

    return points, dists


#%% PARAMETERS AND LOADING THE DATA

patch_size = 256
min_area_prop = 0.1
min_dist_prop = 0.23
r_threshold = min_dist_prop*patch_size

if city == 'Zell_2m_sce':
    N = 450
elif city == 'Bellinzona_2m_sce':
    N = 450
elif city == 'Agno_2m_sce':
    N = 450

N = N+1


if city == 'Zell_2m_sce':
    dem_path = '/storage/homefs/ge24z347/SWF_deeplearning/01_data/dem/Zell_2m_sce.dem'
elif city == 'Bellinzona_2m_sce':
    dem_path = '/storage/homefs/ge24z347/SWF_deeplearning/01_data/dem/Bellinzona_2m_sce.dem'
elif city == 'Agno_2m_sce':
    dem_path = '/storage/homefs/ge24z347/SWF_deeplearning/01_data/dem/Agno_2m_sce.dem'


dem = auxilary_functions.load_dem(dem_path)

res_xmax = 4
resx2 = 2
resx4 = 4
res_original = 1

padding = round(patch_size/2*(res_xmax-1))+patch_size

dem = auxilary_functions.pad_dem(dem, padding, res_xmax)
dem[np.isnan(dem)] = -9999

mask = np.zeros((max(dem.shape),max(dem.shape)),dtype=np.float32)-9999
mask[0:dem.shape[0],0:dem.shape[1]] = dem
mask[mask==-9999] = 0


#%% GENERATING THE PATCH LOCATIONS

coord = RandX(N, r_threshold, mask, min_area_prop, patch_size, padding)

X_coord_train = np.array(coord[1:])

X_coord_train_resx2 = auxilary_functions.multi_scale_patches(
    X_coord_train, patch_size, res_original, resx2
)

X_coord_train_resx4 = auxilary_functions.multi_scale_patches(
    X_coord_train, patch_size, res_original, resx4
)

X_coord_train = np.column_stack(
    (X_coord_train, X_coord_train_resx2, X_coord_train_resx4)
).astype(int)


#%% VISUALISATION OF PATCH LOCATIONS

patch_loc = dem*0

for i,j in enumerate(X_coord_train):
    patch_loc[j[0]:j[0]+20,j[1]:j[1]+20] = 3

patch_loc = dem*0

for i,j in enumerate(X_coord_train):
    patch_loc[j[0]:j[0]+patch_size,j[1]:j[1]+patch_size] = \
        patch_loc[j[0]:j[0]+patch_size,j[1]:j[1]+patch_size] + 1

plt.rcParams['font.size'] = 12

fig, ax1 = plt.subplots(figsize=(18,6), nrows=1, ncols=1)

y1 = ax1.imshow(patch_loc, cmap='gist_heat_r', vmin=0)

fig.colorbar(y1, ax=ax1, fraction=0.046, pad=0.04)


#%% SAVING THE PATCH LOCATIONS

import pickle

if city == 'Zell_2m_sce':
    with open('/storage/homefs/ge24z347/SWF_deeplearning/01_data/patch_locations/final_patch_location_Zell', 'wb') as f:
        pickle.dump(X_coord_train, f)

elif city == 'Bellinzona_2m_sce':
    with open('/storage/homefs/ge24z347/SWF_deeplearning/01_data/patch_locations/final_patch_location_Bellinzona', 'wb') as f:
        pickle.dump(X_coord_train, f)

elif city == 'Agno_2m_sce':
    with open('/storage/homefs/ge24z347/SWF_deeplearning/01_data/patch_locations/final_patch_location_Agno', 'wb') as f:
        pickle.dump(X_coord_train, f)

