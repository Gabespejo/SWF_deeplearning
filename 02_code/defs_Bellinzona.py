# -*- coding: utf-8 -*-
"""
Created on Fri Nov 10 16:08:54 2023

@author: tcache1
"""

"""
- Function used to download the target waterdepth files in parallel
"""

import pandas as pd
import numpy as np
import gzip


def f(ij, waterdepth_file_path, padding, dem):
    i = ij[0]
    j = ij[1]
    waterdepth = []
    if '_' + i + '_' in j:
        if ((i == 'tr10-2') & ('luzern' in j)):
            pass
        else:
            if '.gz' in j:
                with gzip.open(str(waterdepth_file_path) + '/' + str(j)) as wd_pattern_file_gzip:
                    waterdepth = pd.read_csv(wd_pattern_file_gzip,
                                             header=None,
                                             skiprows=6,
                                             delimiter=" ",
                                             skipinitialspace=True,
                                             dtype=np.float32).values
                if np.any(np.isnan(waterdepth[:, -1])):
                    waterdepth = waterdepth[:, :-1]

            elif '.gz' not in j:
                wd_pattern_file_asc = str(waterdepth_file_path) + '/' + str(j)
                waterdepth = pd.read_csv(wd_pattern_file_asc,
                                         header=None,
                                         skiprows=6,
                                         delimiter=" ",
                                         skipinitialspace=True,
                                         dtype=np.float32).values

                if np.any(np.isnan(waterdepth[:, -1])):
                    waterdepth = waterdepth[:, :-1]

    if type(waterdepth) == np.ndarray:
        waterdepth_pad = np.zeros(dem.shape)
        waterdepth_pad[padding:padding + waterdepth.shape[0],
                       padding:padding + waterdepth.shape[1]] = waterdepth
        return waterdepth_pad
    else:
        return waterdepth


# NEW: matcher for Bellinzona.
#
# Bellinzona rainfall pattern names look like: tr2, tr100, tr2-2,
# tr100-3, tr2_pad, tr100-3_pad, P0
# Bellinzona waterdepth files look like: Bellinzona_2m_sce_TR2_s1.max,
# Bellinzona_2m_sce_TR100_s3.max, Bellinzona_2m_sce_P0.max
#
# Rules:
#   - tr100 maps to TR100_s1; tr100-2 maps to TR100_s2;
#     tr100-3 maps to TR100_s3
#   - a trailing '_pad' is removed when looking up a .max file
#   - P0 maps to Bellinzona_2m_sce_P0.max (if present)

def _bellinzona_pattern_to_key(i):
    base = i[:-4] if i.endswith('_pad') else i

    if base.upper() == 'P0':
        return 'P0'

    if base.endswith('-3'):
        return base[:-2].upper() + '_s3'
    elif base.endswith('-2'):
        return base[:-2].upper() + '_s2'
    else:
        return base.upper() + '_s1'


def f_bellinzona(ij, waterdepth_file_path, padding, dem):
    i = ij[0]
    j = ij[1]
    waterdepth = []

    key = _bellinzona_pattern_to_key(i)
    # Match the full scenario suffix, so TR2_s1 cannot match TR20_s1.
    if ('_' + key + '.') in j:
        wd_pattern_file_asc = str(waterdepth_file_path) + '/' + str(j)
        waterdepth = pd.read_csv(wd_pattern_file_asc,
                                 header=None,
                                 skiprows=6,
                                 sep=r'\s+',
                                 engine='python',
                                 dtype=np.float32).values

        if np.any(np.isnan(waterdepth[:, -1])):
            waterdepth = waterdepth[:, :-1]

    if type(waterdepth) == np.ndarray:
        waterdepth_pad = np.zeros(dem.shape)
        waterdepth_pad[padding:padding + waterdepth.shape[0],
                       padding:padding + waterdepth.shape[1]] = waterdepth
        return waterdepth_pad
    else:
        return waterdepth
