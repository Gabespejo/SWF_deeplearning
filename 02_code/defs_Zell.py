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
    if '_'+i+'_' in j:
        if ((i=='tr10-2') & ('luzern' in j)):
            pass
        else:
            if '.gz' in j:
                with gzip.open(str(waterdepth_file_path)+'/'+str(j)) as wd_pattern_file_gzip:
                    waterdepth = pd.read_csv(wd_pattern_file_gzip,
                                        header=None,
                                        skiprows=6,
                                        delimiter=" ",
                                        skipinitialspace =True,
                                        dtype=np.float32).values
                if np.any(np.isnan(waterdepth[:,-1])):
                    waterdepth = waterdepth[:,:-1]

            elif '.gz' not in j:
                wd_pattern_file_asc = str(waterdepth_file_path)+'/'+str(j)
                waterdepth = pd.read_csv(wd_pattern_file_asc,
                                        header=None,
                                        skiprows=6,
                                        delimiter=" ",
                                        skipinitialspace =True,
                                        dtype=np.float32).values

                if np.any(np.isnan(waterdepth[:,-1])):
                    waterdepth = waterdepth[:,:-1]


    if type(waterdepth)==np.ndarray:
        waterdepth_pad = np.zeros(dem.shape)
        waterdepth_pad[padding:padding+waterdepth.shape[0],
                       padding:padding+waterdepth.shape[1]] = waterdepth
        return waterdepth_pad
    else:
        return waterdepth


# NEW: matcher for Zell.
#
# Zell rainfall pattern names look like: tr2, tr100, tr2-2, tr100-3,
# tr2_pad, tr100-3_pad, P0
# Zell waterdepth files look like:       Zell_2m_sce_TR2_s1.max,
# Zell_2m_sce_TR100_s3.max, Zell_2m_sce_P0.max
#
# Rules applied below:
#   - matching is case-insensitive on the return-period part (tr100 <-> TR100)
#   - "-2"/"-3" in the pattern name maps to "_s2"/"_s3" in the filename;
#     no suffix maps to "_s1"
#   - a trailing "_pad" on the pattern name is stripped before matching,
#     since padded rows share the same underlying flood simulation as their
#     un-padded counterpart (they only exist to line up rainfall series length)
#   - "P0" matches "Zell_2m_sce_P0.max" directly, no scenario suffix
def _zell_pattern_to_key(i):
    base = i[:-4] if i.endswith('_pad') else i   # strip "_pad" if present

    if base.upper() == 'P0':
        return 'P0'

    if base.endswith('-3'):
        return base[:-2].upper() + '_s3'
    elif base.endswith('-2'):
        return base[:-2].upper() + '_s2'
    else:
        return base.upper() + '_s1'


def f_zell(ij, waterdepth_file_path, padding, dem):
    i = ij[0]
    j = ij[1]
    waterdepth = []

    key = _zell_pattern_to_key(i)
    # anchor on a leading underscore and the file extension so e.g. key
    # "TR2_s1" cannot accidentally match a file for "TR20_s1"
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
        waterdepth_pad[padding:padding+waterdepth.shape[0],
                       padding:padding+waterdepth.shape[1]] = waterdepth
        return waterdepth_pad
    else:
        return waterdepth
