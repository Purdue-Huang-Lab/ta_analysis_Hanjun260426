# -*- coding: utf-8 -*-
"""
Created on Sun Mar 30 22:07:50 2025

@author: chatGPT
Flip sign of all .txt file, exclude header row and column
"""
from hytools import hy_basic as hyb
import os
import pandas as pd
from glob import glob as glob
from tqdm import tqdm as tqdm
 
def check_filelist(dir_in, extension):
    flist = glob(f'{dir_in}\\*.{extension}')
    nfile = len(flist)
    filenames = [None] * nfile
    for i in range(nfile):
        filenames[i], _ = os.path.splitext(os.path.basename(flist[i]))
    return flist, filenames

def process_txt_tables(dir_in):
    # Output directory
    dir_out = f'{dir_in}\\sign_flipped'
    hyb.check_make_dir(dir_out)
    f_list, fnames = check_filelist(dir_in, 'txt')   
    nfile = len(f_list)
    
    for i in tqdm(range(nfile)):
        # Read the table with the first column as index
        df = pd.read_csv(f_list[i], sep="\t", index_col=0)

        # Flip the sign of all numeric data
        df_flipped = -df

        # Write back to processed directory, same filename
        out_path = f'{dir_out}\{fnames[i]}_flip.txt'
        df_flipped.to_csv(out_path, sep="\t")

# Example usage:
process_txt_tables(r"F:\OneDrive - purdue.edu\Data\Optical Spectra\TA\2025\250327 MOBSe\MOBSe\treat\py_output_sig5_6\txt")
