'''
Shift all time by same amount
'''
import numpy as np
from TA_class import TA 
from hytools.hy_basic import GUI_qt_get_dir
from glob import glob
from TA_preview import plot_ta_preview


#####

shift_t = -0.15  # new time will be added by this value.

#####

dir_in = GUI_qt_get_dir("Select directory with TA data to shift")
f0 = glob(dir_in + '/*_t_wl.csv')[0]
f1 = glob(dir_in + '/*_wl_t.csv')[0]

ta0 = TA.from_csv(f0, index='t_wl')
ta0.t = ta0.t + shift_t
ta0.to_csv(f0.replace("_t_wl.csv", "_t_wl_shifted.csv"))

ta1 = TA.from_csv(f1, index='wl_t')
ta1.t = ta1.t + shift_t
ta1.to_csv(f1.replace("_wl_t.csv", "_wl_t_shifted.csv"))

print("job done!")