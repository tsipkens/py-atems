
import numpy as np

# Import custom modules
import tools
import agg, pp.pp as pp

import matplotlib.pyplot as plt


# Load images from the 'images' directory
# imgs, pixsizes, fns, _ = tools.load_imgs('images')

imgs0, pixsizes, fns = tools.load_dm3('data_local\\marine23b\\MGO1-11A')
imgs = imgs0[0:25]


# Get binary masks.
binary = agg.seg_sam2(imgs, pixsizes)


plt.subplots(figsize=(12,7))
tools.imshow_binary2(imgs[0:len(binary)], binary)
plt.show()
