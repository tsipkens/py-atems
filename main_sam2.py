
import matplotlib.pyplot as plt

from atems import tools, agg


# Load images from a folder of DM3/DM4 files
imgs0, pixsizes, fns = tools.load_dm('data_local\\marine23b\\MGO1-11A')
imgs = imgs0[0:25]


# Get binary masks.
seg = agg.seg_sam2(imgs, pixsizes)


tools.show(imgs[0:len(seg)], seg.binary, pixsizes=pixsizes[0:len(seg)])
plt.show()
