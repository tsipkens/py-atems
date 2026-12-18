
import matplotlib.pyplot as plt

from atems import tools, agg

# Load images from the 'images' directory
imgs, pixsizes, fns = tools.load_imgs('images', detect=True)

seg = agg.seg_carboseg(imgs, pixsizes)

tools.show(imgs, seg.binary, pixsizes=pixsizes)
plt.show()
