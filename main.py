
import matplotlib.pyplot as plt

from atems import tools, agg, pp

# Load images from the 'images' directory
imgs, pixsizes, fns = tools.load_imgs('images', detect=True)

# Run K-MEANS for all images
seg = agg.seg_kmeans(imgs, pixsizes, v='v6.1')  # SegResult; masks in seg.binary

aggs = agg.Aggs(seg, pixsizes, imgs, fns)  # formerly agg.analyze_binary(...)

aggs = pp.pcm(aggs)  # new Aggs with dp_pcm and dp columns
print(aggs)

aggs.show(scalebar=True)  # browse images (arrow keys / slider)
plt.show()
