
import matplotlib.pyplot as plt

# Import custom modules
import tools
import agg, pp

# Load images from the 'images' directory
imgs, pixsizes, fns = tools.load_imgs('images', detect=True)

# Run K-MEANS for all images
imgs_binary, _, _ = agg.seg_kmeans(imgs, pixsizes, v='v6.1')

aggs = agg.Aggs(imgs_binary, pixsizes, imgs, fns)  # formerly agg.analyze_binary(...)

aggs = pp.pcm(aggs)
print(aggs)

aggs.show(scalebar=True)  # browse images (arrow keys / slider)
plt.show()
