
import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.collections import PatchCollection
from mpl_toolkits.mplot3d import Axes3D

from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree

from scipy.spatial import distance_matrix, cKDTree

from scipy.spatial.distance import pdist, squareform
from scipy.spatial.transform import Rotation as R

from scipy.ndimage import gaussian_filter, laplace

from scipy.optimize import minimize

import random
from atems import tools


# ------------------- COVER AGGREGATE IN CIRCLES -------------------
def show_circles(imgs, circle_data):
    plt.subplot(1, 2, 1)
    tools.imshow(imgs[0])
    for (x, y, r) in circle_data:
        c = Circle((x, y), r, color='red', fill=True, alpha=0.2, edgecolor='red')
        plt.gca().add_patch(c)

    xymax = np.max(np.array(circle_data)[:,0:2], axis=0) + 2 * np.max(np.array(circle_data)[:,2])
    xymin = np.min(np.array(circle_data)[:,0:2], axis=0) - 2 * np.max(np.array(circle_data)[:,2])
    plt.ylim([xymin[1], xymax[1]])
    plt.xlim([xymin[0], xymax[0]])

    plt.subplot(1, 2, 2)
    tools.imshow(imgs[0])
    plt.ylim([xymin[1], xymax[1]])
    plt.xlim([xymin[0], xymax[0]])

def overlay_circles(mask, target_radius, variance=3, epsilon=2, overlap_factor=0.7):
    """
    Finds circles within [target-variance, target+variance].
    overlap_factor: 1.0 = no intentional overlap, 0.5 = heavy overlap.
    """
    mask = (mask > 0).astype(np.uint8) * 255
    remaining_mask = mask.copy()
    circles = []

    min_r = max(1, target_radius - variance)
    max_r = target_radius + variance

    while True:
        # 1. Geography Constraint (STRICT containment)
        dist_to_edge = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        
        # 2. Coverage Target (REMAINING area)
        dist_remaining = cv2.distanceTransform(remaining_mask, cv2.DIST_L2, 5)
        
        # 3. Only pick centers where the circle fits inside the mask
        valid_centers_zone = (dist_to_edge >= (min_r - epsilon))
        constrained_dist = dist_remaining * valid_centers_zone
        
        _, max_val, _, max_loc = cv2.minMaxLoc(constrained_dist)
        
        # Stop if the remaining gaps are smaller than our narrow range
        if max_val < (min_r * overlap_factor):
            break
            
        cx, cy = max_loc
        
        # 4. Local Radius Selection
        local_capacity = dist_to_edge[cy, cx] + epsilon
        r = int(np.clip(local_capacity, min_r, max_r))
        
        circles.append((cx, cy, r))
        
        # 5. Overlapping Subtraction
        # We subtract a SHRUNK version of the circle from the remaining_mask
        # This tricks the algorithm into thinking there is still uncovered space 
        # near the edges of the circle we just placed.
        r_sub = int(r * overlap_factor)
        if r_sub < 1: r_sub = 1
        
        y_grid, x_grid = np.ogrid[-r_sub:r_sub+1, -r_sub:r_sub+1]
        sub_kernel = x_grid**2 + y_grid**2 <= r_sub**2
        
        y1, y2 = max(0, cy - r_sub), min(mask.shape[0], cy + r_sub + 1)
        x1, x2 = max(0, cx - r_sub), min(mask.shape[1], cx + r_sub + 1)
        ky1, ky2 = y1 - (cy - r_sub), y2 - (cy - r_sub)
        kx1, kx2 = x1 - (cx - r_sub), x2 - (cx - r_sub)
        
        remaining_mask[y1:y2, x1:x2][sub_kernel[ky1:ky2, kx1:kx2]] = 0
        
    return circles


# ------------------ BACKPROPAGATION TO 3D STRUCTURE ------------------
def write_xyz(spheres, filename="spheres_structure.xyz"):
    """
    Saves the 3D sphere data to an extended XYZ file format.
    spheres: numpy array of [x, y, z, r]
    """
    n = len(spheres)
    
    with open(filename, 'w') as f:
        # Standard XYZ Header: Number of atoms
        f.write(f"{n}\n")
        # Comment line (often used for metadata or lattice info)
        f.write("L-Shape Sphere Packing: X Y Z Radius\n")
        
        for (x, y, z, r) in spheres:
            f.write(f"{x:10.4f} {y:10.4f} {z:10.4f} {r:10.4f}\n")
            
    print(f"Successfully saved {n} spheres to {filename}")


# def project_circles_to_spheres_fast(circles_data, lambda_spread=0., zi=50):
#     n = len(circles_data)
#     data = np.array(circles_data)
#     x, y, r = data[:, 0], data[:, 1], data[:, 2]

#     # Pre-calculate constants outside the loop
#     # 2D distance squared: (xi-xj)^2 + (yi-yj)^2
#     dx = x[:, np.newaxis] - x
#     dy = y[:, np.newaxis] - y
#     d2d_sq = dx**2 + dy**2
    
#     # Sum of radii squared: (ri+rj)^2
#     sum_r = r[:, np.newaxis] + r
#     sum_r_sq = sum_r**2
    
#     # Mask for pairs that overlap in 2D (Must touch in 3D)
#     # We only care about the upper triangle to avoid double counting
#     adj_mask = (d2d_sq <= sum_r_sq) & (np.triu(np.ones((n, n), dtype=bool), k=1))
    
#     # Mask for all pairs (for non-penetration)
#     all_mask = np.triu(np.ones((n, n), dtype=bool), k=1)

#     def objective(z):
#         # Calculate Z differences squared: (zi-zj)^2
#         dz = z[:, np.newaxis] - z
#         dz_sq = dz**2
        
#         # 3D distance squared
#         d3d_sq = d2d_sq + dz_sq
        
#         # 1. Tangency Error (Only for neighbors)
#         # (actual_z_sq - target_z_sq)^2
#         target_z_sq = sum_r_sq - d2d_sq
#         # Using adj_mask to filter only relevant pairs
#         touch_error = np.sum((dz_sq[adj_mask] - target_z_sq[adj_mask])**2)
        
#         # 2. Non-penetration Penalty (For all pairs)
#         # Penalize only where d3d_sq < sum_r_sq
#         overlap_mask = (d3d_sq < sum_r_sq) & all_mask
#         overlap_error = 10 * np.sum((sum_r_sq[overlap_mask] - d3d_sq[overlap_mask])**2)
#         # 4. Anti-Clumping (Global Variance)
#         z_variance = np.var(z)
        
#         return touch_error + overlap_error - (lambda_spread * z_variance)

#     # Use a vectorized initial guess
#     initial_z = np.random.uniform(-zi, zi, n)
    
#     # Optimization
#     res = minimize(objective, initial_z, method='L-BFGS-B', tol=1e-6)
    
#     z_coords = res.x
#     return [(float(x[i]), float(y[i]), float(z_coords[i]), float(r[i])) for i in range(n)]



# %%

def get_only_overlapping(circles):
    """
    Function to determine which circles overlap with another circle. 
    """

    # Convert input to a NumPy array for vectorized operations
    circles_arr = np.array(circles).copy()
    
    # Extract x, y, and r columns
    x = circles_arr[:, 0]
    y = circles_arr[:, 1]
    r = circles_arr[:, 2]
    
    # Calculate pairwise differences in x and y coordinates
    dx = x[:, np.newaxis] - x[np.newaxis, :]
    dy = y[:, np.newaxis] - y[np.newaxis, :]
    
    # Calculate Euclidean distance matrix: d = sqrt(dx^2 + dy^2)
    dist = np.sqrt(dx**2 + dy**2)
    
    # Calculate the sum of radii for all pairs
    radius_sum = r[:, np.newaxis] + r[np.newaxis, :]
    
    # Fill diagonal with infinity so a circle doesn't "overlap" with itself
    np.fill_diagonal(dist, np.inf)
    
    # Identify overlaps: where distance is less than or equal to the sum of radii
    overlaps = dist <= radius_sum
    
    # A circle is kept if it overlaps with ANY other circle (at least one True in the row)
    has_overlap = np.any(overlaps, axis=1)
    
    # Return the subset of the array containing only overlapping circles
    return circles_arr[has_overlap]


def is_connected(adj, n):
    """BFS to ensure all nodes are reachable from node 0."""
    if n < 2: return True
    visited = {0}
    queue = [0]
    while queue:
        curr = queue.pop(0)
        for neighbor in adj[curr]:
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)
    return len(visited) == n

# def solve_with_kdtree_pruned(circles):
#     n = len(circles)
#     if n < 2: return []

#     coords = np.array([c[:2] for c in circles])
#     radii = np.array([c[2] for c in circles])
#     max_r = np.max(radii)

#     # 1. Build the KD-Tree and Initial Adjacency List
#     tree = cKDTree(coords)
#     adj = {i: set() for i in range(n)} # Use sets for easier edge removal
    
#     for i in range(n):
#         idx_candidates = tree.query_ball_point(coords[i], 2 * max_r)
#         for j in idx_candidates:
#             if i == j: continue
#             dist = np.linalg.norm(coords[i] - coords[j])
#             if dist <= (radii[i] + radii[j]):
#                 adj[i].add(j)
#                 adj[j].add(i)

#     # 2. Pruning Loop
#     # We continue as long as there is any node with more than 2 neighbors
#     nodes_to_prune = [i for i in adj if len(adj[i]) > 2]
    
#     # Shuffle to ensure randomness in which nodes we address first
#     random.shuffle(nodes_to_prune)

#     for i in nodes_to_prune:
#         neighbors = list(adj[i])
#         random.shuffle(neighbors)
        
#         for j in neighbors:
#             if len(adj[i]) <= 2:
#                 break # Move to next over-connected node
            
#             # Try removing the edge (i, j)
#             adj[i].remove(j)
#             adj[j].remove(i)
            
#             if is_connected(adj, n):
#                 # Removal successful, keep it
#                 continue
#             else:
#                 # Removal broke the graph, put it back
#                 adj[i].add(j)
#                 adj[j].add(i)

#     # 3. Format the output as pairs
#     final_pairs = []
#     seen_edges = set()
#     for u in adj:
#         for v in adj[u]:
#             edge = tuple(sorted((u, v)))
#             if edge not in seen_edges:
#                 final_pairs.append((u, v))
#                 seen_edges.add(edge)
                
#     return final_pairs, adj


def get_pruned_pairs(circles, z_vals):
    """
    Function taking circle data and initial z values and
    returning a pruned set of pairs that are connected.
    """

    n = len(circles)
    if n < 2: return []

    data = np.array(circles)
    coords_2d = data[:, :2]
    radii = data[:, 2]
    max_r = np.max(radii)

    # 1. Build initial dense adjacency (all 2D overlaps)
    tree = cKDTree(coords_2d)
    adj = {i: set() for i in range(n)}
    all_edges = []

    for i in range(n):
        idx_candidates = tree.query_ball_point(coords_2d[i], 2 * max_r)
        for j in idx_candidates:
            if i >= j: continue # Avoid duplicates
            dist_2d = np.linalg.norm(coords_2d[i] - coords_2d[j])
            if dist_2d <= (radii[i] + radii[j]):
                dz = abs(z_vals[i] - z_vals[j])
                adj[i].add(j)
                adj[j].add(i)
                all_edges.append((i, j, dz))
                
    # --- NEW SECTION: XY CONNECTIVITY TRIMMING ---
    # # Find all nodes reachable from node 0 in the initial XY overlap graph
    # visited_xy = {0}
    # queue_xy = [0]
    # while queue_xy:
    #     curr = queue_xy.pop(0)
    #     for neighbor in adj[curr]:
    #         if neighbor not in visited_xy:
    #             visited_xy.add(neighbor)
    #             queue_xy.append(neighbor)
    
    # # Keep only reachable nodes and re-index them to maintain node 0 logic
    # reachable_indices = sorted(list(visited_xy))
    # index_map = {old_idx: new_idx for new_idx, old_idx in enumerate(reachable_indices)}
    
    # # Filter and remap the data
    # circles = [circles[i] for i in reachable_indices]
    # z_vals = [z_vals[i] for i in reachable_indices]
    # n = len(circles) # Update n to the new trimmed count
    
    # # Rebuild adjacency with re-indexed nodes
    # new_adj = {i: set() for i in range(n)}
    # for old_u in reachable_indices:
    #     for old_v in adj[old_u]:
    #         if old_v in index_map:
    #             new_adj[index_map[old_u]].add(index_map[old_v])
    # adj = new_adj

    # # Re-calculate edges based on the trimmed/remapped set
    # all_edges = []
    # for u in adj:
    #     for v in adj[u]:
    #         if u < v:
    #             dz = abs(z_vals[u] - z_vals[v])
    #             all_edges.append((u, v, dz))
    # ---------------------------------------------

    # 2. Sort all edges by Z-distance (Largest DZ first)
    # We want to remove the ones with the largest vertical gaps first
    all_edges.sort(key=lambda x: x[2], reverse=True)

    # 3. Prune edges targeting Max Degree 2 (1 Up, 1 Down)
    for u, v, dz in all_edges:
        # Check if either node currently violates the 'max 2' rule
        # OR if we just want to thin the graph generally.
        # We only attempt removal if they have more than 2 neighbors.
        if len(adj[u]) > 2 or len(adj[v]) > 2:
            # Temporarily remove
            adj[u].remove(v)
            adj[v].remove(u)
            
            # If it breaks the graph, we MUST put it back
            if not is_connected(adj, n):
                adj[u].add(v)
                adj[v].add(u)

    # 4. Final collection of pairs
    final_pairs = []
    seen = set()
    for u in adj:
        for v in adj[u]:
            edge = tuple(sorted((u, v)))
            if edge not in seen:
                final_pairs.append(edge)
                seen.add(edge)
    
    return final_pairs, adj

# %

def backproject(circles_data, lambda_spread=0., zi=70):
    """
    Function taking circle data, spread spheres in z-direction, and relax them until
    they are tangent to their neighbors. 
    """

    circles_data = get_only_overlapping(circles_data)  # remove isolated circles that can't be part of the path

    n = len(circles_data)
    data = np.array(circles_data)
    x, y, r = data[:, 0], data[:, 1], data[:, 2]

    # Initial guess
    initial_z = np.random.uniform(-zi, zi, n)

    # 1. Calculate 2D surface-to-surface distances
    coords = data[:, :2]
    dist_matrix = squareform(pdist(coords))
    
    # We want to minimize the gap between spheres: dist - (r1 + r2)
    sum_r = r[:, np.newaxis] + r
    gap_matrix = dist_matrix - sum_r

    # Ensure no negative distances for the TSP heuristic
    gap_matrix = np.maximum(gap_matrix, 0)
    
    # We want to minimize the gap between spheres: dist - (r1 + r2)
    pairs, adj = get_pruned_pairs(circles_data, initial_z)

    # 3. Create the Path Mask
    # Only pairs adjacent in our 'path' list will be constrained to touch
    adj_mask = np.zeros((n, n), dtype=bool)
    for i in range(len(pairs)):
        u, v = pairs[i]
        adj_mask[u, v] = True # Symmetric doesn't matter for the error calc

    # Pre-calculate for objective
    dx = x[:, np.newaxis] - x
    dy = y[:, np.newaxis] - y
    d2d_sq = dx**2 + dy**2
    sum_r_sq = sum_r**2
    all_mask = np.triu(np.ones((n, n), dtype=bool), k=1)

    def objective(z):
        """
        Objective function used to optimize z-coordinates of spheres. 
        """
        dz = z[:, np.newaxis] - z
        dz_sq = dz**2
        d3d_sq = d2d_sq + dz_sq
        
        # 3. Tangency Error (Only for the selected neighbor pairs)
        target_z_sq = sum_r_sq - d2d_sq
        valid_target_z_sq = np.maximum(0, target_z_sq)  # ensure we don't take sqrt of negative if circles don't overlap in 2D
        
        # Error: how far the actual dz^2 is from the required dz^2 for tangency
        touch_error = 1e4 * np.sum((dz_sq[adj_mask] - valid_target_z_sq[adj_mask])**2)
        
        # 4. Non-penetration Penalty (Global)
        # Still vital so spheres don't pass through non-neighbors
        overlap_mask = (d3d_sq < sum_r_sq) & all_mask
        overlap_error = 25 * np.sum((sum_r_sq[overlap_mask] - d3d_sq[overlap_mask])**2)
        
        # 5. Global Spread
        z_variance = np.var(z)
        
        return touch_error + overlap_error - (lambda_spread * z_variance)
    
    # Optimization.
    print('Optimizing...')
    z_coords = initial_z.copy()
    res = minimize(objective, initial_z, method='L-BFGS-B', tol=1e-9)
    z_coords = res.x
    tools.textdone()
    
    return [(float(x[i]), float(y[i]), float(z_coords[i]), float(r[i])) for i in range(n)]


# ---------------- CODE FOR PROJECTION AND TEM NOISE ---------------------
def projected_density(pos, radius, view=[0, 0, 1], res=(512, 1012)):
    # 1. Coordinate Transformation
    view_vec = np.array(view) / np.linalg.norm(view)
    target_z = np.array([0, 0, 1])
    
    # Align view vector to Z-axis
    rot, _ = R.align_vectors(target_z.reshape(1,3), view_vec.reshape(1,3))
    pos_p = rot.apply(pos)

    # 2. Setup bounds and grid
    # Get tight bounds around the projected spheres
    min_b = np.min(pos_p[:, :2], axis=0) - np.max(radius)
    max_b = np.max(pos_p[:, :2], axis=0) + np.max(radius)

    Dx = max_b[0] - min_b[0]
    Dy = max_b[1] - min_b[1]
    
    # Match physical aspect ratio to pixel aspect ratio 
    # Desired aspect ratio (width/height)
    desired_ar = res[1] / res[0] 
    current_ar = Dx / Dy

    if current_ar > desired_ar:
        # Too wide: pad Y to match width
        new_dy = Dx / desired_ar
        pad_y = (new_dy - Dy) / 2
        min_b[1] -= pad_y
        max_b[1] += pad_y
    else:
        # Too tall: pad X to match height
        new_dx = Dy * desired_ar
        pad_x = (new_dx - Dx) / 2
        min_b[0] -= pad_x
        max_b[0] += pad_x

    # Now dx_pixel and dy_pixel will be identical
    extent = [min_b[0], max_b[0], min_b[1], max_b[1]]
    dx_pixel = (max_b[0] - min_b[0]) / res[1]
    dy_pixel = (max_b[1] - min_b[1]) / res[0]

    img_count = np.zeros(res)
    img_length = np.zeros(res)
    r_sq = radius**2
    
    # 3. Rasterization Loop
    for ii, p in enumerate(pos_p):
        # Determine footprint in pixel indices
        # We use floor/ceil or rounding to ensure we cover the whole radius
        x_min_idx = int(np.floor((p[0] - radius[ii] - min_b[0]) / dx_pixel))
        x_max_idx = int(np.ceil((p[0] + radius[ii] - min_b[0]) / dx_pixel))
        y_min_idx = int(np.floor((p[1] - radius[ii] - min_b[1]) / dy_pixel))
        y_max_idx = int(np.ceil((p[1] + radius[ii] - min_b[1]) / dy_pixel))

        # --- FIX: NumPy indexing is (y, x) for (row, col) ---
        x_min_idx = max(0, x_min_idx)
        x_max_idx = min(res[1] - 1, x_max_idx)
        y_min_idx = max(0, y_min_idx)
        y_max_idx = min(res[0] - 1, y_max_idx)
        
        if x_min_idx >= x_max_idx or y_min_idx >= y_max_idx:
            continue

        # Create localized grid
        ix = np.arange(x_min_idx, x_max_idx + 1)
        iy = np.arange(y_min_idx, y_max_idx + 1)
        
        grid_x = min_b[0] + (ix + 0.5) * dx_pixel
        grid_y = min_b[1] + (iy + 0.5) * dy_pixel
        
        # Vectorized distance check
        dist_sq = (grid_x[None, :] - p[0])**2 + (grid_y[:, None] - p[1])**2
        hit_mask = dist_sq <= r_sq[ii]
        
        if np.any(hit_mask):
            # Update sub-regions using (y_indices, x_indices)
            # img_count[rows, cols]
            img_count[y_min_idx:y_max_idx+1, x_min_idx:x_max_idx+1][hit_mask] += 1
            img_length[y_min_idx:y_max_idx+1, x_min_idx:x_max_idx+1][hit_mask] += \
                2 * np.sqrt(r_sq[ii] - dist_sq[hit_mask])
            
    return img_length, img_count, extent


def beer_lambert(density):
    return 1 - np.exp(-density)

def plot_projection(*args, cmap='grey', type='density', tem_args=None, padding=100, **kwargs):
    # Get projection.
    proj = projected_density(*args, **kwargs)

    # Parse which quantity to plot.
    if type == 'count':
        to_plot = proj[1]
    elif type == 'beer-lambert':
        to_plot = beer_lambert(proj[0])
    elif type == 'tem':
        img = np.pad(proj[0], pad_width=padding, mode='constant', constant_values=0)
        to_plot = tem_noise(img, **tem_args)[0]
    else:  # density
        to_plot = proj[0]

    # Generate plot.
    plt.imshow(to_plot, cmap=cmap)  #, extent=proj[2]
    plt.xticks([])  # Remove x-ticks
    plt.yticks([])  # Remove y-ticks

    return to_plot


def tem_noise(img_length, mu=1.0, dose=2000, noise_floor=0.15, grain_size=1.0, defocus=0.01, halo_intensity=0.5):
    """
    img_length: The projected chord lengths.
    defocus: Controls the blur radius (sigma).
    halo_intensity: Controls the 'glow' or phase contrast artifact at edges.
    """
    # 1. Beer-Lambert Transmission
    transmission = np.exp(-mu * img_length)
    
    # 2. Shot noise generation
    counts = np.random.poisson(transmission * dose).astype(float)
    noisy_signal = counts / dose
    
    # 3. Support film generation
    support_film = np.random.normal(0, noise_floor, img_length.shape)
    if grain_size > 0:
        support_film = gaussian_filter(support_film, sigma=grain_size)
    
    # Combined base image
    base_img = noisy_signal + support_film
    
    # 4. Out-of-focus / haloing effect
    # Apply primary defocus blur
    if defocus > 0:
        # The main blur
        blurred_img = gaussian_filter(base_img, sigma=defocus)
        
        # Create a "Halo" using the Laplacian (edge enhancement)
        # This simulates phase contrast artifacts common in defocused TEM
        if halo_intensity > 0:
            edge_highlights = laplace(blurred_img)
            # Add the edges back to create a glow/halo around the object boundaries
            final_img = blurred_img - (halo_intensity * edge_highlights)
        else:
            final_img = blurred_img
    else:
        final_img = base_img

    # 5. Calculate expected standard deviation (analytical)
    var_shot = transmission / dose
    if grain_size > 0:
        reduction_factor = 1.0 / (4 * np.pi * grain_size**2)
        var_support = (noise_floor**2) * reduction_factor
    else:
        var_support = noise_floor**2
        
    expected_std = np.sqrt(var_shot + var_support)
    
    # Final Clipping
    return np.clip(final_img, 0, None), expected_std
