import networkx as nx
import numpy as np
import random
import pyvista as pv
import pickle
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from itertools import product
from sklearn.manifold import TSNE
import umap
from scipy.interpolate import griddata
from matplotlib.colors import Normalize
import os
import time
from handling import (adapted_dfs,branch_search, load_net, rotate_point, fold, triangulate_face, graph_viz,
                      array_division, plane_coefs, same_plane_intersection, diff_plane_intersection,
                      plane_intersect, overlap_check, poly_dic)
from charles import Individual
from scipy.optimize import minimize,show_options
from models import m_s

plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "text.latex.preamble": r"""
        \usepackage{newpxtext}
        \usepackage{newpxmath}
    """,
})

poly=0
net='0'
hinge_trofs=[]
gamma_dic=[0.2, 0.6, 0.25, 1.75, 0.9]

(v_coords,
v_mat,
faces_mat,
faces,
faces_sides,
hinges,
edges,
v_sets,
branches,
edge_norm)=load_net(poly_dic,poly,net,tol=1e-2)

kwargs={'vertices_coordinates':v_coords,
        'v_adj_mat':v_mat,
        'faces_mat':faces_mat,
        'faces':faces,
        'faces_sides':faces_sides,
        'hinges':hinges,
        'edges':edges,
        'vertices_sets':v_sets,
        'branches':branches,
        'edge_norm':edge_norm,
        'tol':1e-2,
        'fold_tol': 1e-3,
        'c_1': 1,
        'c_2': gamma_dic[poly],
        'hinge_trofs': hinge_trofs,
        'fit_overhead': None}

seed=time.time_ns()
random.seed(seed)

show_options(solver='minimize',method='CG')

# pop=Population(pop_size=100,
#                 **kwargs)

# for _ in range(10000):
#     s1,s2=fps(pop.individuals)
#     print(s1.fitness,s2.fitness)

def point_cloud(points,
                colors,

                scatter=True,
                top_clip=100,
                cmap='viridis',
                sample=False,
                clim=None,

                stream=False,
                s_cmap='magma',
                s_clim=None,
                n_streamlines=100,
                max_steps=1000,
                radius=3,

                grad_arrows=False,
                scale=1,
                tolerance=1,
                cmap_a=None,
                clip_distance=None,

                hist=False):

    original_points=points.copy()
    original_colors=colors.copy()
    threshold = np.percentile(colors, top_clip)
    mask = colors <= threshold
    points = points[mask]
    colors = colors[mask]

    #norm = (colors - colors.min()) / (colors.max() - colors.min())
    colors_safe = np.clip(colors, a_min=1e-8, a_max=None)
    log_colors = np.log(colors_safe)
    norm=log_colors
    plotter = pv.Plotter()

    if scatter:
        if sample:
            sampled_idx = np.random.choice(len(points), min(10000, len(points)), replace=False)
            point_cloud = pv.PolyData(points[sampled_idx])
            point_cloud['fitness'] = norm[sampled_idx]
        else:
            point_cloud = pv.PolyData(points)
            point_cloud['fitness'] = norm

        if clim!=None:
            plotter.add_mesh(point_cloud, scalars='fitness', cmap=cmap,
                         point_size=10, opacity=0.5, name='points',clim=[0,clim])
        else:
            plotter.add_mesh(point_cloud, scalars='fitness', cmap=cmap,
                             point_size=10, opacity=0.5, name='points')

    if stream or grad_arrows:
        unique_x = np.unique(original_points[:, 0])
        unique_y = np.unique(original_points[:, 1])
        unique_z = np.unique(original_points[:, 2])
        grid = pv.StructuredGrid()
        grid.dimensions = [len(unique_x), len(unique_y), len(unique_z)]

        xx, yy, zz = np.meshgrid(unique_x, unique_y, unique_z, indexing='ij')
        grid.points = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))

        colors_safe = np.clip(original_colors, 1e-8, None)
        log_colors = np.log(colors_safe)
        grid['fitness'] = log_colors

        gradients = grid.compute_derivative(scalars='fitness')
        grid['gradient'] = gradients['gradient']

    if stream:

        rng = np.random.default_rng()
        seed_points = rng.uniform(low=grid.bounds[::2],
                                  high=grid.bounds[1::2],
                                  size=(n_streamlines, 3))
        seed_mesh = pv.PolyData(seed_points)

        streamlines = grid.streamlines_from_source(
            vectors='gradient',
            source=seed_mesh,
            max_steps=max_steps,
            initial_step_length=0.01,
            integration_direction='both'
        )
        if s_clim!=None:
            plotter.add_mesh(
                streamlines,
                cmap=s_cmap,
                line_width=radius,
                show_scalar_bar=True,
                clim=[0,s_clim]
            )
        else:
            plotter.add_mesh(
                streamlines,
                cmap=s_cmap,
                line_width=radius,
                show_scalar_bar=True
            )
    if grad_arrows:

        gradient_norms = np.linalg.norm(gradients['gradient'], axis=1)
        gradients['gradient_magnitude'] = np.log(gradient_norms)

        if clip_distance!=None:
            center = np.mean(points, axis=0)
            distances = np.linalg.norm(gradients.points - center, axis=1)
            mask = distances <= clip_distance
            filtered_gradients = gradients.extract_points(mask)
            arrows = filtered_gradients.glyph(
                orient='gradient',
                #scale='gradient_magnitude',
                factor=scale,
                tolerance=tolerance
            )
        else:
            arrows = gradients.glyph(
                orient='gradient',
                #scale='gradient_magnitude',
                factor=scale,
                tolerance=tolerance
            )

        if cmap_a!=None:
            plotter.add_mesh(
                arrows,
                scalars='gradient_magnitude',
                cmap=cmap_a,
                lighting=False,
                show_scalar_bar=True
            )
        else:
            plotter.add_mesh(
                arrows,
                color='blue',
                lighting=False,
                show_scalar_bar=True
            )

    plotter.show_grid()
    plotter.show()

    if hist:
        plt.figure(figsize=(10, 6))
        plt.hist(colors, bins=50, edgecolor='k', alpha=0.7)
        plt.title("Fitness Value Distribution")
        plt.xlabel("Fitness")
        plt.ylabel("Frequency")
        plt.grid(True)
        plt.show()

def planes(points,
           colors,
           index=0,

           gradient_field=False,
           scale=1,
           tolerance=0.1,
           color='blue',

           point_cloud=False,
           clim=None,
           cmap='viridis',
           sample=False,

           cloud_grid=False,
           n=3,
           grid_clim=[0,1.8],

           streamlines=False,
           radius=0.1,
           n_streams=1000,
           max_steps=1000,
           stream_cmap='viridis',

           camera='xy'):
    fontsize=18
    fontsize_title=22
    unique_x = np.unique(points[:, 0])
    unique_y = np.unique(points[:, 1])
    unique_z = np.unique(points[:, 2])

    median_idx = len(unique_z) // 2
    target_idx = median_idx + index
    z_value = unique_z[target_idx]
    print(z_value)
    grid = pv.StructuredGrid()
    grid.dimensions = [len(unique_x), len(unique_y), len(unique_z)]

    xx, yy, zz = np.meshgrid(unique_x, unique_y, unique_z, indexing='ij')
    grid.points = np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))

    colors_safe = np.clip(colors, 1e-8, None)
    log_colors = np.log(colors_safe)
    grid['fitness'] = log_colors

    if cloud_grid:
        #indices = np.linspace(1, len(unique_z) - 2, int(n*n), dtype=int)
        indices=[2,19,80,97]
        slice_z_values = unique_z[indices]
        #plotter = pv.Plotter(shape=(int(np.sqrt(n_slices)), int(np.sqrt(n_slices))))
        fig, axes = plt.subplots(n,n, figsize=(12, 8),constrained_layout=True) #(12, 8)
        fig.suptitle(r"$g(\Theta)$ Tetrahedron $\gamma=0.3$", fontsize=fontsize_title)
        axes = axes.ravel()
        cmap = plt.cm.viridis.copy()
        cmap.set_over(cmap(1.0))

        for i, z_val in enumerate(slice_z_values):

            slice = grid.slice(normal='z', origin=[0, 0, z_val])
            point_cloud=slice.points
            values=slice['fitness']
            x=point_cloud[:,0]
            y=point_cloud[:,1]
            sc=axes[i].scatter(x,y,c=values, cmap='viridis', s=50, alpha=0.8,vmax=grid_clim[1],vmin=grid_clim[0])
            axes[i].set_title(r'$\theta_3$='+str(round(z_val,2)),fontsize=fontsize)
            #axes[i].set_ylabel(r'$\theta_2$',fontsize=fontsize)
            axes[i].text(-0.08, 0.5, r'$\theta_2$', transform=axes[i].transAxes,
                         fontsize=fontsize, rotation=90, va='center', ha='center')
            axes[i].set_xlabel(r'$\theta_1$', fontsize=fontsize)
            axes[i].tick_params(axis='both', which='major', labelsize=fontsize)
            axes[i].tick_params(axis='both', which='minor', labelsize=fontsize)
            axes[i].xaxis.labelpad = 1 # Increase padding for x-axis label
            axes[i].yaxis.labelpad = 0.05  # Increase padding for y-axis label

            axes[i].minorticks_on()
            from matplotlib.ticker import AutoMinorLocator
            axes[i].xaxis.set_minor_locator(AutoMinorLocator())
            axes[i].yaxis.set_minor_locator(AutoMinorLocator())

        cbar = fig.colorbar(sc, ax=axes.tolist(), shrink=0.6, aspect=20, extend='max',orientation='horizontal',pad=0.02)
        cbar.set_label(r'$g(\Theta)$', fontsize=fontsize)
        cbar.set_ticks(np.round(np.linspace(grid_clim[0], grid_clim[1], 5),2))
        cbar.ax.tick_params(labelsize=fontsize)
        #plt.tight_layout(h_pad=2, w_pad=2,rect=[0, 0, 1, 0.95])
        plt.show()
        return None

    gradients = grid.compute_derivative(scalars='fitness')
    grid['gradient'] = -gradients['gradient']
    gradient_norms = np.linalg.norm(gradients['gradient'], axis=1)
    grid['gradient_magnitude'] = np.log(gradient_norms)

    #z_value = np.median(unique_z)
    slice = grid.slice(normal='z', origin=[0, 0, z_value])
    slice_ = grid.slice(normal='z', origin=[0, 0, z_value])
    #slice_magnitudes = slice['gradient_magnitude']

    plotter = pv.Plotter()

    if streamlines:
        rng = np.random.default_rng()
        z_value = slice_.bounds[4]
        seed_points = rng.uniform(
            low=[slice_.bounds[0], slice_.bounds[2], z_value],  # x_min, y_min, z_value
            high=[slice_.bounds[1], slice_.bounds[3], z_value],  # x_max, y_max, z_value
            size=(n_streams, 3)
        )
        seed_mesh = pv.PolyData(seed_points)

        streamlines = slice_.streamlines_from_source(
            vectors='gradient',
            source=seed_mesh,
            max_steps=max_steps,
            initial_step_length=0.01,
            integration_direction='both'
        )
        if streamlines.n_points > 0:
            # Find closest point in slice for each streamline point
            from scipy.spatial import cKDTree
            tree = cKDTree(slice.points)
            _, indices = tree.query(streamlines.points)
            streamlines['fitness'] = slice_['fitness'][indices]

        plotter.add_mesh(
            streamlines,
            scalars='fitness',
            cmap=stream_cmap,
            clim=grid_clim,
            line_width=radius
        )

    if gradient_field:
        arrows = slice.glyph(
            orient='gradient',
            #scale='gradient_magnitude',
            factor=scale,
            tolerance=tolerance
        )

        plotter.add_mesh(
            arrows,
            color=color,
            lighting=False,
            show_scalar_bar=True
        )

    if point_cloud:
        if sample:
            sampled_idx = np.random.choice(len(slice.points), min(5000, len(slice.points)), replace=False)
            samples_points=slice.points[sampled_idx]
            point_cloud=pv.PolyData(samples_points)
            point_cloud['fitness']=slice['fitness'][sampled_idx]
        else:
            point_cloud=pv.PolyData(slice.points)
            point_cloud['fitness'] = slice['fitness']

        if clim!=None:
            plotter.add_mesh(point_cloud, scalars='fitness', cmap=cmap,
                         point_size=10, opacity=0.5, name='points',clim=[0,clim])
        else:
            plotter.add_mesh(point_cloud, scalars='fitness', cmap=cmap,
                             point_size=10, opacity=0.5, name='points')

    plotter.camera_position=camera
    plotter.show_grid(minor_ticks=True,xlabel='θ₁',ylabel='θ₂')
    plotter.show()


def calculate(n,path,boundary,**kwargs):

    x_range = np.linspace(boundary[0], boundary[1], n)
    y_range = np.linspace(boundary[0], boundary[1], n)
    z_range = np.linspace(boundary[0], boundary[1], n)

    points = []
    colors = []

    for x in x_range:
        start = time.time()
        print('x:', x)
        for y in y_range:
            for z in z_range:
                val = Individual(genotype=[x, y, z], **kwargs).fitness
                points.append([x, y, z])
                colors.append(val)
        end = time.time()
        print(end - start)

    # extra=[-np.pi+1.23096327,np.pi-1.23096327,np.pi-1.23096327]

    points = np.array(points)
    colors = np.array(colors)

    path_=f'fit_grids/{path}'
    os.makedirs(path_, exist_ok=True)
    with open(f'{path_}/points.pkl', 'wb') as file:
        pickle.dump(points, file)
    with open(f'{path_}/colors.pkl', 'wb') as file:
        pickle.dump(colors, file)

    return points, colors
def calculate_(n, path, boundary, d, **kwargs):

    ranges = [np.linspace(boundary[0], boundary[1], n) for _ in range(d)]

    points = []
    colors = []
    for coords in product(*ranges):
        start=time.time()
        current_x = coords[0]
        print(f'x:{coords}')
        individual = Individual(genotype=list(coords), **kwargs)
        points.append(coords)
        colors.append(individual.fitness)
        end=time.time()
        print(end-start)

    points = np.array(points)
    colors = np.array(colors)
    os.makedirs(f"fit_grids/{path}", exist_ok=True)
    with open(f"fit_grids/{path}/points.pkl", "wb") as f:
        pickle.dump(points, f)
    with open(f"fit_grids/{path}/colors.pkl", "wb") as f:
        pickle.dump(colors, f)

    return points, colors
def load_fitgrid(path):

    path_ = os.path.join('fit_grids', f'{path}', f'points.pkl')
    with open(path_, "rb") as file:
        points = pickle.load(file)
    path_ = os.path.join('fit_grids', f'{path}', f'colors.pkl')
    with open(path_, "rb") as file:
        colors = pickle.load(file)
    return points,colors

def higher_viz(minima_points,minima_values,d):

    # Create a DataFrame for plotting
    df = pd.DataFrame(minima_points, columns=[f"Dim {i}" for i in range(d)])
    df["Function Value"] = minima_values

    projector = umap.UMAP(n_components=2, random_state=42)  # UMAP
    # projector = TSNE(n_components=2, perplexity=10, random_state=42)  # t-SNE

    projected_points = projector.fit_transform(minima_points)
    df["X_proj"] = projected_points[:, 0]
    df["Y_proj"] = projected_points[:, 1]

    # --------------------------------
    # Step 3: Interactive 2D Scatter Plot (Colored by Function Value)
    # --------------------------------
    fig_scatter = px.scatter(
        df,
        x="X_proj",
        y="Y_proj",
        color="Function Value",
        title="Minima Projection (UMAP/t-SNE)",
        hover_data=[col for col in df.columns if col not in ["X_proj", "Y_proj"]],
        color_continuous_scale=px.colors.sequential.Viridis
    )

    # --------------------------------
    # Step 4: Parallel Coordinates Plot
    # --------------------------------
    fig_parallel = px.parallel_coordinates(
        df,
        color="Function Value",
        dimensions=[col for col in df.columns if col not in ["X_proj", "Y_proj"]],
        color_continuous_scale=px.colors.sequential.Viridis,
        title="Parallel Coordinates"
    )

    # --------------------------------
    # Step 5: Combine Plots & Add Interactivity
    # --------------------------------
    # Create a subplot dashboard (optional)
    fig_combined = go.Figure()
    fig_combined.add_trace(fig_scatter.data[0])
    fig_combined.update_layout(title="Minima Visualization Dashboard")

    # Show both plots (they will open in your browser)
    fig_scatter.show()
    fig_parallel.show()

#calculate(n=100,path='100_vert',boundary=[-3.10,3.10],**kwargs)
points, colors=load_fitgrid('100_vert')

#
# point_cloud(points,
#             colors,
#
#             scatter=True,
#             top_clip=70,
#             cmap='hot',
#             sample=False,
#             clim=None,
#
#             stream=False,
#             s_cmap='viridis',
#             s_clim=0.5,
#             n_streamlines=500,
#             max_steps=1000,
#             radius=1,
#
#             grad_arrows=False,
#             scale=0.07,
#             tolerance=0.05,
#             cmap_a=None,
#             clip_distance=6,
#
#             hist=False)
#

# planes(points,
#        colors,
#        index=30,
#
#        gradient_field=False,
#        scale=0.18, #0.18
#        tolerance=0.02, #0.02
#        color='blue',
#
#        point_cloud=False,
#        clim=2,
#        cmap='viridis',
#        sample=False,
#
#        cloud_grid=True,
#        n=2,
#        grid_clim=[0, 1.8],
#
#        streamlines=False,
#        radius=3,
#        n_streams=7000,
#        max_steps=70,
#        stream_cmap='viridis',
#
#        camera='xy')

planes(points,
       colors,
       index=30,

       gradient_field=False,
       scale=0.18, #0.18
       tolerance=0.02, #0.02
       color='blue',

       point_cloud=False,
       clim=2,
       cmap='viridis',
       sample=False,

       cloud_grid=True,
       n=2,
       grid_clim=[0,3], #[0, 1.75]

       streamlines=False,
       radius=3,
       n_streams=7000,
       max_steps=70,
       stream_cmap='viridis',

       camera='xy')

# point_cloud(points,
#             colors,
#
#             scatter=False,
#             top_clip=70,
#             cmap='hot',
#             sample=False,
#             clim=None,
#
#             stream=False,
#             s_cmap='viridis',
#             s_clim=0.5,
#             n_streamlines=500,
#             max_steps=1000,
#             radius=1,
#
#             grad_arrows=True,
#             scale=0.07,
#             tolerance=0.05,
#             cmap_a=None,
#             clip_distance=6,
#
#             hist=False)

# angles=[-0.75809468, -1.80498658, -1.75628491, -0.78103993,  1.89071083 , 1.39174953,
#   0.39535873]

#ind=Individual(genotype=angles,**kwargs)
# planes_ = [
#     {'a': 0, 'b': 0, 'c': 1, 'd': 0, 'color': 'rgba(0,0,255,0.3)'}
# ]
# graph_viz(ind.phenotype,
#           v_mat,
#           specific_faces=None,
#           colored_faces=faces,
#           reference_planes=False,
#           center_of_mass=[],
#           vertice_labels=True,
#           face_labels=True,show=1)
# l=[]
# j=[]
# higher_viz(l,j,d=19)

#print(faces)


