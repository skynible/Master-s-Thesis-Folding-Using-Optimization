import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from handling import graph_viz, compare_configs, load_net,poly_dic,combined_graph_viz_grid,gluing_map
from Optimization import powell_optim
import ast
import re
import seaborn as sns
from charles import Individual
from grid_dirs import dirs_tet, dirs_cub, dirs_oct, dirs_dod, dirs_ico, dirs_tet_r, dirs_oct_r, dirs_cub_r, dirs_dod_r, dirs_ico_r
from scipy import stats



plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "text.latex.preamble": r"""
        \usepackage{newpxtext}
        \usepackage{newpxmath}
    """,
})

# (v_coords,
#  v_mat,
#  faces_mat,
#  faces,
#  faces_sides,
#  hinges,
#  edges,
#  v_sets,
#  branches,
#  edge_norm)=load_net(poly_dic,4,'00004',3,tol=1e-2)
#
# graph_viz(v_coords, v_mat, specific_faces=None, colored_faces=faces, reference_planes=True, center_of_mass=[],vertice_labels=True)

#poly_dic={0:'Tetrahedron',1:'Cube',2:'Octahedron',3:'Dodecahedron',4:'Icosahedron'}
def load(dir):

    compiled_histories_file_path = os.path.join('grid', f'{dir}', f'{dir}_compiled_histories.pkl')
    with open(compiled_histories_file_path, "rb") as file:
        compiled_histories = pickle.load(file)

    compiled_dist_file_path = os.path.join('grid', f'{dir}', f'{dir}_compiled_dist.pkl')
    with open(compiled_dist_file_path, "rb") as file:
        compiled_dist = pickle.load(file)

    compiled_face_dist_file_path = os.path.join('grid', f'{dir}', f'{dir}_compiled_face_dist.pkl')
    with open(compiled_face_dist_file_path, "rb") as file:
        compiled_face_dist = pickle.load(file)

    compiled_entropy_file_path = os.path.join('grid', f'{dir}', f'{dir}_compiled_entropy.pkl')
    with open(compiled_entropy_file_path, "rb") as file:
        compiled_entropy = pickle.load(file)

    mvp_phenotype_file_path = os.path.join('grid', f'{dir}', f'{dir}_mvp_phenotype.pkl')
    with open(mvp_phenotype_file_path, "rb") as file:
        mvp_phenotype = pickle.load(file)

    kwargs_file_path = os.path.join('grid', f'{dir}', f'{dir}_kwargs.pkl')
    with open(kwargs_file_path, "rb") as file:
        kwargs = pickle.load(file)

    return compiled_histories, compiled_dist, compiled_face_dist, compiled_entropy, mvp_phenotype, kwargs


def plot_trials(metric, configs, labels=None, title='Fitness History',
                error_bar_step=20, figsize=(8, 6), skip_gen=0,
                x_label='Generation', y_label='Fitness', save=None):
    plt.figure(figsize=figsize)

    # If no labels provided, create default labels
    if labels is None:
        labels = [f'Config {i + 1}' for i in range(len(configs))]
    elif len(labels) != len(configs):
        raise ValueError("Length of labels must match length of configs")

    colors = plt.cm.tab20(np.linspace(0, 1, len(configs)))  # Different colors for each config

    for i, (trials, label, color) in enumerate(zip(configs, labels, colors)):
        # Convert trials to numpy array for consistent handling
        trials_array = np.array(trials)

        if metric == 'mean':
            y = np.mean(trials_array, axis=1)
            yerr = np.std(trials_array, ddof=1, axis=1) / np.sqrt(trials_array.shape[1])

            if skip_gen > 0:
                y = y[skip_gen:]
                yerr = yerr[skip_gen:]

        elif metric == 'median':
            y = np.median(trials_array, axis=1)
            yerr = None
            if skip_gen > 0:
                y = y[skip_gen:]
        else:
            raise ValueError('Invalid metric. Accepted are "mean" and "median".')

        x = range(len(y))

        # Plot the main line
        line, = plt.plot(x, y, label=label, color=color, linewidth=2)

        # Adding error bars (mean only)
        if (error_bar_step > 0) and (metric == 'mean') and (yerr is not None):
            # Plot error bars at intervals
            error_x = x[::error_bar_step]
            error_y = y[::error_bar_step]
            error_yerr = yerr[::error_bar_step]
            plt.errorbar(error_x, error_y, yerr=error_yerr, fmt='o', capsize=5,
                         color=color, alpha=0.7, markersize=4)

    plt.title(title, fontsize=18)
    plt.xlabel(x_label, fontsize=16)
    plt.ylabel(f'{y_label}', fontsize=16)
    plt.legend(fontsize=12)
    plt.minorticks_on()
    plt.grid(which="minor", linestyle=":", linewidth=0.75, alpha=0.3)
    plt.grid(alpha=0.5)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)

    if save is not None:
        save_path = r'C:\Python_shit\tese_mestrado\Tese\tese latex document\novathesis-main\Chapters\Figures'
        plt.draw()
        plt.savefig(os.path.join(save_path, f'{save}.png'), dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()

def plot_last_configs_boxplots(configs, titles=None, figsize=None,
                               y_label='Fitness', save=None,
                               title_fontsize=12, subtitle_fontsize=11,
                               stats_fontsize=9, ylabel_fontsize=10, tick_fontsize=9,
                               plot_title='Final Fitness Distribution Across Configurations',
                               whis=None, exclude_outliers=False, outlier_threshold=3.0):

    last_configs = []
    for trials in configs:
        last_configs.append(trials[-1])

    if exclude_outliers:
        filtered_configs = []
        for fitness_values in last_configs:
            data_array = np.array(fitness_values)
            mean_val = np.mean(data_array)
            std_val = np.std(data_array)

            # Calculate bounds for outliers
            lower_bound = mean_val - outlier_threshold * std_val
            upper_bound = mean_val + outlier_threshold * std_val

            # Filter out values outside the bounds
            filtered_data = [x for x in fitness_values if lower_bound <= x <= upper_bound]
            filtered_configs.append(filtered_data)
        last_configs = filtered_configs

    n_configs = len(last_configs)

    # Determine grid layout for 2, 10, or 11 boxplots
    if n_configs == 2:
        n_rows, n_cols = 1, 2
    elif n_configs == 10:
        n_rows, n_cols = 2, 5
    elif n_configs == 11:
        n_rows, n_cols = 3, 4  # 3x4 grid with one empty spot
    else:
        n_cols = min(5, n_configs)
        n_rows = (n_configs + n_cols - 1) // n_cols

    # Set more compact figsize - SPECIAL CASE FOR 2 BOXPLOTS
    if figsize is None:
        if n_configs == 2:
            figsize = (10, 4)  # Wider and taller for 2 boxplots
        else:
            figsize = (2.5 * n_cols, 2.5 * n_rows)

    if titles is None:
        titles = [f'Config {i + 1}' for i in range(n_configs)]
    elif len(titles) != n_configs:
        raise ValueError("Length of titles must match length of configs")

    # Create subplots with shared axes and reduced spacing
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, squeeze=False,
                             sharex=True, sharey=True)
    axes = axes.flatten()

    # Find global y-limits for consistent scaling
    all_data = [item for sublist in last_configs for item in sublist]
    y_min = np.min(all_data)
    y_max = np.max(all_data)
    y_margin = (y_max - y_min) * 0.1  # 10% margin

    for i, (last_fitness_values, title, ax) in enumerate(zip(last_configs, titles, axes)):
        if i < n_configs:  # Only plot for existing configurations
            # Use the whis parameter to control outliers
            ax.boxplot(last_fitness_values, whis=whis)

            # Add title on the TOP RIGHT of the subplot
            ax.text(0.98, 0.98, title, transform=ax.transAxes, fontsize=subtitle_fontsize,
                    ha='right', va='top',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

            # Remove x-axis labels and ticks since they have no meaning
            ax.set_xticklabels([])
            ax.set_xlabel('')

            # Only show y-label for first column
            if i % n_cols == 0:
                ax.set_ylabel(y_label, fontsize=ylabel_fontsize)
            else:
                ax.set_ylabel('')

            ax.grid(True, alpha=0.3)
            ax.tick_params(axis='both', which='major', labelsize=tick_fontsize)

            # Remove x-axis ticks completely
            ax.tick_params(axis='x', which='both', bottom=False, top=False)

            # Set consistent y-limits
            ax.set_ylim(y_min - y_margin, y_max + y_margin)

            mean_val = np.mean(last_fitness_values)
            std_val = np.std(last_fitness_values)
            # Move statistics to TOP LEFT
            ax.text(0.05, 0.95, fr'$\begin{{aligned}} \mu&={mean_val:.3f} \\ \sigma&={std_val:.3f} \end{{aligned}}$',
                    transform=ax.transAxes, verticalalignment='top',
                    horizontalalignment='left', fontsize=stats_fontsize,
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        else:
            ax.set_visible(False)

    # Add main title inside the plot area
    fig.text(0.5, 0.98, plot_title,
             fontsize=title_fontsize, ha='center', va='top')

    # Use different tight_layout parameters for 2 boxplots vs others
    if n_configs == 2:
        plt.tight_layout(rect=[0, 0, 1, 0.90], h_pad=1.0, w_pad=1.0)
    if n_configs==10:
        plt.tight_layout(rect=[0, 0, 1, 0.90], h_pad=0.3, w_pad=0.3)
    if n_configs == 11:
        plt.tight_layout(rect=[0, 0, 1, 0.95], h_pad=0.3, w_pad=0.3)

    if save is not None:
        save_path = r'C:\Python_shit\tese_mestrado\Tese\tese latex document\novathesis-main\Chapters\Figures'
        plt.draw()
        plt.savefig(os.path.join(save_path, f'{save}_box.png'), dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def gamma_plot_alt(dirs,
                   g=False,
                   ref=None,
                   flat_ref=None,
                   error_bar_step=0,
                   cut=None,
                   title='',
                   n_edges=0):
    # Create figure with two subplots stacked vertically
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.333, 8), sharex=True)
    fontsize = 18

    for dir in dirs:
        gamma_history_file_path = os.path.join('gamma_search', f'{dir}', f'{dir}_gamma_history.pkl')
        with open(gamma_history_file_path, "rb") as file:
            gamma_history = pickle.load(file)

        gamma_values_file_path = os.path.join('gamma_search', f'{dir}', f'{dir}_gamma_values.pkl')
        with open(gamma_values_file_path, "rb") as file:
            gamma_values = pickle.load(file)

        face_dist_file_path = os.path.join('gamma_search', f'{dir}', f'{dir}_face_dist_history.pkl')
        with open(face_dist_file_path, "rb") as file:
            face_dist = pickle.load(file)

        mean_values = np.array([np.mean(sublist) for sublist in gamma_history])
        mean_values_t = np.array([np.mean(sublist) for sublist in face_dist])
        gamma_history_array = np.array(gamma_history)
        gamma_history_normalized = gamma_history_array / n_edges
        yerr_edge = np.std(gamma_history_normalized, ddof=1, axis=1)
        yerr_face = np.std(face_dist, ddof=1, axis=1)

        if cut != None:
            gamma_values = gamma_values[1:cut]
            mean_values = mean_values[1:cut]
            mean_values_t = mean_values_t[1:cut]
            yerr_edge = yerr_edge[1:cut]
            yerr_face = yerr_face[1:cut]
        else:
            gamma_values = gamma_values[1:]
            mean_values = mean_values[1:] / n_edges
            mean_values_t = mean_values_t[1:]
            yerr_edge = yerr_edge[1:]
            yerr_face = yerr_face[1:]

        if error_bar_step != 0:
            error_gamma_values = gamma_values[::error_bar_step]
            error_mean_value = mean_values[::error_bar_step]
            error_mean_value_t = mean_values_t[::error_bar_step]
            yerr_edge = yerr_edge[::error_bar_step]
            yerr_face = yerr_face[::error_bar_step]
        else:
            if g:
                # Plot G on first subplot with error bars
                ax1.errorbar(gamma_values, mean_values + mean_values_t, yerr=yerr_edge,
                             fmt='o', capsize=5, label=r'$G$ ' + f'{dir}', color='red')
            else:
                # Plot Γ₁ on first subplot with error bars
                ax1.errorbar(gamma_values, mean_values, yerr=yerr_edge,
                             fmt='o', capsize=5, label=r'$\Gamma_1$ ' + f'{dir}', color='red')
                # Plot Γ₂ on second subplot with error bars
                ax2.errorbar(gamma_values, mean_values_t, yerr=yerr_face,
                             fmt='o', capsize=5, label=r'$\Gamma_2$ ' + f'{dir}', color='blue')

    # Configure first subplot (Γ₁ or G with error bars)
    ax1.set_title(title + ' ' + r'$\gamma$', fontsize=fontsize)
    ax1.set_ylabel(r'$\frac{\mu_{-1}}{n}$', fontsize=fontsize+5)
    ax1.tick_params(axis='both', which='major', labelsize=fontsize)
    ax1.minorticks_on()
    ax1.grid(which="minor", linestyle=":", linewidth=0.75)
    ax1.grid()

    if ref != None:
        ax1.axhline(y=ref, color='red', linestyle='--', linewidth=2, label="Closed")
    if flat_ref != None:
        ax1.axhline(y=flat_ref, color='orange', linestyle='--', linewidth=2, label="Open")

    # Configure second subplot (Γ₂ with error bars)
    ax2.set_xlabel('$\gamma$', fontsize=fontsize+3)
    ax2.set_ylabel(r'$\mu_{-1}$', fontsize=fontsize)
    ax2.tick_params(axis='both', which='major', labelsize=fontsize)
    ax2.minorticks_on()
    ax2.grid(which="minor", linestyle=":", linewidth=0.75)
    ax2.grid()

    if ref != None:
        ax2.axhline(y=ref, color='red', linestyle='--', linewidth=2, label="Closed")
    if flat_ref != None:
        ax2.axhline(y=flat_ref, color='orange', linestyle='--', linewidth=2, label="Open")

    # Create custom legend handles
    proxy_red = Line2D([0], [0], marker='o', color='w', markerfacecolor='red',
                       markersize=10, label=r'$\Gamma_1$')
    proxy_blue = Line2D([0], [0], marker='o', color='w', markerfacecolor='blue',
                        markersize=10, label=r'$\Gamma_2$')

    # Add legends to each subplot
    ax1.legend(handles=[proxy_red], fontsize=fontsize)
    ax2.legend(handles=[proxy_blue], fontsize=fontsize)

    # Adjust layout to prevent overlap
    plt.tight_layout()
    plt.show()

def grid_plot(dir,
              box_plot=False,
              ref=None,
              save_best_ind=None,
              gif=None,
              best_ind_high=False,
              best_edge_high=False,
              best_opt_high=False,
              threshold=None,
              title='',
              save=None,
              model='s'):

    compiled_histories_file_path = os.path.join('grid',f'{dir}',f'{dir}_compiled_histories.pkl')
    with open(compiled_histories_file_path, "rb") as file:
        compiled_histories = pickle.load(file)

    compiled_dist_file_path = os.path.join('grid', f'{dir}', f'{dir}_compiled_dist.pkl')
    with open(compiled_dist_file_path, "rb") as file:
        compiled_dist = pickle.load(file)

    compiled_face_dist_file_path = os.path.join('grid', f'{dir}', f'{dir}_compiled_face_dist.pkl')
    with open(compiled_face_dist_file_path, "rb") as file:
        compiled_face_dist = pickle.load(file)

    compiled_entropy_file_path = os.path.join('grid', f'{dir}', f'{dir}_compiled_entropy.pkl')
    with open(compiled_entropy_file_path, "rb") as file:
        compiled_entropy = pickle.load(file)

    mvp_phenotype_file_path = os.path.join('grid',f'{dir}',f'{dir}_mvp_phenotype.pkl')
    with open(mvp_phenotype_file_path, "rb") as file:
        mvp_phenotype = pickle.load(file)

    mvp_genotype_file_path = os.path.join('grid', f'{dir}', f'{dir}_mvp_genotype.pkl')
    with open(mvp_genotype_file_path, "rb") as file:
        mvp_genotype = pickle.load(file)

    runtime_file_path = os.path.join('grid', f'{dir}', f'{dir}_runtime.pkl')
    with open(runtime_file_path, "rb") as file:
        runtimes = pickle.load(file)

    if best_edge_high:
        mvp_edge_phenotype_file_path = os.path.join('grid', f'{dir}', f'{dir}_mvp_edge_phenotype.pkl')
        with open(mvp_edge_phenotype_file_path, "rb") as file:
            mvp_edge_phenotype = pickle.load(file)

        mvp_edge_genotype_file_path = os.path.join('grid', f'{dir}', f'{dir}_mvp_edge_genotype.pkl')
        with open(mvp_edge_genotype_file_path, "rb") as file:
            mvp_edge_genotype = pickle.load(file)

    if best_opt_high:
        mvp_opt_phenotype_file_path = os.path.join('grid', f'{dir}', f'{dir}_mvp_opt_phenotype.pkl')
        with open(mvp_opt_phenotype_file_path, "rb") as file:
            mvp_opt_phenotype = pickle.load(file)

        mvp_opt_genotype_file_path = os.path.join('grid', f'{dir}', f'{dir}_mvp_opt_genotype.pkl')
        with open(mvp_opt_genotype_file_path, "rb") as file:
            mvp_opt_genotype = pickle.load(file)

        compiled_yields_pickle_dir = os.path.join('grid', f'{dir}', f'{dir}_compiled_yields.pkl')
        with open(compiled_yields_pickle_dir, 'rb') as file:
            compiled_yields = pickle.load(file)

    kwargs_file_path = os.path.join('grid',f'{dir}',f'{dir}_kwargs.pkl')
    with open(kwargs_file_path, "rb") as file:
        kwargs = pickle.load(file)

    ##############################################
    b_ind=Individual(genotype=mvp_genotype,**kwargs)
    for kwarg in kwargs:
        print(f'{kwarg}:',kwargs[kwarg])
    print('best_ind fitness:',b_ind.fitness)
    print('best_ind edge:', b_ind.edge_distance)
    print('best_ind face:', b_ind.face_dist)
    print('best_ind genes:',mvp_genotype)
    print('average runtime:',np.mean(np.array(runtimes)))
    if best_opt_high:
        b_ind_opt=Individual(genotype=mvp_opt_genotype, **kwargs)
        print('best_opt fitness:', b_ind_opt.fitness)
        print('best_opt edge:', b_ind_opt.edge_distance)
        print('best_opt face:', b_ind_opt.face_dist)
        print('best_opt genes:', mvp_genotype)
        if threshold!=None:
            # n_edges=0
            # for face in kwargs['edges']:
            #     for edge in face:
            #         n_edges+=1
            n_edges=len(kwargs['edges'])
            Yield=0
            for v in compiled_yields:
                if v/(n_edges/2)<threshold:
                    Yield+=1/len(compiled_yields)
            print('Yield:', Yield)
    ##################################################

    if save==None:
        labels=[]
        compare_configs(metric='mean', configs=compiled_histories, title='Fitness History'+' '+title,labels=labels,y_label=r'$\mu_j$')
        compare_configs(metric='mean', configs=compiled_dist, title=r'$\Gamma_1$ History'+' '+title,labels=labels,y_label=r'$\mu_j$')
        compare_configs(metric='mean', configs=compiled_face_dist, title=r'$\Gamma_2$ History'+' '+title,labels=labels,y_label=r'$\mu_j$')
        compare_configs(metric='mean', configs=compiled_entropy, title='S History'+' '+title,labels=labels,y_label=r'$s_j$')

    else:
        labels = []
        compare_configs(metric='mean', configs=compiled_histories, title='Fitness History' + ' ' + title, labels=labels,
                        y_label=r'$\mu_j$',save=f'{save}_fit_{model}')
        compare_configs(metric='mean', configs=compiled_dist, title=r'$\Gamma_1$ History' + ' ' + title, labels=labels,
                        y_label=r'$\mu_j$',save=f'{save}_edge_{model}')
        compare_configs(metric='mean', configs=compiled_face_dist, title=r'$\Gamma_2$ History' + ' ' + title,
                        labels=labels, y_label=r'$\mu_j$',save=f'{save}_face_{model}')
        compare_configs(metric='mean', configs=compiled_entropy, title='S History' + ' ' + title, labels=labels,
                        y_label=r'$s_j$',save=f'{save}_ent_{model}')
    if box_plot:

        fig, ax1 = plt.subplots(figsize=(8, 6))
        sns.histplot(compiled_dist[-1], bins=15, kde=False, color='lightblue', edgecolor='black', ax=ax1)
        ax2 = ax1.twinx()
        sns.boxplot(x=compiled_dist[-1], ax=ax2, color='darkblue', width=0.1,boxprops=dict(alpha=0.5),positions=[0.3])
        ax1.set_xlabel(r"$\Gamma_1$ Last Gen",fontsize=14)
        ax1.set_ylabel("Frequency",fontsize=14)
        #ax2.set_ylabel("Boxplot")
        ax1.set_title(f"$\Gamma_1$ Distribution"+' '+title,fontsize=16)
        ax1.tick_params(axis='both', labelsize=14)
        if save==None:
            plt.show()
        else:
            plt.savefig(os.path.join('plots', f'{save}_ehist_{model}.png'))

        fig, ax1 = plt.subplots(figsize=(8, 6))
        sns.histplot(compiled_face_dist[-1], bins=15, kde=False, color='lightblue', edgecolor='black', ax=ax1)
        ax2 = ax1.twinx()
        sns.boxplot(x=compiled_face_dist[-1], ax=ax2, color='darkblue', width=0.1, boxprops=dict(alpha=0.5),
                    positions=[0.3])
        ax1.set_xlabel("$\Gamma_2$ Last Gen",fontsize=14)
        ax1.set_ylabel("Frequency",fontsize=14)
        #ax2.set_ylabel("Boxplot")
        ax1.set_title(f"$\Gamma_2$ Distribution"+' '+title,fontsize=16)
        ax1.tick_params(axis='both', labelsize=14)
        if ref!=None:
            ax1.axvline(x=ref, color='red', linestyle='--', linewidth=2)
        if save == None:
            plt.show()
        else:
            plt.savefig(os.path.join('plots', f'{save}_fhist_{model}.png'))

    fig, ax1 = plt.subplots(figsize=(8, 6))
    dists_lg=compiled_dist[-1]
    face_dists_lg=compiled_face_dist[-1]
    ax1.scatter(dists_lg,face_dists_lg)
    if best_edge_high:
        best_edge = Individual(genotype=mvp_edge_genotype, **kwargs)
        ax1.scatter(best_edge.edge_distance, best_edge.face_dist, color='green',marker='x',s=70)
    if best_ind_high:
        best_ind=Individual(genotype=mvp_genotype,**kwargs)
        ax1.scatter(best_ind.edge_distance,best_ind.face_dist,color='red')

    ax1.set_title('Best Individuals'+' '+title)
    ax1.set_xlabel(r'$\Gamma_1$')
    ax1.set_ylabel(r'$\Gamma_2$')
    ax1.legend()
    ax1.minorticks_on()
    ax1.grid(which="minor", linestyle=":", linewidth=0.75)
    if ref!=None:
        ax1.axhline(y=ref, color='r', linestyle=':')
    ax1.grid()
    if save == None:
        plt.show()
    else:
        plt.savefig(os.path.join('plots', f'{save}_zone_{model}.png'))

    if save_best_ind!=None:
        graph_viz(mvp_phenotype, kwargs['v_adj_mat'], specific_faces=None, colored_faces=kwargs['faces'],
                  reference_planes=True, center_of_mass=[],save=save_best_ind,show=1)
    else:
        graph_viz(mvp_phenotype, kwargs['v_adj_mat'], specific_faces=None, colored_faces=kwargs['faces'],
                  reference_planes=True, center_of_mass=[],show=1)
        if best_edge_high:
            graph_viz(mvp_edge_phenotype, kwargs['v_adj_mat'], specific_faces=None, colored_faces=kwargs['faces'],
                      reference_planes=True, center_of_mass=[],show=1)
        if best_opt_high:
            graph_viz(mvp_opt_phenotype, kwargs['v_adj_mat'], specific_faces=None, colored_faces=kwargs['faces'],
                      reference_planes=True, center_of_mass=[],show=1)
    if gif!=None:
        graph_viz(mvp_phenotype, kwargs['v_adj_mat'], specific_faces=None, colored_faces=kwargs['faces'],
                  reference_planes=True, center_of_mass=[],gif=gif,show=1)

def grid_plot_alt(dirs,
                  metric='mean',
                  threshold=0.05,
                  title='',
                  error_bar_step=20,
                  skip_gen=0,
                  save=None,
                  new_format=False):

    ###################################################################################################
    ############################################  LOAD ################################################
    ###################################################################################################
    compiled_histories_configs=[]
    compiled_dist_configs=[]
    compiled_face_dist_configs=[]
    compiled_entropy_configs=[]

    nets=[]
    gammas=[]
    models=[]
    for dir in dirs:
        compiled_histories_file_path = os.path.join('grid',f'{dir}',f'{dir}_compiled_histories.pkl')
        with open(compiled_histories_file_path, "rb") as file:
            compiled_histories = pickle.load(file)

        compiled_dist_file_path = os.path.join('grid', f'{dir}', f'{dir}_compiled_dist.pkl')
        with open(compiled_dist_file_path, "rb") as file:
            compiled_dist = pickle.load(file)

        compiled_face_dist_file_path = os.path.join('grid', f'{dir}', f'{dir}_compiled_face_dist.pkl')
        with open(compiled_face_dist_file_path, "rb") as file:
            compiled_face_dist = pickle.load(file)

        compiled_entropy_file_path = os.path.join('grid', f'{dir}', f'{dir}_compiled_entropy.pkl')
        with open(compiled_entropy_file_path, "rb") as file:
            compiled_entropy = pickle.load(file)

        mvp_phenotype_file_path = os.path.join('grid',f'{dir}',f'{dir}_mvp_phenotype.pkl')
        with open(mvp_phenotype_file_path, "rb") as file:
            mvp_phenotype = pickle.load(file)

        mvp_genotype_file_path = os.path.join('grid', f'{dir}', f'{dir}_mvp_genotype.pkl')
        with open(mvp_genotype_file_path, "rb") as file:
            mvp_genotype = pickle.load(file)

        runtime_file_path = os.path.join('grid', f'{dir}', f'{dir}_runtime.pkl')
        with open(runtime_file_path, "rb") as file:
            runtimes = pickle.load(file)

        mvp_opt_phenotype_file_path = os.path.join('grid', f'{dir}', f'{dir}_mvp_opt_phenotype.pkl')
        with open(mvp_opt_phenotype_file_path, "rb") as file:
            mvp_opt_phenotype = pickle.load(file)

        mvp_opt_genotype_file_path = os.path.join('grid', f'{dir}', f'{dir}_mvp_opt_genotype.pkl')
        with open(mvp_opt_genotype_file_path, "rb") as file:
            mvp_opt_genotype = pickle.load(file)

        compiled_yields_pickle_dir = os.path.join('grid', f'{dir}', f'{dir}_compiled_yields.pkl')
        with open(compiled_yields_pickle_dir, 'rb') as file:
            compiled_yields = pickle.load(file)

        kwargs_file_path = os.path.join('grid',f'{dir}',f'{dir}_kwargs.pkl')
        with open(kwargs_file_path, "rb") as file:
            kwargs = pickle.load(file)

        compiled_dist_norm = [[element/len(kwargs['edges']) for element in sublist] for sublist in compiled_dist]
        #compiled_face_dist_norm=[[element/len(kwargs['faces']) for element in sublist] for sublist in compiled_face_dist]

        compiled_histories_configs.append(compiled_histories)
        compiled_dist_configs.append(compiled_dist_norm)
        compiled_face_dist_configs.append(compiled_face_dist)
        compiled_entropy_configs.append(compiled_entropy)

        if new_format:
            dir_info = dir.split('_')
            nets.append(dir_info[5])
            gammas.append(0.5)
            models.append(dir_info[-1])
        else:

            dir_info=dir.split('_')
            nets.append(dir_info[1])
            gammas.append(dir_info[3])
            models.append(dir_info[2])

    ###################################################################################################
    ###################################################################################################

        # print('############################################################')
        # print(f'##########  {dir}')
        # print('############################################################')
        # b_ind=Individual(genotype=mvp_genotype,**kwargs)
        # for kwarg in kwargs:
        #     print(f'{kwarg}:',kwargs[kwarg])
        # print('best_ind fitness:',b_ind.fitness)
        # print('best_ind edge:', b_ind.edge_distance)
        # print('best_ind face:', b_ind.face_dist)
        # print('best_ind genes:',mvp_genotype)
        # print('average runtime:',np.mean(np.array(runtimes)))
        #
        # b_ind_opt=Individual(genotype=mvp_opt_genotype, **kwargs)
        # print('best_opt fitness:', b_ind_opt.fitness)
        # print('best_opt edge:', b_ind_opt.edge_distance)
        # print('best_opt face:', b_ind_opt.face_dist)
        # print('best_opt genes:', mvp_genotype)
        if threshold!=None:
            n_edges=len(kwargs['edges'])
            Yield=0
            for v in compiled_yields:
                if v/(n_edges/2)<threshold:
                    Yield+=1/len(compiled_yields)
            print(dir)
            print('Yield:', Yield)
        print('############################################################')
        print('############################################################')
    ###################################################################################################
    ###################################################################################################

    plot_trials(metric=metric, configs=compiled_histories_configs, labels=nets, title=fr'{title} $g(\Theta_{{bj}}^k)$ History for $\gamma={gammas[0]}$',
                error_bar_step=error_bar_step, figsize=(8, 6), skip_gen=skip_gen+1,
                x_label=r'Generation $j$', y_label=r'$\mu_j$', save=save+'_fit')

    plot_trials(metric=metric, configs=compiled_dist_configs, labels=nets, title=fr'{title} $\Gamma_1(\Theta_{{bj}}^k)$ History for $\gamma={gammas[0]}$',
                error_bar_step=error_bar_step, figsize=(8, 6), skip_gen=skip_gen,
                x_label=r'Generation $j$', y_label=r'$\frac{\mu_j}{n}$', save=save+'_edge')

    plot_trials(metric=metric, configs=compiled_face_dist_configs, labels=nets, title=fr'{title} $\Gamma_2(\Theta_{{bj}}^k)$ History for $\gamma={gammas[0]}$',
                error_bar_step=error_bar_step, figsize=(8, 6), skip_gen=skip_gen+1,
                x_label=r'Generation $j$', y_label=r'$\mu_j$', save=save+'_face')

    plot_trials(metric=metric, configs=compiled_entropy_configs, labels=nets, title=fr'{title} $S_{{j}}^k$ History for $\gamma={gammas[0]}$',
                error_bar_step=error_bar_step, figsize=(8, 6), skip_gen=skip_gen,
                x_label=r'Generation $j$', y_label=r'$\mu_j$', save=save+'_entp')

    if new_format:
        title_fontsize = 18
        subtitle_fontsize = 13
        stats_fontsize = 12
        ylabel_fontsize = 15
        tick_fontsize = 13
        whis = None
        exclude_outliers = False
        outlier_threshold = 5
        fig_size=(6.5,5)

    else:
        title_fontsize=18
        subtitle_fontsize=13
        stats_fontsize=12
        ylabel_fontsize=15
        tick_fontsize=13
        whis=None
        exclude_outliers=False
        outlier_threshold=5
        fig_size=None

    plot_last_configs_boxplots(compiled_histories_configs, titles=nets, figsize=fig_size,
                               y_label=r'$g(\Theta_{b-1}^k)$', save=save+'_fit',
                               plot_title=fr'{title} $g(\Theta_{{b-1}}^k)$ Distribution for $\gamma={gammas[0]}$',
                               title_fontsize=title_fontsize, subtitle_fontsize=subtitle_fontsize,
                               stats_fontsize=stats_fontsize, ylabel_fontsize=ylabel_fontsize,
                               tick_fontsize=tick_fontsize,
                               whis=whis, exclude_outliers=exclude_outliers, outlier_threshold=outlier_threshold)

    plot_last_configs_boxplots(compiled_dist_configs, titles=nets, figsize=fig_size,
                               y_label=r'$\frac{\Gamma_1(\Theta_{b-1}^k)}{n}$',save=save+'_edge',
                               plot_title=fr'{title} $\Gamma_1(\Theta_{{b-1}}^k)$ Distribution for $\gamma={gammas[0]}$',
                               title_fontsize=title_fontsize, subtitle_fontsize=subtitle_fontsize,
                               stats_fontsize=stats_fontsize, ylabel_fontsize=ylabel_fontsize,
                               tick_fontsize=tick_fontsize,
                               whis=whis, exclude_outliers=exclude_outliers, outlier_threshold=outlier_threshold)

    plot_last_configs_boxplots(compiled_face_dist_configs, titles=nets, figsize=fig_size,
                               y_label=fr'$\Gamma_2(\Theta_{{b-1}}^k)$', save=save+'_face',
                               plot_title=fr'{title} $\Gamma_2(\Theta_{{b-1}}^k)$ Distribution for $\gamma={gammas[0]}$',
                               title_fontsize=title_fontsize, subtitle_fontsize=subtitle_fontsize,
                               stats_fontsize=stats_fontsize, ylabel_fontsize=ylabel_fontsize,
                               tick_fontsize=tick_fontsize,
                               whis=whis, exclude_outliers=exclude_outliers, outlier_threshold=outlier_threshold)

def load_inds(dirs,
              threshold,
              ind_viz=False,
              combined_ind_viz=False,
              vertice_labels=True,
              face_labels=True,
              further_optim=False,
              Open=0):

    for dir in dirs:
        best_inds_file_path = os.path.join('grid', f'{dir}', f'{dir}_best_inds.pkl')
        with open(best_inds_file_path, "rb") as file:
            best_inds = pickle.load(file)

        opt_inds_file_path = os.path.join('grid', f'{dir}', f'{dir}_opt_inds.pkl')
        with open(opt_inds_file_path, "rb") as file:
            opt_inds = pickle.load(file)

        kwargs_file_path = os.path.join('grid', f'{dir}', f'{dir}_kwargs.pkl')
        with open(kwargs_file_path, "rb") as file:
            kwargs = pickle.load(file)
        #print(len(kwargs['edges']))
        found_structures=[]
        n_edges = len(kwargs['edges'])
        proportions={}
        face_sets={}
        inds={}
        worst_inds=[]
        N=0
        for ind in opt_inds:

            if ind.edge_distance / (n_edges / 2) < threshold:
                N+=1
                found = False
                face_sets1 = gluing_map(ind, **kwargs)
                for found_ind in range(len(found_structures)):
                    face_sets2=gluing_map(found_structures[found_ind],**kwargs)
                    found=all(set(face1) == set(face2) for face1, face2 in zip(face_sets1, face_sets2))
                    if found:
                        for i in range(len(worst_inds)):
                            same=all(set(face1) == set(face2) for face1, face2 in zip(gluing_map(worst_inds[i],**kwargs),face_sets1))
                            if same:
                                if worst_inds[i].edge_distance<ind.edge_distance:
                                    worst_inds.pop(i)
                                    worst_inds.append(ind)
                                break


                        proportions[str(found_structures[found_ind].face_dist)]+=1
                        if ind.edge_distance<found_structures[found_ind].edge_distance:
                            prop=proportions[str(found_structures[found_ind].face_dist)]
                            proportions.pop(str(found_structures[found_ind].face_dist))
                            face_sets.pop(str(found_structures[found_ind].face_dist))
                            inds.pop(str(found_structures[found_ind].face_dist))
                            found_structures.pop(found_ind)
                            found_structures.append(ind)
                            proportions[str(ind.face_dist)]=prop
                            face_sets[str(ind.face_dist)]=face_sets1
                            inds[str(ind.face_dist)]=ind


                        break
                if not found:
                    found_structures.append(ind)
                    worst_inds.append(ind)
                    face_sets[str(ind.face_dist)] = face_sets1
                    proportions[str(ind.face_dist)] = 1
                    inds[str(ind.face_dist)]=ind


        for _ in proportions:
            proportions[_]=proportions[_]/N

        graphs_data = []
        worst_graphs_data = []
        if combined_ind_viz:
            for ind in found_structures:

                if further_optim:
                    optim_ind=powell_optim(ind,**kwargs)
                    if Open == 0:
                        graph_dict = {
                            'vertices_coordinates': optim_ind.phenotype,
                            'vertices_adj_mat': kwargs['v_adj_mat'],
                            'specific_faces': None,
                            'colored_faces': kwargs['faces'],
                            'center_of_mass': []
                        }
                        graphs_data.append(graph_dict)
                    else:
                        open_ind = Individual(optim_ind.genotype - Open, **kwargs)
                        graph_dict = {
                            'vertices_coordinates': open_ind.phenotype,
                            'vertices_adj_mat': kwargs['v_adj_mat'],
                            'specific_faces': None,
                            'colored_faces': kwargs['faces'],
                            'center_of_mass': []
                        }
                        worst_graphs_data.append(graph_dict)

                else:
                    if Open==0:
                        graph_dict = {
                            'vertices_coordinates': ind.phenotype,
                            'vertices_adj_mat': kwargs['v_adj_mat'],
                            'specific_faces': None,
                            'colored_faces': kwargs['faces'],
                            'center_of_mass': []
                        }
                        graphs_data.append(graph_dict)
                    else:
                        open_ind=Individual(ind.genotype-Open,**kwargs)
                        graph_dict = {
                            'vertices_coordinates': open_ind.phenotype,
                            'vertices_adj_mat': kwargs['v_adj_mat'],
                            'specific_faces': None,
                            'colored_faces': kwargs['faces'],
                            'center_of_mass': []
                        }
                        graphs_data.append(graph_dict)

            for ind_ in worst_inds:
                worst_graph_dict = {
                    'vertices_coordinates': ind_.phenotype,
                    'vertices_adj_mat': kwargs['v_adj_mat'],
                    'specific_faces': None,
                    'colored_faces': kwargs['faces'],
                    'center_of_mass': []
                }
                worst_graphs_data.append(worst_graph_dict)


            fig=combined_graph_viz_grid(graphs_data,
                                    reference_planes=False,
                                    vertice_labels=vertice_labels,
                                    face_labels=face_labels,
                                    save=None,
                                    gif=None,
                                    show=None,
                                    main_title="Unique Structures Outputted by The Genetic Algorithm for the Octahedron\'s nets",
                                    subplot_titles=['Octahedron','Boat 1','Boat 2','Edge-connected tetrahedra'])
            fig = style_networkx_grid(
                fig,
                fontsize=16,
                title_fontsize=20,
                subplot_title_fontsize=18,
                axis_label_fontsize=16,
                axis_tick_fontsize=14,
                text_label_fontsize=12
            )

            fig.show()

            # fig = combined_graph_viz_grid(worst_graphs_data,
            #                               reference_planes=False,
            #                               vertice_labels=vertice_labels,
            #                               face_labels=face_labels,
            #                               save=None,
            #                               gif=None,
            #                               show=None,
            #                               main_title="Unique Structures Outputted by The Genetic Algorithm for the Octahedron\'s nets",
            #                               subplot_titles=['Octahedron', 'Boat 1', 'Boat 2',
            #                                               'Edge-connected tetrahedra'])
            # fig = style_networkx_grid(
            #     fig,
            #     fontsize=16,
            #     title_fontsize=20,
            #     subplot_title_fontsize=18,
            #     axis_label_fontsize=16,
            #     axis_tick_fontsize=14,
            #     text_label_fontsize=12
            # )
            #
            # fig.show()

        if ind_viz:
            for ind in found_structures:
                if further_optim:
                    optim_ind = powell_optim(ind, **kwargs)
                    if Open==0:
                        graph_viz(optim_ind.phenotype, kwargs['v_adj_mat'], specific_faces=None, colored_faces=kwargs['faces'], reference_planes=False,
                                  center_of_mass=[], vertice_labels=vertice_labels, face_labels=face_labels, show=1)
                    else:
                        open_ind=Individual(optim_ind.genotype-Open,**kwargs)
                        graph_viz(open_ind.phenotype, kwargs['v_adj_mat'], specific_faces=None, colored_faces=kwargs['faces'],
                                  reference_planes=False,
                                  center_of_mass=[], vertice_labels=vertice_labels, face_labels=face_labels, show=1)
                else:
                    if Open==0:
                        graph_viz(ind.phenotype, kwargs['v_adj_mat'], specific_faces=None, colored_faces=kwargs['faces'], reference_planes=False,
                                  center_of_mass=[], vertice_labels=vertice_labels, face_labels=face_labels, show=1)
                    else:
                        open_ind=Individual(ind.genotype-Open,**kwargs)
                        graph_viz(open_ind.phenotype, kwargs['v_adj_mat'], specific_faces=None, colored_faces=kwargs['faces'],
                                  reference_planes=False,
                                  center_of_mass=[], vertice_labels=vertice_labels, face_labels=face_labels, show=1)
        c=0
        total=0
        for _ in proportions:
            c+=1
            print('#####################')
            print(c)
            print('face dist:', _)
            print('proportion:',proportions[_])
            #print('face_gluing_sets:',face_sets[_])
            print('genotype:',inds[_].edge_distance / (n_edges / 2))
            print('#####################')
            total+=proportions[_]
        print('total:',total)
        print('#####################')
        print('#####################')
        print('#####################')
        for ind in worst_inds:
            print(ind.edge_distance / (n_edges / 2))


def style_networkx_grid(fig,
                        fontsize=14,
                        title_fontsize=18,
                        subplot_title_fontsize=16,
                        axis_label_fontsize=14,
                        axis_tick_fontsize=12,
                        text_label_fontsize=10):
    """
    Apply consistent Newpx font styling to NetworkX grid plots

    Args:
        fig: The Plotly figure to style
        fontsize: Base font size
        title_fontsize: Main title font size
        subplot_title_fontsize: Individual graph title font size
        axis_label_fontsize: Axis label font size
        axis_tick_fontsize: Axis tick font size
        text_label_fontsize: Vertex/face label font size
    """

    # Base font configuration
    base_font_config = {
        'family': "New Century Schoolbook, TeX Gyre Schola, serif",
        'color': "#2a2a2a"
    }

    # Update main layout
    fig.update_layout(
        font=dict(
            **base_font_config,
            size=fontsize
        ),
        title=dict(
            font=dict(
                **base_font_config,
                size=title_fontsize
            )
        ),
        margin=dict(l=20, r=20, t=60, b=20)
    )

    # Update subplot titles
    fig.update_annotations(
        font=dict(
            **base_font_config,
            size=subplot_title_fontsize
        )
    )

    # Update all traces for text labels (vertex labels, face labels)
    for trace in fig.data:
        if hasattr(trace, 'textfont') and trace.textfont is not None:
            trace.update(
                textfont=dict(
                    **base_font_config,
                    size=text_label_fontsize
                )
            )

    return fig


def runtimes_plot(dirs,model, alt_dirs=[],verbose=False, show_regression=True):
    runtime_avgs = []
    labels = []
    n_edges = []
    for dir in dirs:
        avg = 0
        count = 0
        for gamma_dir in dir[model]:
            for run_dir in gamma_dir:
                count += 1
                runtime_file_path = os.path.join('grid', f'{run_dir}', f'{run_dir}_runtime.pkl')
                with open(runtime_file_path, "rb") as file:
                    runtimes = pickle.load(file)
                avg += sum(runtimes) / len(runtimes)
        avg = avg / count
        runtime_avgs.append(avg)
        info = dir[model][0][0].split('_')
        labels.append(info[0])
        kwargs_file_path = os.path.join('grid', f'{dir[model][0][0]}', f'{dir[model][0][0]}_kwargs.pkl')
        with open(kwargs_file_path, "rb") as file:
            kwargs = pickle.load(file)
        n_edges.append(len(kwargs['edges']))

    if verbose:
        print('runtime_avgs:', runtime_avgs)
        print('labels:', labels)
        print('n_edges:', n_edges)

    plt.figure(figsize=(8, 6))
    for poly in range(len(runtime_avgs)):
        plt.scatter(n_edges[poly], runtime_avgs[poly], label=poly_dic[int(labels[poly])])

    if len(alt_dirs)!=0:
        for run_dir in alt_dirs:
            avg=0
            runtime_file_path = os.path.join('grid', f'{run_dir}', f'{run_dir}_runtime.pkl')
            kwargs_file_path = os.path.join('grid', f'{run_dir}', f'{run_dir}_kwargs.pkl')
            with open(runtime_file_path, "rb") as file:
                runtimes = pickle.load(file)
            with open(kwargs_file_path, "rb") as file:
                kwargs = pickle.load(file)
            avg += sum(runtimes) / len(runtimes)
            runtime_avgs.append(avg)
            n_edges.append(len(kwargs['edges']))
            info=run_dir.split('_')
            plt.scatter(len(kwargs['edges']),avg, label=info[1]+'_'+info[2])

    # Linear regression (only if show_regression is True and we have at least 2 points)
    if show_regression and len(n_edges) >= 2:
        # Convert to numpy arrays for easier computation
        x = np.array(n_edges)
        y = np.array(runtime_avgs)

        # Perform linear regression
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)

        # Create regression line
        x_line = np.linspace(min(x), max(x), 100)
        y_line = slope * x_line + intercept

        # Plot regression line
        plt.plot(x_line, y_line, 'r--', linewidth=2,
                 label=f'Linear fit: y = {slope:.3f}x + {intercept:.3f}\n(R² = {r_value ** 2:.3f})')

        if verbose:
            print(f"Linear regression: slope={slope:.3f}, intercept={intercept:.3f}")
            print(f"R-squared: {r_value ** 2:.3f}")

    if model==0:
        plt.title('Runtimes of Genetic Algorithm using Model I.2', fontsize=18)
    else:
        plt.title('Runtimes of Genetic Algorithm using Model I.3', fontsize=18)
    plt.xlabel('Number of edges of nets', fontsize=16)
    plt.ylabel('Average Trial Runtime (s)', fontsize=16)
    plt.legend(fontsize=12)
    plt.minorticks_on()
    plt.grid(which="minor", linestyle=":", linewidth=0.75, alpha=0.3)
    plt.grid(alpha=0.5)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)

    plt.show()






# compiled_histories_1, compiled_dist_1, compiled_face_dist_1, compiled_entropy_1, mvp_phenotype_1, kwargs_1=load(dir='3_00005_standard_share')
# compiled_histories_2, compiled_dist_2, compiled_face_dist_2, compiled_entropy_2, mvp_phenotype_2, kwargs_2=load(dir='3_00005_standard')
# wilcoxon(compiled_dist_2[0][-1],compiled_dist_1[0][-1],alternative='greater')

# gamma_plot_alt(dirs=['2_00_s',
#                  '2_01_s',
#                  '2_02_s',
#                  '2_03_s',
#                  '2_04_s',
#                  '2_05_s',
#                  '2_06_s',
#                  '2_07_s',
#                  '2_08_s',
#                  '2_09_s',
#                  '2_10_s',],
#            title='Octahedron',
#            ref=None,
#            flat_ref=None,
#            error_bar_step=0,
#            cut=None,
#             n_edges=10)
#
# gamma_plot_alt(dirs=['1_00_s',
#                  '1_01_s',
#                  '1_02_s',
#                  '1_03_s',
#                  '1_04_s',
#                  '1_05_s',
#                  '1_06_s',
#                  '1_07_s',
#                  '1_08_s',
#                  '1_09_s',
#                  '1_10_s',],
#            title='Cube',
#            ref=None,
#            flat_ref=None,
#            error_bar_step=0,
#            cut=None,
#             n_edges=14)
#
# gamma_plot_alt(dirs=['4_04338_s',
#                  '4_08676_s',
#                  '4_13014_s',
#                  '4_17352_s',
#                  '4_21690_s',
#                  '4_26028_s',
#                  '4_30366_s',
#                  '4_34704_s',
#                  '4_39042_s',
#                  '4_43379_s'],
#            title='Icosahedron',
#            ref=None,
#            flat_ref=None,
#            error_bar_step=0,
#            cut=None,
#             n_edges=22)
#
# gamma_plot_alt(dirs=['3_04338_s',
#                  '3_08676_s',
#                  '3_13014_s',
#                  '3_17352_s',
#                  '3_21690_s',
#                  '3_26028_s',
#                  '3_30366_s',
#                  '3_34704_s',
#                  '3_39042_s',
#                  '3_43379_s'],
#            title='Dodecahedron',
#            ref=None,
#            flat_ref=None,
#            error_bar_step=0,
#            cut=None,
#             n_edges=38)
#
# gamma_plot_alt(dirs=['0_0_s',
#                  '0_1_s'],
#            title='Tetrahedron',
#            ref=None,
#            flat_ref=None,
#            error_bar_step=0,
#            cut=None,
#             n_edges=6)

# print('##################################################################')
# print('######################## tetrahedron #############################')
# print('##################################################################')

# for dirs in dirs_ico_r:
#     for gamma_dir in dirs:
#         info=gamma_dir[0].split('_')
#         save=info[0]+'_'+info[2]+'_'+info[3]
#         grid_plot_alt(dirs=gamma_dir,
#                       metric='mean',
#                       threshold=0.01,
#                       title='Dodecahedron',
#                       error_bar_step=20,
#                       skip_gen=0,
#                       save=save)
#gamma_dir=['6_10_02997_10_02997_0_b2']
#gamma_dir=['7_11_018363_11_018363_0_b2']
# grid_plot_alt(dirs=gamma_dir,
#               metric='mean',
#               threshold=0.01,
#               title='11_018363',
#               error_bar_step=20,
#               skip_gen=0,
#               save='11_018363_b2',
#               new_format=True)

load_inds([f'6_10_02997_10_02997_0_b2'],
          threshold=0.05,
          combined_ind_viz=False,
          ind_viz=True,
          vertice_labels=True,
          face_labels=False,
          further_optim=False,
          Open=0)
# nets=['04338','08676','13014','17352','21690','26028','30366','34704','39042','43379']
# gammas=['0.7','0.8','0.9']
# for net in nets:
#     for gamma in gammas:
#         load_inds([f'4_{net}_b2_{gamma}_r'],threshold=0.05,combined_ind_viz=False,ind_viz=False,vertice_labels=True,face_labels=False,Open=0)

# runtimes_plot([dirs_tet,dirs_cub,dirs_oct,dirs_dod,dirs_ico],
#               alt_dirs=['6_10_02997_10_02997_0_b2','7_11_018363_11_018363_0_b2'],
#               model=1)
