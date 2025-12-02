import pickle
from optuna import trial
import optuna
import os
import numpy as np
from scipy import stats
import plotly.io as pio
from numpy.random import MT19937
import matplotlib.pyplot as plt
from grid_dirs import dirs_tet, dirs_cub, dirs_oct, dirs_dod, dirs_ico, dirs_tet_r, dirs_oct_r, dirs_cub_r, dirs_dod_r, dirs_ico_r

def font_setup(fontsize=14,
               title_fontsize=18,
               xlabel_fontsize=14,
               xtick_fontsize=12,
               ylabel_fontsize=14,
               ytick_fontsize=12):
    # Get the plotly_white template
    newpx_template = pio.templates["plotly_white"]

    # Create a custom template by updating the layout
    custom_layout = {
        "font": {
            "family": "New Century Schoolbook, TeX Gyre Schola, serif",
            "size": fontsize,
            "color": "#2a2a2a"
        },
        "title": {
            "font": {
                "family": "New Century Schoolbook, TeX Gyre Schola, serif",
                "size": title_fontsize,
                "color": "#1f1f1f"
            }
        },
        "xaxis": {
            "title_font": {
                "family": "New Century Schoolbook, TeX Gyre Schola, serif",
                "size": xlabel_fontsize
            },
            "tickfont": {
                "family": "New Century Schoolbook, TeX Gyre Schola, serif",
                "size": xtick_fontsize
            }
        },
        "yaxis": {
            "title_font": {
                "family": "New Century Schoolbook, TeX Gyre Schola, serif",
                "size": ylabel_fontsize
            },
            "tickfont": {
                "family": "New Century Schoolbook, TeX Gyre Schola, serif",
                "size": ytick_fontsize  # This controls the hyperparameter names!
            }
        }
    }

    # Register the custom template
    pio.templates["newpx"] = pio.templates["plotly_white"]
    for key, value in custom_layout.items():
        if hasattr(pio.templates["newpx"].layout, key):
            current_value = getattr(pio.templates["newpx"].layout, key)
            if isinstance(current_value, dict) and isinstance(value, dict):
                current_value.update(value)
            else:
                setattr(pio.templates["newpx"].layout, key, value)
        else:
            setattr(pio.templates["newpx"].layout, key, value)

    pio.templates.default = "newpx"

def wilcoxon(dir1,dir2,alternative='two_sided',compare='edge'):

    if compare=='fitness':
        compiled_histories_file_path = os.path.join('grid', f'{dir1}', f'{dir1}_compiled_histories.pkl')
        with open(compiled_histories_file_path, "rb") as file:
            compiled_1 = pickle.load(file)

        compiled_histories_file_path = os.path.join('grid', f'{dir2}', f'{dir2}_compiled_histories.pkl')
        with open(compiled_histories_file_path, "rb") as file:
            compiled_2 = pickle.load(file)

    if compare=='edge':
        compiled_dist_file_path = os.path.join('grid', f'{dir1}', f'{dir1}_compiled_dist.pkl')
        with open(compiled_dist_file_path, "rb") as file:
            compiled_1 = pickle.load(file)

        compiled_dist_file_path = os.path.join('grid', f'{dir2}', f'{dir2}_compiled_dist.pkl')
        with open(compiled_dist_file_path, "rb") as file:
            compiled_2 = pickle.load(file)

    #print(compiled_1[0][-1])
    rank_test_result = stats.ranksums(compiled_1[-1],
                                      compiled_2[-1],
                                      alternative=alternative)
    print(f"Wilcoxon Rank-Sum Test p-value: {rank_test_result.pvalue}")

def wilcoxon_grid(dirs):

    stand_model_dirs=dirs[0]
    tuned_model_dirs = dirs[1]

    for gamma_dir in range(len(stand_model_dirs)):
        info = stand_model_dirs[gamma_dir][0].split('_')
        print('#####################################')
        print('################',info[3],'################')
        print('#####################################')
        for net in range(len(stand_model_dirs[gamma_dir])):
            info_=stand_model_dirs[gamma_dir][net].split('_')
            print('net:',info_[1])
            wilcoxon(tuned_model_dirs[gamma_dir][net],stand_model_dirs[gamma_dir][net],alternative='less',compare='edge')

# def study_description(dir,study_name):
#
#     path=f"studies/bayesian/{dir}/{dir}.db"
#     study = optuna.load_study(
#         study_name=f"{study_name}",
#         storage=f"sqlite:///{path}"
#     )
#
#     print("Best params:", study.best_params)
#     print("Best fitness:", study.best_value)
#     #optuna.visualization.plot_optimization_history(study).show()
#     optuna.visualization.plot_param_importances(study).show()
#     #optuna.visualization.plot_contour(study).show()
#     #optuna.visualization.plot_parallel_coordinate(study).show()
#     #optuna.visualization.plot_slice(study).show()


def study_description(dir, study_name):
    path = f"studies/bayesian/{dir}/{dir}.db"
    study = optuna.load_study(
        study_name=f"{study_name}",
        storage=f"sqlite:///{path}"
    )

    print("Best params:", study.best_params)
    print("Best fitness:", study.best_value)

    # Define custom names for your hyperparameters
    param_name_mapping = {
        'fitness_sharing': r'$R$',
        'xo_p1': r'$p_{UNI}$',
        'xo_prob': r'$p_{XO}$',
        'p1': r'$p_{BM}$',
        'mut_prob': r'$p_{mut}$',
        'ms': r'$ms$'
    }

    # Create custom parameter importance plot
    fig = optuna.visualization.plot_param_importances(study)

    # Update the y-axis tick labels with custom names
    new_labels = []
    for label in fig.data[0].y:
        new_labels.append(param_name_mapping.get(label, label))

    fig.update_layout(
        yaxis=dict(
            ticktext=new_labels,
            tickvals=fig.data[0].y,
            title='Hyperparameter',
            title_standoff=30
            # REMOVED: tickfont=dict(size=14) - let the template handle this
        ),
        margin=dict(l=120, r=50, t=50, b=50),
        width=800,
        height=500
    )

    fig.show()


# font_setup(fontsize=19,
#            title_fontsize=24,
#            xlabel_fontsize=20,
#            xtick_fontsize=20,
#            ylabel_fontsize=20,
#            ytick_fontsize=19)

# study_description(dir='4_00001_11_024947_0',
#                   study_name='4_00001_11_024947_0')

# print('icosahedron p-value:')
wilcoxon('7_11_018363_11_018363_0_b2','7_11_018363_11_018363_0_s',alternative='less',compare='edge')
# print('dodecahedron p-value:')
wilcoxon('6_10_02997_10_02997_0_b2','6_10_02997_10_02997_0_s',alternative='less',compare='edge')
# print('octahedron p-value:')
# wilcoxon('2_01_b','2_01_s',alternative='less',compare='edge')
# print('cube p-value:')
# wilcoxon('1_01_b','1_01_s',alternative='less',compare='edge')
# print('tetrahedron p-value:')
# wilcoxon('0_0_b','0_0_s',alternative='less',compare='edge')
#wilcoxon_grid(dirs_ico_r)
