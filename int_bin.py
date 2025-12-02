from models import m_s,m_b1, m_b2
from int_func import Fold_GA
from handling import fit_plane_svd, fit_plane_lstsq, gamma,load_net,load_net_neves,poly_dic,graph_viz, radius_gyration, face_connectivity,get_fitness_neves
from Population import Population, Bayesian_GA_multi
import time
import random
from charles import Individual

# Tetrahedron # gammas: 0.1, 0.2, 0.3
# nets=['0','1']
# poly_id=0

# Cube # gammas: 0.1, 0.5, 1
# nets=['00','01','02','03','04','05','06','07','08','09','10']
# poly_id=1

# Octahedron $ gammas:0.1, 0.2, 0.3
# nets=['00','01','02','03','04','05','06','07','08','09','10']
# poly_id=2

# Dodecahedron # gammas: 1.5, 1.6, 1.7
# nets=['04338','08676','13014','17352','21690','26028','30366','34704','39042','43379']
# poly_id=3

# Icosahedron $ gammas: 0.7, 0.8, 0.9
#nets=['04338','08676','13014','17352','21690','26028','30366','34704','39042','43379']
poly_id=4

#poly_id='11_024947'
#poly_id='10_23029'
#poly_id= '10_34505'

#######################################################
gamma_dic_1=[0.1,0.1,0.1,1.5,0.7]
gamma_dic_2=[0.2,0.5,0.2,1.6,0.8]
gamma_dic_3=[0.3,1,0.3,1.7,0.9]
gamma_dics=[[0.1,0.1,0.1,1.5,0.7], [0.2,0.5,0.2,1.6,0.8],[0.3,1,0.3,1.7,0.9]]
gamma_dic_alt=[0.6,2,0.6,3.4,1.4]
#######################################################
# for gamma_dic in gamma_dics:
#
#     f=Fold_GA(poly_id=poly_id,
#               nets=nets,
#               gamma_dic=gamma_dic,
#               model=m_s,
#               old_format=True)
#
#     f.Grid(pop_size=100,
#            n_trials=100)
################################################
# f=Fold_GA(poly_id=4,
#           nets=['30366'],
#           gamma_dic=gamma_dic_3,
#           model=m_b2,
#           old_format=True)
#
# f.Grid(pop_size=100,
#        n_trials=100)
###############################################
#f.Evolve(net_viz=True)

# f=Fold_GA(poly_id=poly_id,
#           nets=['00001'],
#           gamma_dic=gamma_dic_1,
#           model=m_s,
#           old_format=True,
#           n_faces=7,
#          gamma=0.55)
# f.Evolve(net_viz=True)

# f.Grid(pop_size=100,
#        n_trials=2)

# f.Gamma_search(gamma_range=[0,2],
#                resolution=0.2,
#                n_trials=30)
################################################
f=Fold_GA(poly_id='11_024947',
          nets=['11_024947_0'],
          gamma_dic=gamma_dic_1,
          model=m_s,
          old_format=False,
          n_faces=7,
          gamma=0.50)
f.Evolve(net_viz=True)

# f.Grid(pop_size=100,
#        n_trials=100,
#        gamma=0.5)
##############################################
# (v_coords,
# v_mat,
# faces_mat,
# faces,
# faces_sides,
# hinges,
# edges,
# v_sets,
# branches,
# edge_norm)=load_net(poly_dic,3,'30366',tol=1e-2,verbose=True)

# (v_coords,
# v_mat,
# faces_mat,
# faces,
# faces_sides,
# hinges,
# edges,
# v_sets,
# branches,
# edge_norm)=load_net(poly_dic,6,'10_02997/10_02997_0.json',tol=1e-2,verbose=True,new_format=True)
#7: 11_018363
#6: 10_02997

# (v_coords,
# v_mat,
# faces_mat,
# faces,
# faces_sides,
# hinges,
# edges,
# v_sets,
# branches,
# edge_norm,
# f_mat_net)=load_net_neves(folder_number=6,poly_n=1,net_n=2)
#graph_viz(v_coords, v_mat, specific_faces=None, colored_faces=faces, reference_planes=False, center_of_mass=[],vertice_labels=True,face_labels=False,show=1)
#
# fitness, edge_dist, face_distance=get_fitness_neves(v_coords,
#                                                     edges,
#                                                     faces,
#                                                     f_mat_net,
#                                                     c_1=1,
#                                                     c_2=0.5)
# print(fitness)
# for net in nets:
#         (v_coords,
#         v_mat,
#         faces_mat,
#         faces,
#         faces_sides,
#         hinges,
#         edges,
#         v_sets,
#         branches,
#         edge_norm)=load_net(poly_dic,2,net,tol=1e-2)
#
#         kwargs={'vertices_coordinates':v_coords,
#                 'v_adj_mat':v_mat,
#                 'faces_mat':faces_mat,
#                 'faces':faces,
#                 'faces_sides':faces_sides,
#                 'hinges':hinges,
#                 'edges':edges,
#                 'vertices_sets':v_sets,
#                 'branches':branches,
#                 'edge_norm':edge_norm,
#                 'tol':1e-2,
#                 'fold_tol': 1e-3,
#                 'c_1': 1,
#                 'c_2': gamma_dic[1],
#                 'hinge_trofs': [],
#                 'fit_overhead': None}
#
#         print('#####################')
#         print('net:',net)
#         print('radius of gyration:',radius_gyration(v_coords))
#         print('face connectivity:', face_connectivity(faces_mat,3))
#         print('#####################')
#graph_viz(v_coords, v_mat, specific_faces=None, colored_faces=faces, reference_planes=False, center_of_mass=[],vertice_labels=True,face_labels=True,show=1)
#
#geno1=[-1.5707963267948966,1.5707963267948966,1.5707963267948966,1.5707963267948966,1.5707963267948966]
#ind=Individual(genotype=geno1,**kwargs)
#graph_viz(ind.phenotype, v_mat, specific_faces=None, colored_faces=faces, reference_planes=False, center_of_mass=[],vertice_labels=True,face_labels=True,show=1)
# seed=time.time_ns()
# random.seed(seed)
# pop=Population(pop_size=100,
#                seed=seed,
#                **kwargs)
#
# Powell={'method': 'Powell',
#         'maxiter': None,        # Maximum number of iterations
#         }
# evolve_kwargs={'gens':200,
#                 'elitism':True,
#                 'fitness_sharing': 0,
#                 'early_stopping': 0,
#                 'selection_type':0, # 0:tournament, 1:fps
#                 'tour_size': 5,
#                 'xo_prob': 0.9,
#                 'xo_types':[1,0,0,0], # [p0,p1,p2,p3] 0:random_xo, 1:cycle_xo, 2:PMX, 3:geometric_xo
#                 'window_size':0,
#                 'boundary_tol': 1e-6,
#                 'mutation_types':[1,0,0], # [prob1,prob2,prob3]
#                 'mut_ball_type':0,
#                 'mut_prob': 0.2,
#                 'ms': 0.2,
#                 'mutation_patience':-1,
#                 'minimum_search':0,
#                 'opt_options':Powell,
#                 'best_ind_viz':0, # 0: no viz, 1: viz, 2: save html viz, 3: save html gif, 4: save html viz and gif
#                 'plots':0,   # 0: no plots, 1: show plot, 2:save plot in saves_id
#                 'saves_id':None,
#                 'verbose':False,
#                  'model':'s'
#                 }
#
# param_ranges={'fitness_sharing':[0,5],
#               'selection_type':[0,1],
#               'tour_size':[1,20],
#               'xo_prob':[0,1],
#               'window_size':[0.05,0.95],
#               'mut_prob':[0,1],
#               'ms':[0,5]}
#
# pop.Bayesian_GA(param_ranges=param_ranges,
#                trials_per_set=30,
#                n_searches=100,
#                metric='edge',
#                save_dir='test',
#                starting_model=True,
#                exists=False,
#                seed=seed,
#                **evolve_kwargs)

# Powell={'method': 'Powell',
#         'maxiter': None,        # Maximum number of iterations
#         }
# evolve_kwargs={'gens':200,
#                 'elitism':True,
#                 'fitness_sharing': 0,
#                 'early_stopping': 0,
#                 'selection_type':0, # 0:tournament, 1:fps
#                 'tour_size': 5,
#                 'xo_prob': 0.9,
#                 'xo_types':[1,0,0,0], # [p0,p1,p2,p3] 0:random_xo, 1:cycle_xo, 2:PMX, 3:geometric_xo
#                 'window_size':0,
#                 'boundary_tol': 1e-6,
#                 'mutation_types':[1,0,0], # [prob1,prob2,prob3]
#                 'mut_ball_type':0,
#                 'mut_prob': 0.2,
#                 'ms': 0.2,
#                 'mutation_patience':-1,
#                 'minimum_search':0,
#                 'opt_options':Powell,
#                 'best_ind_viz':0, # 0: no viz, 1: viz, 2: save html viz, 3: save html gif, 4: save html viz and gif
#                 'plots':0,   # 0: no plots, 1: show plot, 2:save plot in saves_id
#                 'saves_id':None,
#                 'verbose':False,
#                  'model':'s'
#                 }
#
# param_ranges={'fitness_sharing':[0,5],
#               'selection_type':[0,1],
#               'tour_size':[1,20],
#               'xo_prob':[0,1],
#               'window_size':[0.05,0.95],
#               'mut_prob':[0,1],
#               'ms':[0,5]}
#
# seed=time.time_ns()
# random.seed(seed)
# Bayesian_GA_multi(poly_ids=[[4],['7','11_024947']],
#                   nets=[['00001'],['11_024947_0']],
#                   param_ranges=param_ranges,
#                   trials_per_set=30,
#                   n_searches=100,
#                   metric='edge',
#                   gamma_dic=gamma_dic,
#                   save_dir='4_00001_11_024947_0',
#                   seed=seed,
#                   starting_model=False,
#                   exists=True,
#                   **evolve_kwargs)









# import numpy as np
# import matplotlib.pyplot as plt
# e=np.array([6,14,10,38,22])
# h=np.array([3,5,7,11,19])
# cte=np.array([0.4,1.68,0.36,6.05,1.04])
# g=np.array([0.2,0.6,0.25,1.75,0.9])
#
#
# seed=42
# points = np.column_stack((e, h, cte))
#
# centroid, normal = fit_plane_svd(points)
# a, b, c = normal
# d = -np.dot(normal, centroid)  # Constant term for the plane equation a*x + b*y + c*z + d = 0
# a=-a/c
# b=-b/c
# c=-d/c
# print(f"fitted plane: z = {a:.4f}x + {b:.4f}y + {c:.4f}")
#
# #a, b, c = fit_plane_lstsq(points)
# #print(f"Fitted plane equation (z = a*x + b*y + c): z = {a:.4f}x + {b:.4f}y + {c:.4f}")
#
# fig = plt.figure(figsize=(10, 7))
# ax = fig.add_subplot(111, projection='3d')
#
# #ax.scatter(e,h,c, label='Constant plot', color='blue', linewidth=2)
# ax.scatter(6,3,0.4, label='Tetrahedron')
# ax.scatter(14,5,1.68, label='Cube')
# ax.scatter(10,7,0.36, label='Octahedron')
# ax.scatter(38,11,6.05, label='Dodecahedron')
# ax.scatter(22,19,1.04, label='Icosahedron')
#
# x_range = np.linspace(-5, 45, 20)
# y_range = np.linspace(-5, 45, 20)
# X, Y = np.meshgrid(x_range, y_range)
# Z = a * X + b * Y + c
# surf = ax.plot_surface(X, Y, Z,
#                        cmap='viridis',     # Color map
#                        alpha=0.7,          # Transparency (0 to 1)
#                        edgecolor='none',   # Remove grid lines for a smoother look
#                        rstride=2,          # Downsample grid for plotting (row stride)
#                        cstride=2)          # Downsample grid for plotting (column stride)
# fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10)
#
# ax.set_xlabel('edge n')
# ax.set_ylabel('hinge n')
# ax.set_zlabel('cte')
# ax.set_title('A Simple 3D Line Plot')
# ax.legend()
# plt.show()

