from scipy.optimize import minimize
import numpy as np
from handling import fold,load_net,poly_dic
from charles import Individual
#from Population import Population
import os
import optuna
from functools import partial
import logging
import pickle
import warnings
import time
import random

warnings.filterwarnings("ignore")


def get_fitness(self,
                v_coords,
                hinges,
                edges,
                vertices_sets,
                faces,
                faces_mat,
                fold_tol,
                c_1=1,
                c_2=1):

    fitness = 0
    phenotype=v_coords.copy()
    for gene in range(len(self)):
        phenotype = fold(hinges[gene], gene, self[gene], phenotype, vertices_sets, tol=fold_tol)

    adj_m = np.zeros((len(edges), len(edges)))
    for edge in range(len(edges)):
        min_distance = 1e30
        for edge_ in range(len(edges)):
            if faces_mat[edges[edge][2]][edges[edge_][2]] == 0 and edges[edge][2] != edges[edge_][2]:
                avg1 = (phenotype[edges[edge][1]] + phenotype[edges[edge][0]]) / 2
                avg2 = (phenotype[edges[edge_][1]] + phenotype[edges[edge_][0]]) / 2
                dist = np.linalg.norm(avg2 - avg1)
                if dist < min_distance:
                    min_distance = dist
                    o = edge_

        if adj_m[edge][o] == 0:
            fitness += min_distance
            adj_m[edge][o] = 1
            adj_m[o][edge] = 1

    edge_dist = fitness
    fitness = fitness * c_1

    face_term = 0
    face_dist_sum = 0
    for face in range(len(faces)):
        for face_ in range(face + 1, len(faces)):
            if faces_mat[face][face_] == 1:
                avg1 = 0
                avg2 = 0
                for vertex in faces[face]:
                    avg1 += phenotype[vertex] / len(faces[face])
                for vertex in faces[face_]:
                    avg2 += phenotype[vertex] / len(faces[face_])

                dist = np.linalg.norm(avg2 - avg1)
                face_term += 1 / dist
                face_dist_sum += dist

    face_distance = face_term
    face_dist = face_term * c_2
    fitness += face_dist

    return fitness, edge_dist, face_distance

def get_fitness_vert(self,
                v_coords,
                hinges,
                edges,
                vertices_sets,
                faces,
                faces_mat,
                fold_tol,
                c_1=1,
                c_2=1):

    fitness = 0
    phenotype=v_coords.copy()
    for gene in range(len(self)):
        phenotype = fold(hinges[gene], gene, self[gene], phenotype, vertices_sets, tol=fold_tol)

    adj_m = np.zeros((len(edges), len(edges)))
    for edge in range(len(edges)):
        min_distance = 1e30
        for edge_ in range(len(edges)):
            if faces_mat[edges[edge][2]][edges[edge_][2]] == 0 and edges[edge][2] != edges[edge_][2]:
                p1 = phenotype[edges[edge][1]]
                p2 = phenotype[edges[edge][0]]
                q1 = phenotype[edges[edge_][1]]
                q2 = phenotype[edges[edge_][0]]
                p1_q1 = np.linalg.norm(p1 - q1)
                p1_q2 = np.linalg.norm(p1 - q2)
                if p1_q1 < p1_q2:
                    p2_q2 = np.linalg.norm(p2 - q2)
                    dist = p1_q1 + p2_q2
                else:
                    p2_q1 = np.linalg.norm(p2 - q1)
                    dist = p1_q2 + p2_q1
                if dist < min_distance:
                    min_distance = dist
                    o = edge_

        if adj_m[edge][o] == 0:
            fitness += min_distance
            adj_m[edge][o] = 1
            adj_m[o][edge] = 1

    edge_dist = fitness
    fitness = fitness * c_1

    face_term = 0
    face_dist_sum = 0
    for face in range(len(faces)):
        for face_ in range(face + 1, len(faces)):
            if faces_mat[face][face_] == 1:
                avg1 = 0
                avg2 = 0
                for vertex in faces[face]:
                    avg1 += phenotype[vertex] / len(faces[face])
                for vertex in faces[face_]:
                    avg2 += phenotype[vertex] / len(faces[face_])

                dist = np.linalg.norm(avg2 - avg1)
                face_term += 1 / dist
                face_dist_sum += dist

    face_distance = face_term
    face_dist = face_term * c_2
    fitness += face_dist

    return fitness, edge_dist, face_distance

def objective_function(angles, *args):
    # Unpack additional arguments
    v_coords, hinges, edges, vertices_sets, faces, faces_mat, fold_tol, c_1, c_2 = args
    # Call get_fitness and return only the fitness value (minimize expects a scalar)

    fitness, _, _ = get_fitness_vert(angles, v_coords, hinges, edges, vertices_sets, faces, faces_mat, fold_tol, c_1, c_2)
    return fitness

def multi_start(num_starts,d,save_dir,method,**kwargs):

    args = (kwargs['vertices_coordinates'],kwargs['hinges'],kwargs['edges'], kwargs['vertices_sets'], kwargs['faces'], kwargs['faces_mat'], kwargs['fold_tol'],kwargs['c_1'],kwargs['c_2'])
    starting_points = np.random.uniform(low=-np.pi, high=np.pi, size=(num_starts, d))

    minima = []
    count=0
    for p0 in starting_points:
        print(count)
        count+=1
        result = minimize(objective_function, p0, args=args, method=method)
        if result.success:
            minima.append((result.x, result.fun))

    unique_minima = list(set((tuple(x), fun) for x, fun in minima))

    lines=[]
    for x, fun in unique_minima:
        lines.append(f"Point: {x}, Value: {fun} \n")
    txt_dir=os.path.join('random txt', f'{save_dir}.txt')
    with open(txt_dir, 'w') as file:
        file.writelines(lines)

def single_start(start_point,options,method,verbose=False,vert=False,**kwargs):

    args = (kwargs['vertices_coordinates'],kwargs['hinges'],kwargs['edges'], kwargs['vertices_sets'], kwargs['faces'], kwargs['faces_mat'], kwargs['fold_tol'],kwargs['c_1'],kwargs['c_2'])
    result = minimize(objective_function, start_point, args=args, method=method,options=options)
    minimum=[]
    if result.success:
        found=True
        minimum=result.x
        if verbose:
            print('Point:',result.x)
            print('Value:',result.fun)
    else:
        found=False
        if verbose:
            print('No minimum found')
    return found, minimum


def powell_optim(best_ind, **kwargs):

    temp = best_ind.copy(**kwargs)
    Powell = {'method': 'Powell',
              'maxiter': None,  # Maximum number of iterations
              }
    found, minimum = single_start(start_point=temp, options=Powell,method='Powell', **kwargs)
    if found:
        Ind = Individual(genotype=minimum, **kwargs)
        if Ind.edge_distance > best_ind.edge_distance:
            print('Method failed by edge distance')
            print('edge distance:', Ind.edge_distance)

        return Ind
    else:
        print('Failed to Converge')
        return best_ind


# def multinet_bayesian_iter(trial,data_base,pop_size,param_ranges,n_trials): # data_base=[ [solid_id,[net_ids],gamma], ... ]
#
#     kwargs_list=[]
#     for entry in data_base:
#         gamma=entry[2]
#         solid_id=entry[0]
#         net_ids=entry[1]
#
#         if len(solid_id)==1:
#             for net in net_ids:
#                 (v_coords,
#                  v_mat,
#                  faces_mat,
#                  faces,
#                  faces_sides,
#                  hinges,
#                  edges,
#                  v_sets,
#                  branches,
#                  edge_norm) = load_net(poly_dic, solid_id, net, tol=1e-2)
#
#                 kwargs = {'vertices_coordinates': v_coords,
#                           'v_adj_mat': v_mat,
#                           'faces_mat': faces_mat,
#                           'faces': faces,
#                           'faces_sides': faces_sides,
#                           'hinges': hinges,
#                           'edges': edges,
#                           'vertices_sets': v_sets,
#                           'branches': branches,
#                           'edge_norm': edge_norm,
#                           'tol': 1e-2,
#                           'fold_tol': 1e-3,
#                           'c_1': 1,
#                           'c_2': gamma,
#                           'c_3': 0}
#                 kwargs_list.append(kwargs)
#
#         else:
#             for net in net_ids:
#                 (v_coords,
#                  v_mat,
#                  faces_mat,
#                  faces,
#                  faces_sides,
#                  hinges,
#                  edges,
#                  v_sets,
#                  branches,
#                  edge_norm) = load_net(poly_dic, solid_id, net, tol=1e-2,new_format=True)
#
#                 kwargs = {'vertices_coordinates': v_coords,
#                           'v_adj_mat': v_mat,
#                           'faces_mat': faces_mat,
#                           'faces': faces,
#                           'faces_sides': faces_sides,
#                           'hinges': hinges,
#                           'edges': edges,
#                           'vertices_sets': v_sets,
#                           'branches': branches,
#                           'edge_norm': edge_norm,
#                           'tol': 1e-2,
#                           'fold_tol': 1e-3,
#                           'c_1': 1,
#                           'c_2': gamma,
#                           'c_3': 0}
#                 kwargs_list.append(kwargs)
#
#     evolve_kwargs = {}
#     evolve_kwargs['gens'] = 200
#     evolve_kwargs['elitism'] = True
#     evolve_kwargs['fitness_sharing'] = trial.suggest_float('fitness_sharing', param_ranges['fitness_sharing'][0],
#                                                            param_ranges['fitness_sharing'][1])
#     evolve_kwargs['early_stopping'] = 0
#     evolve_kwargs['selection_type'] = trial.suggest_categorical('selection_type', param_ranges['selection_type'])
#     if evolve_kwargs['selection_type'] == 0:
#         evolve_kwargs['tour_size'] = trial.suggest_int('tour_size', param_ranges['tour_size'][0],
#                                                        param_ranges['tour_size'][1])
#     else:
#         evolve_kwargs['tour_size'] = 0
#     evolve_kwargs['xo_prob'] = trial.suggest_float('xo_prob', param_ranges['xo_prob'][0],
#                                                    param_ranges['xo_prob'][1])
#     evolve_kwargs['xo_type'] = trial.suggest_categorical('xo_type', param_ranges['xo_type'])
#     if evolve_kwargs['xo_type'] == 2:
#         evolve_kwargs['window_size'] = trial.suggest_float('window_size', param_ranges['window_size'][0],
#                                                            param_ranges['window_size'][1])
#     else:
#         evolve_kwargs['window_size'] = 0
#     evolve_kwargs['boundary_tol'] = 1e-6
#     p1 = trial.suggest_float("p1", 0, 1)
#     p2 = trial.suggest_float("p2", 0, 1 - p1)
#     p3 = 1 - p1 - p2
#     evolve_kwargs['mutation_types'] = [p1, p2, p3]
#     evolve_kwargs['mut_ball_type'] = 0
#     evolve_kwargs['mut_prob'] = trial.suggest_float('mut_prob', param_ranges['mut_prob'][0],
#                                                     param_ranges['mut_prob'][1])
#     evolve_kwargs['ms'] = trial.suggest_float('ms', param_ranges['ms'][0], param_ranges['ms'][1])
#     if evolve_kwargs['mut_ball_type'] != 0:
#         evolve_kwargs['mutation_patience'] = trial.suggest_int('mutation_patience',
#                                                                param_ranges['mutation_patience'][0],
#                                                                param_ranges['mutation_patience'][1])
#     else:
#         evolve_kwargs['mutation_patience'] = -1
#
#     evolve_kwargs['minimum_search'] = 0
#     evolve_kwargs['best_ind_viz'] = 0
#     evolve_kwargs['plots'] = 0
#     evolve_kwargs['saves_id'] = None
#     evolve_kwargs['verbose'] = False
#
#     avg_fit=0
#     for kwargs in kwargs_list:
#         for t in range(n_trials):
#             pop=Population(pop_size=pop_size,
#                           **kwargs)
#
#             (history,
#              dist_history,
#              face_dist_history,
#              phenotypic_entropy_history,
#              best_ind) = pop.evolve(evolve_kwargs['gens'],
#                                      evolve_kwargs['elitism'],
#                                      evolve_kwargs['fitness_sharing'],
#                                      evolve_kwargs['early_stopping'],
#                                      evolve_kwargs['selection_type'],
#                                      evolve_kwargs['tour_size'],
#                                      evolve_kwargs['xo_prob'],
#                                      evolve_kwargs['xo_type'],
#                                      evolve_kwargs['window_size'],
#                                      evolve_kwargs['boundary_tol'],
#                                      evolve_kwargs['mutation_types'],
#                                      evolve_kwargs['mut_ball_type'],
#                                      evolve_kwargs['mut_prob'],
#                                      evolve_kwargs['ms'],
#                                      evolve_kwargs['mutation_patience'],
#                                      evolve_kwargs['minimum_search'],
#                                      evolve_kwargs['best_ind_viz'],
#                                      evolve_kwargs['plots'],
#                                      evolve_kwargs['saves_id'],
#                                      evolve_kwargs['verbose'])
#
#             avg_fit+=best_ind.edge_distance/(n_trials*len(kwargs_list))
#     return avg_fit
#
# def multinet_bayesian(data_base,
#                       pop_size,
#                       param_ranges,
#                       n_trials,
#                       n_searches,
#                       save_dir,
#                       seed,
#                       starting_model=False,
#                       exists=False,
#                       **evolve_kwargs):
#
#     os.makedirs(f'studies/multi_bayesian/{save_dir}', exist_ok=True)
#     kwargs_pickle_dir = os.path.join('studies', 'multi_bayesian', f'{save_dir}', f'data_base.pkl')
#     with open(kwargs_pickle_dir, 'wb') as file:
#         pickle.dump(data_base, file)
#
#     ranges_pickle_dir = os.path.join('studies', 'multi_bayesian', f'{save_dir}', f'param_ranges.pkl')
#     with open(ranges_pickle_dir, 'wb') as file:
#         pickle.dump(param_ranges, file)
#
#     seed_dir = os.path.join('studies', 'bayesian', f'{save_dir}', f'seed.pkl')
#     with open(seed_dir, 'wb') as file:
#         pickle.dump(seed, file)
#
#     logging.basicConfig(
#         level=logging.INFO,
#         format="%(asctime)s - %(levelname)s - %(message)s"
#     )
#     optuna.logging.set_verbosity(optuna.logging.INFO)
#     objective_function = partial(
#         multinet_bayesian_iter,
#         data_base=data_base,
#         pop_size=pop_size,
#         param_ranges=param_ranges,
#         n_trials=n_trials)
#
#     if exists:
#         study = optuna.load_study(study_name=f'{save_dir}',
#                                   storage=f"sqlite:///studies/multi_bayesian/{save_dir}/{save_dir}.db")
#
#     else:
#         study = optuna.create_study(direction="minimize",
#                                     storage=f"sqlite:///studies/multi_bayesian/{save_dir}/{save_dir}.db",
#                                     study_name=f'{save_dir}')
#
#     if starting_model:
#         initial_params = {'fitness_sharing': evolve_kwargs['fitness_sharing'],
#                           'selection_type': evolve_kwargs['selection_type'],
#                           'tour_size': evolve_kwargs['tour_size'],
#                           'xo_prob': evolve_kwargs['xo_prob'],
#                           'xo_type': evolve_kwargs['xo_type'],
#                           'window_size': evolve_kwargs['window_size'],
#                           'p1': 1,
#                           'p2': 0,
#                           'mut_prob': evolve_kwargs['mut_prob'],
#                           'ms': evolve_kwargs['ms']}
#         study.enqueue_trial(initial_params)
#
#     study.optimize(objective_function, n_trials=n_searches)

# def method_baysian():
#     def bayesian_iter(trial,
#                       param_ranges,
#                       trials_per_set):
#
#         method = trial.suggest_categorical('method', [
#             'Nelder-Mead', 'Powell', 'CG', 'BFGS', 'L-BFGS-B',
#             'TNC', 'COBYLA', 'SLSQP', 'trust-constr'
#         ])
#
#         # Common parameters for most methods
#         tol = trial.suggest_float('tol', 1e-8, 1e-2, log=True)
#         options = {}
#
#         # Method-specific parameters
#         if method in ['CG', 'BFGS', 'L-BFGS-B']:
#             options['gtol'] = trial.suggest_float(f'{method}_gtol', 1e-8, 1e-2, log=True)
#
#         if method in ['L-BFGS-B', 'TNC', 'SLSQP']:
#             options['maxiter'] = trial.suggest_int(f'{method}_maxiter', 50, 5000)
#
#         if method == 'Nelder-Mead':
#             options['maxiter'] = trial.suggest_int('Nelder-Mead_maxiter', 100, 10000)
#             options['maxfev'] = trial.suggest_int('Nelder-Mead_maxfev', 100, 10000)
#             options['initial_simplex'] = None  # Could also optimize simplex parameters
#
#         if method == 'Powell':
#             options['maxiter'] = trial.suggest_int('Powell_maxiter', 100, 10000)
#             options['maxfev'] = trial.suggest_int('Powell_maxfev', 100, 10000)
#
#         if method == 'COBYLA':
#             options['maxiter'] = trial.suggest_int('COBYLA_maxiter', 50, 5000)
#             options['rhobeg'] = trial.suggest_float('COBYLA_rhobeg', 0.1, 2.0)
#             options['rhoend'] = trial.suggest_float('COBYLA_rhoend', 1e-8, 0.1, log=True)
#
#         if method == 'trust-constr':
#             options['verbose'] = trial.suggest_int('trust-constr_verbose', 0, 3)
#             options['maxiter'] = trial.suggest_int('trust-constr_maxiter', 50, 5000)
#             options['gtol'] = trial.suggest_float('trust-constr_gtol', 1e-8, 1e-2, log=True)
#             options['xtol'] = trial.suggest_float('trust-constr_xtol', 1e-8, 1e-2, log=True)
#             options['barrier_tol'] = trial.suggest_float('trust-constr_barrier_tol', 1e-8, 1e-2, log=True)
#     def optuna_objective(trial, fixed_args, start_point):
#
#         result = minimize(
#             objective_function,
#             start_point,
#             args=fixed_args,
#             method=method,
#             tol=tol,
#             options=options
#         )
#
#         return result.fun  # Return the optimized function value
#
#     # Example usage
#     fixed_args = ()  # Your fixed arguments for the objective function
#     start_point = [1.0, 1.0]  # Your starting point
#
#     study = optuna.create_study(direction='minimize')
#     study.optimize(partial(optuna_objective, fixed_args=fixed_args, start_point=start_point), n_trials=100)
#
#     # Get best parameters
#     best_params = study.best_params
#     print(f"Best method: {best_params['method']}")
#     print(f"Best value: {study.best_value}")
#     print("All best parameters:")
#     print(best_params)
#
#
# evolve_kwargs={'gens':200,
#                'elitism':True,
#                'fitness_sharing': 0,
#                'early_stopping': 0,
#                'selection_type':0, # 0:tournament, 1:fps
#                'tour_size': 5,
#                'xo_prob': 0.9,
#                'xo_type':0, # 0:random_xo, 1:cycle_xo, 2:PMX, 3:geometric_xo
#                'window_size':0,
#                'boundary_tol': 1e-6,
#                'mutation_types':[1,0,0], # [prob1,prob2,prob3]
#                'mut_ball_type':0,
#                'mut_prob': 0.2,
#                'ms': 0.2,
#                'mutation_patience':-1,
#                'minimum_search':1,
#                'best_ind_viz':0, # 0: no viz, 1: viz, 2: save html viz, 3: save html gif, 4: save html viz and gif
#                'plots':0,   # 0: no plots, 1: show plot, 2:save plot in saves_id
#                'saves_id':None,
#                'verbose':False
#                }
#
# param_ranges={'fitness_sharing':[0,5],
#               'selection_type':[0,1],
#               'tour_size':[1,20],
#               'xo_prob':[0,1],
#               'xo_type':[0,1,2,3],
#               'window_size':[0.05,0.95],
#               'mut_prob':[0,1],
#               'ms':[0,5]}
#
# data_base=[['0',['0','1'],0.15],
#            ['1',['00','01','02','03','04','05'],0.5],
#            ['2',['00','01','02','03','04','05'],0.25],
#            ['3',['00001','08675','17351','26027','34703','43379'],1.75],
#            ['4',['00001','08675','17351','26027','34703','43379'],1.2]
#
#         ]

# seed=time.time_ns()
# random.seed(seed)
# multinet_bayesian(data_base,
#                   pop_size=100,
#                   param_ranges=param_ranges,
#                   n_trials=30,
#                   n_searches=100,
#                   save_dir='first',
#                   seed=seed,
#                   starting_model=False,
#                   exists=False,
#                   **evolve_kwargs)



#Nelder-Mead
#BFGS
#Powell
#L-BFGS-B
#COBYLA
#SLSQP
#trust-constr