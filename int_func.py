from Population import Population
from charles import Individual
from handling import (load_net, graph_viz, poly_dic)
import random
import time


class Fold_GA:
    def __init__(self,
                 poly_id,
                 nets,
                 gamma_dic,
                 model,
                 old_format=True,
                 n_faces=0,
                 gamma=0.5):

        self.evolve_kwargs=model
        self.poly_id=poly_id
        self.nets=nets
        self.gamma_dic=gamma_dic
        self.old_format=old_format
        self.n_faces=n_faces
        self.gamma=gamma
    def Grid(self,
             pop_size,
             n_trials,
             gamma=0.5,
             hinge_trofs=[],
             net_viz=False):

        if self.old_format:

            for net in self.nets:

                (v_coords,
                v_mat,
                faces_mat,
                faces,
                faces_sides,
                hinges,
                edges,
                v_sets,
                branches,
                edge_norm)=load_net(poly_dic,self.poly_id,net,tol=1e-2)

                if net_viz:
                    graph_viz(v_coords, v_mat, specific_faces=None, colored_faces=faces, reference_planes=False, center_of_mass=[],vertice_labels=True,face_labels=False,show=1)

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
                        'c_2': self.gamma_dic[self.poly_id],
                        'hinge_trofs': hinge_trofs,
                        'fit_overhead': None}

                seed=time.time_ns()
                random.seed(seed)
                pop=Population(pop_size=pop_size,
                               seed=seed,
                               **kwargs)

                pop.grid(n_trials=n_trials,
                         save_dir=f"{net}_{self.evolve_kwargs['model']}_{self.gamma_dic[self.poly_id]}_r",
                         seed=seed,
                         **self.evolve_kwargs)
        else:

            for net in self.nets:

                (v_coords,
                 v_mat,
                 faces_mat,
                 faces,
                 faces_sides,
                 hinges,
                 edges,
                 v_sets,
                 branches,
                 edge_norm)=load_net(poly_dic,f'{self.n_faces}/{self.poly_id}',f'{net}.json',tol=1e-2,new_format=True)

                if net_viz:
                    graph_viz(v_coords, v_mat, specific_faces=None, colored_faces=faces, reference_planes=False,
                              center_of_mass=[], vertice_labels=False, face_labels=False, show=1)

                kwargs = {'vertices_coordinates': v_coords,
                          'v_adj_mat': v_mat,
                          'faces_mat': faces_mat,
                          'faces': faces,
                          'faces_sides': faces_sides,
                          'hinges': hinges,
                          'edges': edges,
                          'vertices_sets': v_sets,
                          'branches': branches,
                          'edge_norm': edge_norm,
                          'tol': 1e-2,
                          'fold_tol': 1e-3,
                          'c_1': 1,
                          'c_2': gamma,
                          'hinge_trofs': hinge_trofs,
                          'fit_overhead': None}

                seed = time.time_ns()
                random.seed(seed)
                pop = Population(pop_size=pop_size,
                                 seed=seed,
                                 **kwargs)

                pop.grid(n_trials=n_trials,
                         save_dir=f"{self.n_faces}_{self.poly_id}_{net}_{self.evolve_kwargs['model']}",
                         seed=seed,
                         **self.evolve_kwargs)
    def Evolve(self,net_viz=False):

        if self.old_format:
            for net in self.nets:

                (v_coords,
                 v_mat,
                 faces_mat,
                 faces,
                 faces_sides,
                 hinges,
                 edges,
                 v_sets,
                 branches,
                 edge_norm) = load_net(poly_dic, self.poly_id, net, tol=1e-2)

                if net_viz:
                    graph_viz(v_coords, v_mat, specific_faces=None, colored_faces=faces, reference_planes=False, center_of_mass=[],vertice_labels=True,face_labels=False,show=1)

                kwargs = {'vertices_coordinates': v_coords,
                          'v_adj_mat': v_mat,
                          'faces_mat': faces_mat,
                          'faces': faces,
                          'faces_sides': faces_sides,
                          'hinges': hinges,
                          'edges': edges,
                          'vertices_sets': v_sets,
                          'branches': branches,
                          'edge_norm': edge_norm,
                          'tol': 1e-2,
                          'fold_tol': 1e-3,
                          'c_1': 1,
                          'c_2': self.gamma_dic[self.poly_id],
                          'hinge_trofs': [],
                          'fit_overhead': None}

                seed = time.time_ns()
                random.seed(seed)
                pop = Population(pop_size=100,
                                 seed=seed,
                                 **kwargs)

                pop.evolve(gens=self.evolve_kwargs['gens'],
                           elitism=self.evolve_kwargs['elitism'],
                           fitness_sharing=self.evolve_kwargs['fitness_sharing'],
                           early_stopping=self.evolve_kwargs['early_stopping'],
                           selection_type=self.evolve_kwargs['selection_type'],
                           tour_size=self.evolve_kwargs['tour_size'],
                           xo_prob=self.evolve_kwargs['xo_prob'],
                           xo_types=self.evolve_kwargs['xo_types'],
                           window_size=self.evolve_kwargs['window_size'],
                           boundary_tol=self.evolve_kwargs['boundary_tol'],
                           mutation_types=self.evolve_kwargs['mutation_types'],
                           mut_ball_type=self.evolve_kwargs['mut_ball_type'],
                           mut_prob=self.evolve_kwargs['mut_prob'],
                           ms=self.evolve_kwargs['ms'],
                           mutation_patience=self.evolve_kwargs['mutation_patience'],
                           opt_options=self.evolve_kwargs['opt_options'],
                           minimum_search=self.evolve_kwargs['minimum_search'],
                           best_ind_viz=self.evolve_kwargs['best_ind_viz'],
                           plots=self.evolve_kwargs['plots'],
                           saves_id=self.evolve_kwargs['saves_id'],
                           verbose=self.evolve_kwargs['verbose'])

        else:
            for net in self.nets:
                (v_coords,
                 v_mat,
                 faces_mat,
                 faces,
                 faces_sides,
                 hinges,
                 edges,
                 v_sets,
                 branches,
                 edge_norm) = load_net(poly_dic, f'{self.n_faces}/{self.poly_id}', f'{net}.json', tol=1e-2,
                                       new_format=True)
                if net_viz:
                    graph_viz(v_coords, v_mat, specific_faces=None, colored_faces=faces, reference_planes=False, center_of_mass=[],vertice_labels=True,face_labels=False,show=1)

                kwargs = {'vertices_coordinates': v_coords,
                          'v_adj_mat': v_mat,
                          'faces_mat': faces_mat,
                          'faces': faces,
                          'faces_sides': faces_sides,
                          'hinges': hinges,
                          'edges': edges,
                          'vertices_sets': v_sets,
                          'branches': branches,
                          'edge_norm': edge_norm,
                          'tol': 1e-2,
                          'fold_tol': 1e-3,
                          'c_1': 1,
                          'c_2': self.gamma,
                          'hinge_trofs': [],
                          'fit_overhead': None}

                seed = time.time_ns()
                random.seed(seed)
                pop = Population(pop_size=100,
                                 seed=seed,
                                 **kwargs)

                pop.evolve(gens=self.evolve_kwargs['gens'],
                           elitism=self.evolve_kwargs['elitism'],
                           fitness_sharing=self.evolve_kwargs['fitness_sharing'],
                           early_stopping=self.evolve_kwargs['early_stopping'],
                           selection_type=self.evolve_kwargs['selection_type'],
                           tour_size=self.evolve_kwargs['tour_size'],
                           xo_prob=self.evolve_kwargs['xo_prob'],
                           xo_types=self.evolve_kwargs['xo_types'],
                           window_size=self.evolve_kwargs['window_size'],
                           boundary_tol=self.evolve_kwargs['boundary_tol'],
                           mutation_types=self.evolve_kwargs['mutation_types'],
                           mut_ball_type=self.evolve_kwargs['mut_ball_type'],
                           mut_prob=self.evolve_kwargs['mut_prob'],
                           ms=self.evolve_kwargs['ms'],
                           mutation_patience=self.evolve_kwargs['mutation_patience'],
                           opt_options=self.evolve_kwargs['opt_options'],
                           minimum_search=self.evolve_kwargs['minimum_search'],
                           best_ind_viz=self.evolve_kwargs['best_ind_viz'],
                           plots=self.evolve_kwargs['plots'],
                           saves_id=self.evolve_kwargs['saves_id'],
                           verbose=self.evolve_kwargs['verbose'])

    def Gamma_search(self,
                     gamma_range,
                     resolution,
                     n_trials):

        if self.old_format:
            seed=time.time_ns()
            random.seed(seed)
            for net in self.nets:
                (v_coords,
                 v_mat,
                 faces_mat,
                 faces,
                 faces_sides,
                 hinges,
                 edges,
                 v_sets,
                 branches,
                 edge_norm) = load_net(poly_dic, self.poly_id, net, tol=1e-2)

                kwargs = {'vertices_coordinates': v_coords,
                          'v_adj_mat': v_mat,
                          'faces_mat': faces_mat,
                          'faces': faces,
                          'faces_sides': faces_sides,
                          'hinges': hinges,
                          'edges': edges,
                          'vertices_sets': v_sets,
                          'branches': branches,
                          'edge_norm': edge_norm,
                          'tol': 1e-2,
                          'fold_tol': 1e-3,
                          'c_1': 1,
                          'c_2': 0,
                          'c_3': 0,
                          'hinge_trofs': [],
                          'fit_overhead': None
                          }

                pop=Population(pop_size=100,
                                seed=seed,
                                **kwargs)

                pop.gamma_search(gamma_range=gamma_range,
                                 resolution=resolution,
                                 n_trials=30,
                                 save_dir=f'{self.poly_id}_{net}_{self.evolve_kwargs[-1]}',
                                 seed=seed,
                                 **self.evolve_kwargs)
        else:
            seed = time.time_ns()
            random.seed(seed)
            for net in self.nets:
                (v_coords,
                 v_mat,
                 faces_mat,
                 faces,
                 faces_sides,
                 hinges,
                 edges,
                 v_sets,
                 branches,
                 edge_norm) = load_net(poly_dic, f'{self.n_faces}/{self.poly_id}', f'{net}.json', tol=1e-2,
                                       new_format=True)

                kwargs = {'vertices_coordinates': v_coords,
                          'v_adj_mat': v_mat,
                          'faces_mat': faces_mat,
                          'faces': faces,
                          'faces_sides': faces_sides,
                          'hinges': hinges,
                          'edges': edges,
                          'vertices_sets': v_sets,
                          'branches': branches,
                          'edge_norm': edge_norm,
                          'tol': 1e-2,
                          'fold_tol': 1e-3,
                          'c_1': 1,
                          'c_2': 0,
                          'c_3': 0,
                          'hinge_trofs': [],
                          'fit_overhead': None
                          }

                pop = Population(pop_size=100,
                                 seed=seed,
                                 **kwargs)

                pop.gamma_search(gamma_range=[0,4],
                                 resolution=0.1,
                                 n_trials=n_trials,
                                 save_dir=f"{self.n_faces}_{self.poly_id}_{net}_{self.evolve_kwargs['model']}",
                                 seed=seed,
                                 **self.evolve_kwargs)

    def Ind(self,
            net,
            genotype):

        if self.old_format:

            (v_coords,
             v_mat,
             faces_mat,
             faces,
             faces_sides,
             hinges,
             edges,
             v_sets,
             branches,
             edge_norm) = load_net(poly_dic, self.poly_id, net, tol=1e-2)

            kwargs = {'vertices_coordinates': v_coords,
                      'v_adj_mat': v_mat,
                      'faces_mat': faces_mat,
                      'faces': faces,
                      'faces_sides': faces_sides,
                      'hinges': hinges,
                      'edges': edges,
                      'vertices_sets': v_sets,
                      'branches': branches,
                      'edge_norm': edge_norm,
                      'tol': 1e-2,
                      'fold_tol': 1e-3,
                      'c_1': 1,
                      'c_2': self.gamma_dic[self.poly_id],
                      'hinge_trofs': [],
                      'fit_overhead': None}

            ind=Individual(genotype=genotype,**kwargs)
            graph_viz(ind.phenotype, kwargs['v_adj_mat'], colored_faces=kwargs['faces'], reference_planes=True,
                      show=1)

        else:

            (v_coords,
             v_mat,
             faces_mat,
             faces,
             faces_sides,
             hinges,
             edges,
             v_sets,
             branches,
             edge_norm) = load_net(poly_dic, f'{self.n_faces}/{self.poly_id}', f'{net}.json', tol=1e-2,
                                   new_format=True)

            kwargs = {'vertices_coordinates': v_coords,
                      'v_adj_mat': v_mat,
                      'faces_mat': faces_mat,
                      'faces': faces,
                      'faces_sides': faces_sides,
                      'hinges': hinges,
                      'edges': edges,
                      'vertices_sets': v_sets,
                      'branches': branches,
                      'edge_norm': edge_norm,
                      'tol': 1e-2,
                      'fold_tol': 1e-3,
                      'c_1': 1,
                      'c_2': self.gamma_dic[self.poly_id],
                      'hinge_trofs': [],
                      'fit_overhead': None}

            ind = Individual(genotype=genotype, **kwargs)
            graph_viz(ind.phenotype, kwargs['v_adj_mat'], colored_faces=kwargs['faces'], reference_planes=True,
                      show=1)


