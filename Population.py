import numpy as np
import random
import os
import pickle
import matplotlib.pyplot as plt
import time
from handling import (load_net,graph_viz,poly_dic,compare_configs)
from mutation import basic_angle_mutation, basic_hinge_mutation,ball_mutation
from crossover import cycle_xo,geometric_xo,random_crossover,PMX
from selection import tournament_selection, fps
import warnings
from charles import Individual
from Optimization import single_start

import optuna
from functools import partial
import logging
from scipy.stats import entropy

warnings.filterwarnings("ignore")


class Population:

    def __init__(self,
                 pop_size,
                 **kwargs):

        self.individuals = []
        self.kwargs = kwargs
        self.size = pop_size
        self.init_max_fit=0
        self.init_min_fit=1e30

        for ind in range(pop_size):
            individual=Individual(**kwargs)
            if individual.fitness<self.init_min_fit:
                self.init_best_ind=individual

            self.individuals.append(individual)

    def get_best_individual(self):

        best_ind=self.individuals[0]
        best_fit = best_ind.fitness
        for ind in self.individuals:
            if best_fit > ind.fitness:
                best_fit = ind.fitness
                best_ind = ind

        return best_ind

    def phenotypic_entropy(self,max_fit,min_fit):
        phenotypic_entropy = 0
        for ind in self.individuals:
            minmax_fit=ind.fitness/max_fit
            if minmax_fit!=0:
                phenotypic_entropy -= minmax_fit*np.log(minmax_fit)

        return phenotypic_entropy

    def shannon_entropy(self, bins=15):
        n_dimensions = len(self.individuals[0].genotype)
        genotypes_list = []
        for ind in self.individuals:
            genotypes_list.append(ind.genotype)

        pop_list = np.array(genotypes_list)
        total_entropy = 0
        for dim in range(n_dimensions):
            hist, _ = np.histogram(pop_list[:, dim], bins=bins)
            prob = hist / (len(self.individuals))
            total_entropy += entropy(prob)

        return total_entropy

    def evolve(self,
               gens,
               elitism,
               fitness_sharing,
               early_stopping,
               selection_type,
               tour_size,
               xo_prob,
               xo_types,
               window_size,
               boundary_tol,
               mutation_types, # [prob1,prob2,prob3]
               mut_ball_type, # 0: no mutation change, 1:proportional mutation, 2:adaptive mutation, 3:single mutation
               mut_prob,
               ms,
               mutation_patience,
               opt_options,
               minimum_search=0,
               best_ind_viz=0, # 0: no viz, 1: viz, 2: save html viz, 3: save html gif, 4: save html viz and gif
               plots=0, # 0: no plots, 1: show plot, 2:save plot in saves_id
               saves_id=None,
               verbose=False):

        ant_best_ind_fit=1e30
        patience=0
        kwargs=self.kwargs
        history=[]
        phenotypic_entropy_history=[]
        dist_history = []
        face_dist_history = []
        adaptive_mutation=False
        min_fit=self.init_min_fit
        best_ind=self.init_best_ind

        for gen in range(gens):

            start = time.time()
            new_pop=[]
            ent=self.shannon_entropy()
            phenotypic_entropy_history.append(ent)
            history.append(best_ind.fitness)
            dist_history.append(best_ind.edge_distance)
            face_dist_history.append(best_ind.face_dist)
            min_fit=1e50

            if verbose:
                print(F'##### GEN {gen + 1} #####')
                print('best fit:', best_ind.fitness)
                print('best edge_dist:', best_ind.edge_distance)
                print('best face_dist:', best_ind.face_dist)
                print('best ind:', best_ind.genotype_m)

            if early_stopping != 0:
                if ant_best_ind_fit == best_ind.fitness:
                    patience += 1
                if ant_best_ind_fit != best_ind.fitness:
                    patience = 0
                if patience == early_stopping:
                    break
                ant_best_ind_fit = best_ind.fitness
            if elitism:
                if best_ind.fitness<min_fit:
                    min_fit=best_ind.fitness
                new_pop.append(best_ind.copy(**kwargs))

            if fitness_sharing!=0:
                for ind in range(len(self.individuals)):
                    sharing_coeficient = 0
                    for ind_ in range(len(self.individuals)):
                        if ind != ind_:
                            dist = np.linalg.norm(self.individuals[ind].genotype - self.individuals[ind_].genotype)
                            if dist < fitness_sharing:
                                sharing_coeficient += 1 - (dist / fitness_sharing)
                    # print('sharing:',sharing_coeficient)
                    if sharing_coeficient != 0:
                        self.individuals[ind].fitness = self.individuals[ind].fitness * sharing_coeficient


            while len(new_pop) < len(self.individuals):

                ###### SELECTION CROSSOVER ########################################################
                if selection_type==0:
                    parent1, parent2 = tournament_selection(self.individuals, tour_size)
                elif selection_type==1:
                    parent1, parent2 = fps(self.individuals)
                
                xo_draw = random.random()
                replication = False
                if xo_draw < xo_prob:
                    xo_accumulated_prob = []
                    p = 0
                    for prob in xo_types:
                        p += prob
                        xo_accumulated_prob.append(p)
                    draw = random.random()

                    if draw<xo_accumulated_prob[0]:
                        child1,child2=random_crossover(parent1.genotype, parent2.genotype)
                        replication=True
                    elif xo_accumulated_prob[0]<draw<xo_accumulated_prob[1]:
                        child1,child2=cycle_xo(parent1.genotype, parent2.genotype)
                        replication=True
                    elif xo_accumulated_prob[1]<draw<xo_accumulated_prob[2]:
                        w=int(round(window_size*len(parent1.genotype)))
                        if w==0:
                            w=1
                        if w>len(parent1.genotype)-2:
                            w=len(parent1.genotype)-2
                        child1,child2=PMX(parent1.genotype, parent2.genotype,window_size=w)
                        replication=True
                    elif xo_accumulated_prob[2]<draw<xo_accumulated_prob[3]:
                        child1=geometric_xo(parent1.genotype, parent2.genotype)
                        replication=False

                else:
                    replication = True
                    child1 = parent1.genotype.copy()
                    child2 = parent2.genotype.copy()

                ###### MUTATION #################################################################

                accumulated_prob = []
                p=0
                for prob in mutation_types:
                    p+=prob
                    accumulated_prob.append(p)
                draw=random.random()

                if draw<accumulated_prob[0]:
                    if replication:
                        draw1 = random.random()
                        draw2 = random.random()
                        if patience == mutation_patience:
                            adaptive_mutation=True

                        if mut_ball_type==0 or adaptive_mutation==False:
                            if draw1 < mut_prob:
                                child1 = ball_mutation(ind_genes=child1,ms=ms, boundary_tol=boundary_tol,**kwargs)
                            if draw2 < mut_prob:
                                child2 = ball_mutation(ind_genes=child2,ms=ms, boundary_tol=boundary_tol,**kwargs)

                        elif mut_ball_type==1 and adaptive_mutation==True:
                            if draw1 < mut_prob:
                                child1 = ball_mutation(ind_genes=child1,ms=2, boundary_tol=boundary_tol,proportinal=True,**kwargs)
                            if draw2 < mut_prob:
                                child2 = ball_mutation(ind_genes=child2,ms=2, boundary_tol=boundary_tol,proportinal=True,**kwargs)

                        elif mut_ball_type==2 and adaptive_mutation==True:
                            if draw1 < mut_prob:
                                child1 = ball_mutation(ind_genes=child1,ms=2, boundary_tol=boundary_tol,adaptive=True,**kwargs)
                            if draw2 < mut_prob:
                                child2 = ball_mutation(ind_genes=child2,ms=2, boundary_tol=boundary_tol,adaptive=True,**kwargs)

                        elif mut_ball_type==3 and adaptive_mutation==True:
                            if draw1 < mut_prob:
                                child1 = ball_mutation(ind_genes=child1,ms=2, boundary_tol=boundary_tol,single=True,**kwargs)
                            if draw2 < mut_prob:
                                child2 = ball_mutation(ind_genes=child2,ms=2, boundary_tol=boundary_tol,single=True,**kwargs)

                        ind1 = Individual(genotype=child1, **kwargs)
                        ind2 = Individual(genotype=child2, **kwargs)

                        if len(self.individuals)-len(new_pop)==1:
                            draw=random.random()
                            if draw<0.5:
                                new_pop.append(ind1)
                                if ind1.fitness < min_fit:
                                    min_fit = ind1.fitness
                                    best_ind=ind1.copy(**kwargs)
                            else:
                                new_pop.append(ind2)
                                if ind2.fitness < min_fit:
                                    min_fit=ind2.fitness
                                    best_ind=ind2.copy(**kwargs)
                        else:
                            new_pop.append(ind1)
                            new_pop.append(ind2)
                            if ind1.fitness<min_fit:
                                min_fit=ind1.fitness
                                best_ind=ind1.copy(**kwargs)
                            if ind2.fitness<min_fit:
                                min_fit=ind2.fitness
                                best_ind=ind2.copy(**kwargs)

                    else:
                        draw=random.random()
                        if patience == mutation_patience:
                            adaptive_mutation = True

                        if mut_ball_type == 0 or adaptive_mutation == False:
                            if draw < mut_prob:
                                child1 = ball_mutation(ind_genes=child1, ms=ms, boundary_tol=boundary_tol, **kwargs)

                        elif mut_ball_type == 1 and adaptive_mutation == True:
                            if draw < mut_prob:
                                child1 = ball_mutation(ind_genes=child1, ms=2, boundary_tol=boundary_tol,
                                                       proportinal=True, **kwargs)

                        elif mut_ball_type == 2 and adaptive_mutation == True:
                            if draw < mut_prob:
                                child1 = ball_mutation(ind_genes=child1, ms=2, boundary_tol=boundary_tol, adaptive=True,
                                                       **kwargs)

                        elif mut_ball_type == 3 and adaptive_mutation == True:
                            if draw < mut_prob:
                                child1 = ball_mutation(ind_genes=child1, ms=2, boundary_tol=boundary_tol, single=True,
                                                       **kwargs)

                        ind1 = Individual(genotype=child1, **kwargs)
                        new_pop.append(ind1)

                        if ind1.fitness<min_fit:
                            min_fit=ind1.fitness
                            best_ind = ind1.copy(**kwargs)

                elif accumulated_prob[0]<draw<accumulated_prob[1]:
                    if replication:
                        draw1 = random.random()
                        draw2 = random.random()
                        if draw1<mut_prob:
                            child1=basic_hinge_mutation(child1)
                        if draw2<mut_prob:
                            child2=basic_hinge_mutation(child2)

                        ind1 = Individual(genotype=child1, **kwargs)
                        ind2 = Individual(genotype=child2, **kwargs)
                        if len(self.individuals) - len(new_pop) == 1:
                            draw = random.random()
                            if draw < 0.5:
                                new_pop.append(ind1)
                                if ind1.fitness < min_fit:
                                    min_fit = ind1.fitness
                                    best_ind = ind1.copy(**kwargs)
                            else:
                                new_pop.append(ind2)
                                if ind2.fitness < min_fit:
                                    min_fit = ind2.fitness
                                    best_ind = ind2.copy(**kwargs)
                        else:
                            new_pop.append(ind1)
                            new_pop.append(ind2)
                            if ind1.fitness < min_fit:
                                min_fit = ind1.fitness
                                best_ind = ind1.copy(**kwargs)
                            if ind2.fitness < min_fit:
                                min_fit = ind2.fitness
                                best_ind = ind2.copy(**kwargs)

                    else:
                        draw=random.random()
                        if draw<mut_prob:
                            child1=basic_hinge_mutation(child1)
                        ind1=Individual(genotype=child1, **kwargs)
                        new_pop.append(ind1)

                        if ind1.fitness<min_fit:
                            min_fit=ind1.fitness
                            best_ind = ind1.copy(**kwargs)

                elif accumulated_prob[1] < draw < accumulated_prob[2]:
                    if replication:
                        draw1 = random.random()
                        draw2 = random.random()
                        if draw1 < mut_prob:
                            child1 = basic_angle_mutation(child1)
                        if draw2 < mut_prob:
                            child2 = basic_angle_mutation(child2)

                        ind1 = Individual(genotype=child1, **kwargs)
                        ind2 = Individual(genotype=child2, **kwargs)
                        if len(self.individuals) - len(new_pop) == 1:
                            draw = random.random()
                            if draw < 0.5:
                                new_pop.append(ind1)
                                if ind1.fitness < min_fit:
                                    min_fit = ind1.fitness
                                    best_ind = ind1.copy(**kwargs)

                            else:
                                new_pop.append(ind2)
                                if ind2.fitness < min_fit:
                                    min_fit = ind2.fitness
                                    best_ind = ind2.copy(**kwargs)

                        else:
                            new_pop.append(ind1)
                            new_pop.append(ind2)
                            if ind1.fitness < min_fit:
                                min_fit = ind1.fitness
                                best_ind = ind1.copy(**kwargs)
                            if ind2.fitness < min_fit:
                                min_fit = ind2.fitness
                                best_ind = ind2.copy(**kwargs)

                    else:
                        draw = random.random()
                        if draw < mut_prob:
                            child1 = basic_angle_mutation(child1)

                        ind1 = Individual(genotype=child1, **kwargs)
                        new_pop.append(ind1)

                        if ind1.fitness<min_fit:
                            min_fit=ind1.fitness
                            best_ind = ind1.copy(**kwargs)

            self.individuals = new_pop.copy()
            end = time.time()
            if verbose:
                print('elapsed_time:', end - start)
                print('adaptive_mutation:', adaptive_mutation)

        best_ind = self.get_best_individual()
        if verbose:
            print('final_best_ind:', best_ind.genotype)
        if best_ind_viz==1:
            graph_viz(best_ind.phenotype, kwargs['v_adj_mat'], colored_faces=kwargs['faces'], reference_planes=True,show=1)
        if best_ind_viz==2:
            graph_viz(best_ind.phenotype, kwargs['v_adj_mat'], colored_faces=kwargs['faces'], reference_planes=True,save=saves_id)
        if best_ind_viz==3:
            graph_viz(best_ind.phenotype, kwargs['v_adj_mat'], colored_faces=kwargs['faces'], reference_planes=True,gif=saves_id)
        if best_ind_viz==4:
            graph_viz(best_ind.phenotype, kwargs['v_adj_mat'], colored_faces=kwargs['faces'], reference_planes=True,save=saves_id,gif=saves_id)
        if plots==1:
            compare_configs(metric='mean', configs=[history, dist_history],
                            labels=['fitness', 'edge distance'],
                            title='Fitness History', solo_run=True)
            compare_configs(metric='mean', configs=[phenotypic_entropy_history],
                            labels=['phenotypic_entropy'],
                            title='Entropy History', solo_run=True)
            plt.clf()
            gamma_1 = []
            gamma_2 = []
            for ind in self.individuals:
                gamma_1.append(ind.edge_distance)
                gamma_2.append(ind.face_dist)
            plt.scatter(gamma_1, gamma_2)
            plt.scatter(best_ind.edge_distance, best_ind.face_dist, color='red')
            plt.title('Best Individuals')
            plt.xlabel(r'$\Gamma_1$')
            plt.ylabel(r'$\Gamma_2$')
            plt.legend()
            plt.minorticks_on()
            plt.grid(which="minor", linestyle=":", linewidth=0.75)
            # plt.axhline(y=last_gen_zones, color='r', linestyle=':')
            plt.grid()
            plt.show()

        if plots==2:
            compare_configs(metric='mean', configs=[history, dist_history],
                            labels=['fitness', 'edge distance'],
                            title='Fitness History', solo_run=True,save=saves_id)
            compare_configs(metric='mean', configs=[phenotypic_entropy_history],
                            labels=['phenotypic_entropy'],
                            title='Entropy History', solo_run=True,save=saves_id)
            plt.clf()
            gamma_1 = []
            gamma_2 = []
            for ind in self.individuals:
                gamma_1.append(ind.edge_distance)
                gamma_2.append(ind.face_dist)
            plt.scatter(gamma_1, gamma_2)
            plt.scatter(best_ind.edge_distance, best_ind.face_dist, color='red')
            plt.title('Best Individuals')
            plt.xlabel(r'$\Gamma_1$')
            plt.ylabel(r'$\Gamma_2$')
            plt.legend()
            plt.minorticks_on()
            plt.grid(which="minor", linestyle=":", linewidth=0.75)
            # plt.axhline(y=last_gen_zones, color='r', linestyle=':')
            plt.grid()
            os.makedirs(f'plots', exist_ok=True)
            plt.savefig(os.path.join('plots', f'{saves_id}_zones.png'))

        if minimum_search!=0:
            temp=best_ind.copy(**kwargs)
            ant_ind=temp.genotype
            for _ in range(minimum_search):

                if verbose:
                    print(f'##### Optimizing Best Individual {_} #####')

                found,minimum=single_start(start_point=ant_ind,method=opt_options['method'],options=opt_options,**kwargs)
                if found:
                    Ind=Individual(genotype=minimum,**kwargs)
                    if Ind.edge_distance>best_ind.edge_distance:
                        print('Method failed by edge distance')
                        print('edge distance:',Ind.edge_distance)
                        continue
                    ant_ind=minimum.copy()

                    if verbose:
                        print('method:',opt_options['method'])
                        print('Minimum found:',Ind.genotype)
                        print('Distance:',Ind.edge_distance)
                    break
                print('Method failed')
            if found!=True:
                print('Every method failed. Returning')

            Ind = Individual(genotype=ant_ind, **kwargs)
            if best_ind_viz==1:
                graph_viz(Ind.phenotype, kwargs['v_adj_mat'], colored_faces=kwargs['faces'],
                          reference_planes=True,show=1)
            if best_ind_viz==2:
                graph_viz(Ind.phenotype, kwargs['v_adj_mat'], colored_faces=kwargs['faces'],
                          reference_planes=True,save=saves_id+'_opt')
            if best_ind_viz==3:
                graph_viz(Ind.phenotype, kwargs['v_adj_mat'], colored_faces=kwargs['faces'],
                          reference_planes=True,gif=saves_id+'_opt')
            if best_ind_viz==4:
                graph_viz(Ind.phenotype, kwargs['v_adj_mat'], colored_faces=kwargs['faces'],
                          reference_planes=True,save=saves_id+'_opt',gif=saves_id+'_opt')

            return history, dist_history, face_dist_history, phenotypic_entropy_history, best_ind, Ind

        return history, dist_history, face_dist_history, phenotypic_entropy_history, best_ind

    def grid(self,
             n_trials,
             save_dir,
             seed,
             **evolve_kwargs):

        trials_history = [[] for _ in range(evolve_kwargs['gens'])]
        trials_dist = [[] for _ in range(evolve_kwargs['gens'])]
        trials_face_dist = [[] for _ in range(evolve_kwargs['gens'])]
        trials_entropy = [[] for _ in range(evolve_kwargs['gens'])]
        trials_opt_dist=[]
        trials_runtime=[]
        best_inds=[]
        opt_inds=[]

        mvp = None
        mvp_fitness = 1e30
        mvp_edge=None
        mvp_edge_dist=1e30
        mvp_opt = None
        mvp_fitness_opt = 1e30
        kwargs = self.kwargs

        for t in range(n_trials):

            start_t = time.time()
            print(f'Doing trial: {t}')
            self.__init__(pop_size=self.size,
                          **kwargs)

            if evolve_kwargs['minimum_search']==0:
                (history,
                 dist_history,
                 face_dist_history,
                 phenotypic_entropy_history,
                 best_ind) = self.evolve(evolve_kwargs['gens'],
                                         evolve_kwargs['elitism'],
                                         evolve_kwargs['fitness_sharing'],
                                         evolve_kwargs['early_stopping'],
                                         evolve_kwargs['selection_type'],
                                         evolve_kwargs['tour_size'],
                                         evolve_kwargs['xo_prob'],
                                         evolve_kwargs['xo_types'],
                                         evolve_kwargs['window_size'],
                                         evolve_kwargs['boundary_tol'],
                                         evolve_kwargs['mutation_types'],
                                         evolve_kwargs['mut_ball_type'],
                                         evolve_kwargs['mut_prob'],
                                         evolve_kwargs['ms'],
                                         evolve_kwargs['mutation_patience'],
                                         evolve_kwargs['opt_options'],
                                         evolve_kwargs['minimum_search'],
                                         evolve_kwargs['best_ind_viz'],
                                         evolve_kwargs['plots'],
                                         evolve_kwargs['saves_id'],
                                         evolve_kwargs['verbose'])

                if best_ind.fitness < mvp_fitness:
                    mvp = best_ind
                    mvp_fitness = best_ind.fitness

                if best_ind.edge_distance < mvp_edge_dist:
                    mvp_edge = best_ind
                    mvp_edge_dist = best_ind.edge_distance

                for i in range(evolve_kwargs['gens']):
                    trials_history[i].append(history[i])
                    trials_dist[i].append(dist_history[i])
                    trials_face_dist[i].append(face_dist_history[i])
                    trials_entropy[i].append(phenotypic_entropy_history[i])

            if evolve_kwargs['minimum_search']!=0:
                (history,
                 dist_history,
                 face_dist_history,
                 phenotypic_entropy_history,
                 best_ind,
                 opt_ind) = self.evolve(evolve_kwargs['gens'],
                                         evolve_kwargs['elitism'],
                                         evolve_kwargs['fitness_sharing'],
                                         evolve_kwargs['early_stopping'],
                                         evolve_kwargs['selection_type'],
                                         evolve_kwargs['tour_size'],
                                         evolve_kwargs['xo_prob'],
                                         evolve_kwargs['xo_types'],
                                         evolve_kwargs['window_size'],
                                         evolve_kwargs['boundary_tol'],
                                         evolve_kwargs['mutation_types'],
                                         evolve_kwargs['mut_ball_type'],
                                         evolve_kwargs['mut_prob'],
                                         evolve_kwargs['ms'],
                                         evolve_kwargs['mutation_patience'],
                                         evolve_kwargs['opt_options'],
                                         evolve_kwargs['minimum_search'],
                                         evolve_kwargs['best_ind_viz'],
                                         evolve_kwargs['plots'],
                                         evolve_kwargs['saves_id'],
                                         evolve_kwargs['verbose'])

                trials_opt_dist.append(opt_ind.edge_distance)
                opt_inds.append(opt_ind)
                best_inds.append(best_ind)

                if best_ind.fitness < mvp_fitness:
                    mvp = best_ind
                    mvp_fitness = best_ind.fitness

                if best_ind.edge_distance < mvp_edge_dist:
                    mvp_edge = best_ind
                    mvp_edge_dist = best_ind.edge_distance

                if opt_ind.fitness < mvp_fitness_opt:
                    mvp_opt = opt_ind
                    mvp_fitness_opt = opt_ind.fitness

                for i in range(evolve_kwargs['gens']):
                    trials_history[i].append(history[i])
                    trials_dist[i].append(dist_history[i])
                    trials_face_dist[i].append(face_dist_history[i])
                    trials_entropy[i].append(phenotypic_entropy_history[i])

            end_t = time.time()
            runtime=end_t - start_t
            print(f'Execution time: {runtime}')
            trials_runtime.append(runtime)

        ########################### TXT COMPILATION ###########################

        save_dir_c = os.path.join('grid', f'{save_dir}')
        os.makedirs(save_dir_c, exist_ok=True)

        lines = []  # where we store the lines to be written to the txt file that saves information of the grid
        lines.append(f"Population size: {self.size} \n")
        lines.append(f"Number of trials: {n_trials} \n\n")

        lines.append(f"Evolution function kwargs: \n")
        lines.append(f"\t gens: {evolve_kwargs['gens']} \n")
        lines.append(f"\t elitism: {evolve_kwargs['elitism']} \n")
        lines.append(f"\t fitness_sharing: {evolve_kwargs['fitness_sharing']} \n")
        lines.append(f"\t early_stopping: {evolve_kwargs['early_stopping']} \n")
        lines.append(f"\t selection_type: {evolve_kwargs['selection_type']} \n")
        lines.append(f"\t tour_size: {evolve_kwargs['tour_size']} \n")
        lines.append(f"\t xo_prob: {evolve_kwargs['xo_prob']} \n")
        lines.append(f"\t xo_types: {evolve_kwargs['xo_types']} \n")
        lines.append(f"\t window_size: {evolve_kwargs['window_size']} \n")
        lines.append(f"\t boundary_tol: {evolve_kwargs['boundary_tol']} \n")
        lines.append(f"\t mutation_types: {evolve_kwargs['mutation_types']} \n")
        lines.append(f"\t mut_ball_type: {evolve_kwargs['mut_ball_type']} \n")
        lines.append(f"\t mut_prob: {evolve_kwargs['mut_prob']} \n")
        lines.append(f"\t ms: {evolve_kwargs['ms']} \n")
        lines.append(f"\t mutation_patience: {evolve_kwargs['mutation_patience']} \n")
        lines.append(f"\t opt_options: {evolve_kwargs['opt_options']} \n")
        lines.append(f"\t minimum_search: {evolve_kwargs['minimum_search']} \n")
        lines.append(f"\t best_ind_viz: {evolve_kwargs['best_ind_viz']} \n")
        lines.append(f"\t plots: {evolve_kwargs['plots']} \n")
        lines.append(f"\t saves_id: {evolve_kwargs['saves_id']} \n")
        lines.append(f"\t verbose: {evolve_kwargs['verbose']} \n")
        lines.append(f"\t seed: {seed} \n")

        ###################### FILE SAVING ######################

        txt_dir = os.path.join('grid', f'{save_dir}', f'{save_dir}.txt')
        with open(txt_dir, 'w') as file:
            file.writelines(lines)

        compiled_histories_pickle_dir = os.path.join('grid', f'{save_dir}', f'{save_dir}_compiled_histories.pkl')
        with open(compiled_histories_pickle_dir, 'wb') as file:
            pickle.dump(trials_history, file)

        compiled_dist_pickle_dir = os.path.join('grid', f'{save_dir}', f'{save_dir}_compiled_dist.pkl')
        with open(compiled_dist_pickle_dir, 'wb') as file:
            pickle.dump(trials_dist, file)

        compiled_face_dist_pickle_dir = os.path.join('grid', f'{save_dir}', f'{save_dir}_compiled_face_dist.pkl')
        with open(compiled_face_dist_pickle_dir, 'wb') as file:
            pickle.dump(trials_face_dist, file)

        compiled_entropy_pickle_dir = os.path.join('grid', f'{save_dir}', f'{save_dir}_compiled_entropy.pkl')
        with open(compiled_entropy_pickle_dir, 'wb') as file:
            pickle.dump(trials_entropy, file)

        compiled_yields_pickle_dir = os.path.join('grid', f'{save_dir}', f'{save_dir}_compiled_yields.pkl')
        with open(compiled_yields_pickle_dir, 'wb') as file:
            pickle.dump(trials_opt_dist, file)

        mvp_genotype_pickle_dir = os.path.join('grid', f'{save_dir}', f'{save_dir}_mvp_genotype.pkl')
        with open(mvp_genotype_pickle_dir, 'wb') as file:
            pickle.dump(mvp.genotype, file)

        mvp_phenotype_pickle_dir = os.path.join('grid', f'{save_dir}', f'{save_dir}_mvp_phenotype.pkl')
        with open(mvp_phenotype_pickle_dir, 'wb') as file:
            pickle.dump(mvp.phenotype, file)

        mvp_edge_genotype_pickle_dir = os.path.join('grid', f'{save_dir}', f'{save_dir}_mvp_edge_genotype.pkl')
        with open(mvp_edge_genotype_pickle_dir, 'wb') as file:
            pickle.dump(mvp_edge.genotype, file)

        mvp_edge_phenotype_pickle_dir = os.path.join('grid', f'{save_dir}', f'{save_dir}_mvp_edge_phenotype.pkl')
        with open(mvp_edge_phenotype_pickle_dir, 'wb') as file:
            pickle.dump(mvp_edge.phenotype, file)

        if evolve_kwargs['minimum_search']!=0:

            mvp_opt_genotype_pickle_dir = os.path.join('grid', f'{save_dir}', f'{save_dir}_mvp_opt_genotype.pkl')
            with open(mvp_opt_genotype_pickle_dir, 'wb') as file:
                pickle.dump(mvp_opt.genotype, file)

            mvp_opt_phenotype_pickle_dir = os.path.join('grid', f'{save_dir}', f'{save_dir}_mvp_opt_phenotype.pkl')
            with open(mvp_opt_phenotype_pickle_dir, 'wb') as file:
                pickle.dump(mvp_opt.phenotype, file)

            opt_inds_pickle_dir = os.path.join('grid', f'{save_dir}', f'{save_dir}_opt_inds.pkl')
            with open(opt_inds_pickle_dir, 'wb') as file:
                pickle.dump(opt_inds, file)

            best_inds_pickle_dir = os.path.join('grid', f'{save_dir}', f'{save_dir}_best_inds.pkl')
            with open(best_inds_pickle_dir, 'wb') as file:
                pickle.dump(best_inds, file)

        kwargs_pickle_dir = os.path.join('grid', f'{save_dir}', f'{save_dir}_kwargs.pkl')
        with open(kwargs_pickle_dir, 'wb') as file:
            pickle.dump(self.kwargs, file)

        runtime_pickle_dir = os.path.join('grid', f'{save_dir}', f'{save_dir}_runtime.pkl')
        with open(runtime_pickle_dir, 'wb') as file:
            pickle.dump(trials_runtime, file)

    def gamma_search(self,
                     gamma_range,
                     resolution,
                     n_trials,
                     save_dir,
                     seed,
                     **evolve_kwargs):

        if evolve_kwargs['minimum_search']!=0:
            raise ValueError('Parameter minimum_search in evolve kwargs must be 0')

        gamma_history=[]
        face_dist_hist=[]
        kwargs = self.kwargs.copy()
        gamma_values = np.arange(gamma_range[0], gamma_range[1]+resolution, resolution)

        for gamma in gamma_values:

            print('############################################')
            print(f'Starting gamma: {gamma}')

            kwargs['c_2'] = gamma
            best_edge_distances = []
            best_face_distances = []
            for t in range(n_trials):
                print(f'Doing trial: {gamma}.{t}')
                start_t = time.time()
                self.__init__(pop_size=self.size,
                              **kwargs)

                (history,
                 dist_history,
                 face_dist_history,
                 phenotypic_entropy_history,
                 best_ind) = self.evolve(evolve_kwargs['gens'],
                                         evolve_kwargs['elitism'],
                                         evolve_kwargs['fitness_sharing'],
                                         evolve_kwargs['early_stopping'],
                                         evolve_kwargs['selection_type'],
                                         evolve_kwargs['tour_size'],
                                         evolve_kwargs['xo_prob'],
                                         evolve_kwargs['xo_types'],
                                         evolve_kwargs['window_size'],
                                         evolve_kwargs['boundary_tol'],
                                         evolve_kwargs['mutation_types'],
                                         evolve_kwargs['mut_ball_type'],
                                         evolve_kwargs['mut_prob'],
                                         evolve_kwargs['ms'],
                                         evolve_kwargs['mutation_patience'],
                                         evolve_kwargs['opt_options'],
                                         evolve_kwargs['minimum_search'],
                                         evolve_kwargs['best_ind_viz'],
                                         evolve_kwargs['plots'],
                                         evolve_kwargs['saves_id'],
                                         evolve_kwargs['verbose'])

                best_edge_distances.append(best_ind.edge_distance)
                best_face_distances.append(best_ind.face_dist)
                end_t = time.time()
                print(f'Execution time: {end_t - start_t}')

            gamma_history.append(best_edge_distances)
            face_dist_hist.append(best_face_distances)

        save_dir_c = os.path.join('gamma_search', f'{save_dir}')
        os.makedirs(save_dir_c, exist_ok=True)

        gamma_history_pickle_dir = os.path.join('gamma_search', f'{save_dir}', f'{save_dir}_gamma_history.pkl')
        with open(gamma_history_pickle_dir, 'wb') as file:
            pickle.dump(gamma_history, file)

        face_dist_history_pickle_dir = os.path.join('gamma_search', f'{save_dir}', f'{save_dir}_face_dist_history.pkl')
        with open(face_dist_history_pickle_dir, 'wb') as file:
            pickle.dump(face_dist_hist, file)

        gamma_values_pickle_dir = os.path.join('gamma_search', f'{save_dir}', f'{save_dir}_gamma_values.pkl')
        with open(gamma_values_pickle_dir, 'wb') as file:
            pickle.dump(gamma_values, file)

        lines = []
        lines.append(f"Population size: {self.size} \n")
        lines.append(f"gamma range: {gamma_range} \n")
        lines.append(f"gamma step: {resolution} \n")
        lines.append(f"Number of trials: {n_trials} \n\n")

        lines.append(f"Evolution function kwargs: \n")
        lines.append(f"\t gens: {evolve_kwargs['gens']} \n")
        lines.append(f"\t elitism: {evolve_kwargs['elitism']} \n")
        lines.append(f"\t fitness_sharing: {evolve_kwargs['fitness_sharing']} \n")
        lines.append(f"\t early_stopping: {evolve_kwargs['early_stopping']} \n")
        lines.append(f"\t selection_type: {evolve_kwargs['selection_type']} \n")
        lines.append(f"\t tour_size: {evolve_kwargs['tour_size']} \n")
        lines.append(f"\t xo_prob: {evolve_kwargs['xo_prob']} \n")
        lines.append(f"\t xo_types: {evolve_kwargs['xo_types']} \n")
        lines.append(f"\t window_size: {evolve_kwargs['window_size']} \n")
        lines.append(f"\t boundary_tol: {evolve_kwargs['boundary_tol']} \n")
        lines.append(f"\t mutation_types: {evolve_kwargs['mutation_types']} \n")
        lines.append(f"\t mut_ball_type: {evolve_kwargs['mut_ball_type']} \n")
        lines.append(f"\t mut_prob: {evolve_kwargs['mut_prob']} \n")
        lines.append(f"\t ms: {evolve_kwargs['ms']} \n")
        lines.append(f"\t mutation_patience: {evolve_kwargs['mutation_patience']} \n")
        lines.append(f"\t opt_options: {evolve_kwargs['opt_options']} \n")
        lines.append(f"\t minimum_search: {evolve_kwargs['minimum_search']} \n")
        lines.append(f"\t best_ind_viz: {evolve_kwargs['best_ind_viz']} \n")
        lines.append(f"\t plots: {evolve_kwargs['plots']} \n")
        lines.append(f"\t saves_id: {evolve_kwargs['saves_id']} \n")
        lines.append(f"\t verbose: {evolve_kwargs['verbose']} \n")
        lines.append(f"\t seed: {seed} \n")

        txt_dir = os.path.join('gamma_search', f'{save_dir}', f'{save_dir}.txt')
        with open(txt_dir, 'w') as file:
            file.writelines(lines)

        return gamma_history, gamma_values

    def Bayesian_GA_iter(self,
                         trial,
                         param_ranges,
                         trials_per_set,
                         metric='edge'):

        if metric!='edge' and metric!='fit':
            raise ValueError('Parameter metric must be either \'edge\' or \'fit\'')
        kwargs=self.kwargs
        evolve_kwargs={}
        evolve_kwargs['gens']=200
        evolve_kwargs['elitism']=True
        evolve_kwargs['fitness_sharing']=trial.suggest_float('fitness_sharing',param_ranges['fitness_sharing'][0],param_ranges['fitness_sharing'][1])
        evolve_kwargs['early_stopping']=0
        evolve_kwargs['selection_type']=trial.suggest_categorical('selection_type',param_ranges['selection_type'])
        if evolve_kwargs['selection_type']==0:
            evolve_kwargs['tour_size']=trial.suggest_int('tour_size',param_ranges['tour_size'][0],param_ranges['tour_size'][1])
        else:
            evolve_kwargs['tour_size']=0
        evolve_kwargs['xo_prob']=trial.suggest_float('xo_prob',param_ranges['xo_prob'][0],param_ranges['xo_prob'][1])

        xo_p1=trial.suggest_float("xo_p1", 0, 1)
        xo_p2=trial.suggest_float("xo_p2", 0, 1-xo_p1)
        xo_p3=trial.suggest_float("xo_p3", 0, 1-(xo_p1+xo_p2))
        xo_p4=1-xo_p1-xo_p2-xo_p3
        evolve_kwargs['xo_types']=[xo_p1,xo_p2,xo_p3,xo_p4]

        if evolve_kwargs['xo_types'][2]!=0:
            evolve_kwargs['window_size']=trial.suggest_float('window_size',param_ranges['window_size'][0],param_ranges['window_size'][1])
        else:
            evolve_kwargs['window_size']=0
        evolve_kwargs['boundary_tol']=1e-6
        p1=trial.suggest_float("p1", 0, 1)
        p2=trial.suggest_float("p2", 0, 1-p1)
        p3=1-p1-p2
        evolve_kwargs['mutation_types']=[p1,p2,p3]
        evolve_kwargs['mut_ball_type']=0
        evolve_kwargs['mut_prob'] = trial.suggest_float('mut_prob', param_ranges['mut_prob'][0],param_ranges['mut_prob'][1])
        evolve_kwargs['ms'] = trial.suggest_float('ms', param_ranges['ms'][0], param_ranges['ms'][1])
        if evolve_kwargs['mut_ball_type']!=0:
            evolve_kwargs['mutation_patience']=trial.suggest_int('mutation_patience',param_ranges['mutation_patience'][0],param_ranges['mutation_patience'][1])
        else:
            evolve_kwargs['mutation_patience']=-1

        evolve_kwargs['opt_options']={'method': 'Powell',
                                        'maxiter': None,
                                        }
        evolve_kwargs['minimum_search']=0
        evolve_kwargs['best_ind_viz']=0
        evolve_kwargs['plots']=0
        evolve_kwargs['saves_id']=None
        evolve_kwargs['verbose']=False

        print(evolve_kwargs)

        avg_fit=0
        avg_edge=0
        for t in range(trials_per_set):
            print('trial:',t)
            start=time.time()
            self.__init__(pop_size=self.size,
                          **kwargs)

            (history,
             dist_history,
             face_dist_history,
             phenotypic_entropy_history,
             best_ind) = self.evolve(evolve_kwargs['gens'],
                                     evolve_kwargs['elitism'],
                                     evolve_kwargs['fitness_sharing'],
                                     evolve_kwargs['early_stopping'],
                                     evolve_kwargs['selection_type'],
                                     evolve_kwargs['tour_size'],
                                     evolve_kwargs['xo_prob'],
                                     evolve_kwargs['xo_types'],
                                     evolve_kwargs['window_size'],
                                     evolve_kwargs['boundary_tol'],
                                     evolve_kwargs['mutation_types'],
                                     evolve_kwargs['mut_ball_type'],
                                     evolve_kwargs['mut_prob'],
                                     evolve_kwargs['ms'],
                                     evolve_kwargs['mutation_patience'],
                                     evolve_kwargs['opt_options'],
                                     evolve_kwargs['minimum_search'],
                                     evolve_kwargs['best_ind_viz'],
                                     evolve_kwargs['plots'],
                                     evolve_kwargs['saves_id'],
                                     evolve_kwargs['verbose'])


            avg_fit+=best_ind.fitness/trials_per_set
            avg_edge+=best_ind.edge_distance/trials_per_set
            end=time.time()
            print('elapsed time:',end-start)

        if metric=='fit':
            return avg_fit
        if metric=='edge':
            return avg_edge

    def Bayesian_GA(self,
                   param_ranges,
                   trials_per_set,
                   n_searches,
                   metric,
                   save_dir,
                   seed,
                   starting_model=False,
                   exists=False,
                   **evolve_kwargs):

        os.makedirs(f'studies/bayesian/{save_dir}', exist_ok=True)
        kwargs_pickle_dir = os.path.join('studies', 'bayesian', f'{save_dir}', f'kwargs.pkl')
        with open(kwargs_pickle_dir, 'wb') as file:
            pickle.dump(self.kwargs, file)

        ranges_pickle_dir = os.path.join('studies', 'bayesian', f'{save_dir}', f'param_ranges.pkl')
        with open(ranges_pickle_dir, 'wb') as file:
            pickle.dump(param_ranges, file)

        seed_dir = os.path.join('studies', 'bayesian', f'{save_dir}', f'seed.pkl')
        with open(seed_dir, 'wb') as file:
            pickle.dump(seed, file)

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s"
        )
        optuna.logging.set_verbosity(optuna.logging.INFO)
        objective_function = partial(
            self.Bayesian_GA_iter,
            param_ranges=param_ranges,
            trials_per_set=trials_per_set,
            metric=metric)

        if exists:
            study = optuna.load_study(study_name=f'{save_dir}',storage=f"sqlite:///studies/bayesian/{save_dir}/{save_dir}.db")

        else:
            study = optuna.create_study(direction="minimize",
                                        storage=f"sqlite:///studies/bayesian/{save_dir}/{save_dir}.db",
                                        study_name=f'{save_dir}')

        if starting_model:
            initial_params={'fitness_sharing':evolve_kwargs['fitness_sharing'],
                            'selection_type': evolve_kwargs['selection_type'],
                            'tour_size':evolve_kwargs['tour_size'],
                            'xo_prob':evolve_kwargs['xo_prob'],
                            'xo_p1':1,
                            'xo_p2':0,
                            'xo_p3':0,
                            'xo_p4':0,
                            'window_size': evolve_kwargs['window_size'],
                            'p1':1,
                            'p2':0,
                            'mut_prob':evolve_kwargs['mut_prob'],
                            'ms':evolve_kwargs['ms']}
            study.enqueue_trial(initial_params)

        study.optimize(objective_function, n_trials=n_searches)

    def Bayesian_opt_iter(self,
                         trial,
                         param_ranges,
                         trials_per_set,
                          **evolve_kwargs):

        if evolve_kwargs['opt_options']['method']=='Powell':
            evolve_kwargs['opt_options']['maxiter']=trial.suggest_int('maxiter',param_ranges['maxiter'][0],param_ranges['maxiter'][1])

        if evolve_kwargs['opt_options']['method']=='Nelder-Mead':
            evolve_kwargs['opt_options']['maxiter']=trial.suggest_int('maxiter',param_ranges['maxiter'][0],
                                                                      param_ranges['maxiter'][1])
            evolve_kwargs['opt_options']['maxfev'] = trial.suggest_int('maxfev', param_ranges['maxfev'][0],
                                                                        param_ranges['maxfev'][1])
            evolve_kwargs['opt_options']['adaptive'] = trial.suggest_bool('adaptive', param_ranges['adaptive'][0],
                                                                       param_ranges['adaptive'][1])

        if evolve_kwargs['opt_options']['method']=='CG':
            evolve_kwargs['opt_options']['maxiter']=trial.suggest_int('maxiter',param_ranges['maxiter'][0],
                                                                      param_ranges['maxiter'][1])
            evolve_kwargs['opt_options']['norm'] = trial.suggest_int('norm', param_ranges['norm'][0],
                                                                        param_ranges['norm'][1])
            evolve_kwargs['opt_options']['eps'] = trial.suggest_float('adaptive', param_ranges['eps'][0],
                                                                       param_ranges['eps'][1])

            evolve_kwargs['opt_options']['c2'] = trial.suggest_float('adaptive', param_ranges['c2'][0],
                                                                     param_ranges['c2'][1])
            evolve_kwargs['opt_options']['c1'] = trial.suggest_float('adaptive', param_ranges['c1'][0],
                                                                    evolve_kwargs['opt_options']['c2'])



def Bayesian_GA_multiter(trial,
                         poly_ids,
                         nets,
                         param_ranges,
                         trials_per_set,
                         gamma_dic,
                         metric='edge'):

    if metric != 'edge' and metric != 'fit':
        raise ValueError('Parameter metric must be either \'edge\' or \'fit\'')

    evolve_kwargs = {}
    evolve_kwargs['gens'] = 200
    evolve_kwargs['elitism'] = True
    evolve_kwargs['fitness_sharing'] = trial.suggest_float('fitness_sharing', param_ranges['fitness_sharing'][0],
                                                           param_ranges['fitness_sharing'][1])
    evolve_kwargs['early_stopping'] = 0
    evolve_kwargs['selection_type'] = trial.suggest_categorical('selection_type', param_ranges['selection_type'])
    if evolve_kwargs['selection_type'] == 0:
        evolve_kwargs['tour_size'] = trial.suggest_int('tour_size', param_ranges['tour_size'][0],
                                                       param_ranges['tour_size'][1])
    else:
        evolve_kwargs['tour_size'] = 0
    evolve_kwargs['xo_prob'] = trial.suggest_float('xo_prob', param_ranges['xo_prob'][0], param_ranges['xo_prob'][1])

    xo_p1 = trial.suggest_float("xo_p1", 0, 1)
    xo_p2 = trial.suggest_float("xo_p2", 0, 1 - xo_p1)
    xo_p3 = trial.suggest_float("xo_p3", 0, 1 - (xo_p1 + xo_p2))
    xo_p4 = 1 - xo_p1 - xo_p2 - xo_p3
    evolve_kwargs['xo_types'] = [xo_p1, xo_p2, xo_p3, xo_p4]

    if evolve_kwargs['xo_types'][2] != 0:
        evolve_kwargs['window_size'] = trial.suggest_float('window_size', param_ranges['window_size'][0],
                                                           param_ranges['window_size'][1])
    else:
        evolve_kwargs['window_size'] = 0
    evolve_kwargs['boundary_tol'] = 1e-6
    p1 = trial.suggest_float("p1", 0, 1)
    p2 = trial.suggest_float("p2", 0, 1 - p1)
    p3 = 1 - p1 - p2
    evolve_kwargs['mutation_types'] = [p1, p2, p3]
    evolve_kwargs['mut_ball_type'] = 0
    evolve_kwargs['mut_prob'] = trial.suggest_float('mut_prob', param_ranges['mut_prob'][0],
                                                    param_ranges['mut_prob'][1])
    evolve_kwargs['ms'] = trial.suggest_float('ms', param_ranges['ms'][0], param_ranges['ms'][1])
    if evolve_kwargs['mut_ball_type'] != 0:
        evolve_kwargs['mutation_patience'] = trial.suggest_int('mutation_patience',
                                                               param_ranges['mutation_patience'][0],
                                                               param_ranges['mutation_patience'][1])
    else:
        evolve_kwargs['mutation_patience'] = -1

    evolve_kwargs['opt_options'] = {'method': 'Powell',
                                    'maxiter': None,
                                    }
    evolve_kwargs['minimum_search'] = 0
    evolve_kwargs['best_ind_viz'] = 0
    evolve_kwargs['plots'] = 0
    evolve_kwargs['saves_id'] = None
    evolve_kwargs['verbose'] = False
    print(evolve_kwargs)

    avg_fit = 0
    avg_edge = 0
    start=time.time()
    for poly_id in range(len(poly_ids)):
        for net in range(len(nets[poly_id])):

            if len(poly_ids[poly_id])>1:

                (v_coords,
                 v_mat,
                 faces_mat,
                 faces,
                 faces_sides,
                 hinges,
                 edges,
                 v_sets,
                 branches,
                 edge_norm) = load_net(poly_dic, f'{poly_ids[poly_id][0]}/{poly_ids[poly_id][1]}', f'{nets[poly_id][net]}.json', tol=1e-2, new_format=True)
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
                          'c_2': 0.55,
                          'hinge_trofs': [],
                          'fit_overhead': None}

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
                 edge_norm) = load_net(poly_dic, poly_ids[poly_id][0], nets[poly_id][net], tol=1e-2)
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
                          'c_2': gamma_dic[poly_ids[poly_id][0]],
                          'hinge_trofs': [],
                          'fit_overhead': None}

            for t in range(trials_per_set):
                print('trial:', t)
                trial_start = time.time()
                pop=Population(pop_size=100,
                              **kwargs)

                (history,
                 dist_history,
                 face_dist_history,
                 phenotypic_entropy_history,
                 best_ind) = pop.evolve(evolve_kwargs['gens'],
                                         evolve_kwargs['elitism'],
                                         evolve_kwargs['fitness_sharing'],
                                         evolve_kwargs['early_stopping'],
                                         evolve_kwargs['selection_type'],
                                         evolve_kwargs['tour_size'],
                                         evolve_kwargs['xo_prob'],
                                         evolve_kwargs['xo_types'],
                                         evolve_kwargs['window_size'],
                                         evolve_kwargs['boundary_tol'],
                                         evolve_kwargs['mutation_types'],
                                         evolve_kwargs['mut_ball_type'],
                                         evolve_kwargs['mut_prob'],
                                         evolve_kwargs['ms'],
                                         evolve_kwargs['mutation_patience'],
                                         evolve_kwargs['opt_options'],
                                         evolve_kwargs['minimum_search'],
                                         evolve_kwargs['best_ind_viz'],
                                         evolve_kwargs['plots'],
                                         evolve_kwargs['saves_id'],
                                         evolve_kwargs['verbose'])

                avg_fit += best_ind.fitness / trials_per_set
                avg_edge += best_ind.edge_distance / (trials_per_set*len(edges))
                trial_end = time.time()
                print('elapsed time:', trial_end - trial_start)

    end=time.time()
    print('whole cycle elapsed time:', end - start)
    if metric == 'fit':
        return avg_fit
    if metric == 'edge':
        return avg_edge

def Bayesian_GA_multi(poly_ids,
                      nets,
                      param_ranges,
                      trials_per_set,
                      n_searches,
                      metric,
                      gamma_dic,
                      save_dir,
                      seed,
                      starting_model=False,
                      exists=False,
                      **evolve_kwargs):

    os.makedirs(f'studies/bayesian/{save_dir}', exist_ok=True)
    poly_and_nets_pickle_dir = os.path.join('studies', 'bayesian', f'{save_dir}', f'polys_and_nets.pkl')
    with open(poly_and_nets_pickle_dir, 'wb') as file:
        pickle.dump([poly_ids,nets], file)

    ranges_pickle_dir = os.path.join('studies', 'bayesian', f'{save_dir}', f'param_ranges.pkl')
    with open(ranges_pickle_dir, 'wb') as file:
        pickle.dump(param_ranges, file)

    seed_dir = os.path.join('studies', 'bayesian', f'{save_dir}', f'seed.pkl')
    with open(seed_dir, 'wb') as file:
        pickle.dump(seed, file)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )
    optuna.logging.set_verbosity(optuna.logging.INFO)
    objective_function = partial(
        Bayesian_GA_multiter,
        poly_ids=poly_ids,
        nets=nets,
        param_ranges=param_ranges,
        trials_per_set=trials_per_set,
        gamma_dic=gamma_dic,
        metric=metric)

    if exists:
        study = optuna.load_study(study_name=f'{save_dir}',storage=f"sqlite:///studies/bayesian/{save_dir}/{save_dir}.db")

    else:
        study = optuna.create_study(direction="minimize",
                                    storage=f"sqlite:///studies/bayesian/{save_dir}/{save_dir}.db",
                                    study_name=f'{save_dir}')

    if starting_model:
        initial_params={'fitness_sharing':evolve_kwargs['fitness_sharing'],
                        'selection_type': evolve_kwargs['selection_type'],
                        'tour_size':evolve_kwargs['tour_size'],
                        'xo_prob':evolve_kwargs['xo_prob'],
                        'xo_p1':1,
                        'xo_p2':0,
                        'xo_p3':0,
                        'xo_p4':0,
                        'window_size': evolve_kwargs['window_size'],
                        'p1':1,
                        'p2':0,
                        'mut_prob':evolve_kwargs['mut_prob'],
                        'ms':evolve_kwargs['ms']}
        study.enqueue_trial(initial_params)

    study.optimize(objective_function, n_trials=n_searches)