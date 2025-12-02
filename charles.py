import networkx as nx
import plotly.graph_objects as go
import numpy as np
import random
import math
import json
import os
import pickle
import copy
from scipy.spatial.transform import Rotation as R
from mpmath import mp
from itertools import product
import time
from handling import (adapted_dfs,branch_search, load_net, rotate_point, fold, triangulate_face, graph_viz,
                      array_division, plane_coefs, same_plane_intersection, diff_plane_intersection,
                      plane_intersect, overlap_check, poly_dic, points_plot,permutations,center_of_mass,inertia_tensor,
                      compare_configs,graph_mean_curvature)
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

class Individual:
    def __init__(self,
                 genotype=None,
                 min_angle=0,
                 hinge_scores=False,
                 **kwargs):

        if genotype is None:

            self.genotype=[]
            self.phenotype=kwargs['vertices_coordinates'].copy()
            for hinge in range(len(kwargs['hinges'])):
                random_angle=random.uniform(0,np.pi)
                if min_angle!=0:
                    if np.isclose(random_angle,np.pi,atol=min_angle):
                        if random_angle<np.pi:
                            random_angle=np.pi-min_angle
                        if random_angle>np.pi:
                            random_angle=np.pi+min_angle
                self.genotype.append(random_angle)

            self.genotype_m=self.genotype.copy()
            for hinge in kwargs['hinge_trofs']:
                self.genotype_m[hinge] = -self.genotype_m[hinge]

            self.genotype=np.array(self.genotype)
            self.genotype_m=np.array(self.genotype_m)
            self.fitness, self.edge_distance, self.face_dist= self.get_fitness(kwargs['hinges'],
                                                                                kwargs['edges'],
                                                                                kwargs['vertices_sets'],
                                                                                kwargs['branches'],
                                                                                kwargs['faces'],
                                                                                kwargs['faces_mat'],
                                                                                kwargs['fold_tol'],
                                                                                c_1=kwargs['c_1'],
                                                                                c_2=kwargs['c_2'])

            if np.isinf(self.fitness):
                self.fitness=1e10

        else:
            if min_angle!=0:
                for gene in range(len(genotype)):
                    if np.isclose(genotype[gene],np.pi,atol=min_angle):
                        if genotype[gene]<np.pi:
                            genotype[gene]=np.pi-min_angle
                        if genotype[gene]>np.pi:
                            genotype[gene]=np.pi+min_angle

            self.genotype_m = genotype.copy()
            for hinge in kwargs['hinge_trofs']:
                self.genotype_m[hinge] = -self.genotype_m[hinge]

            self.genotype=np.array(genotype)
            self.genotype_m = np.array(self.genotype_m)
            self.phenotype=kwargs['vertices_coordinates'].copy()
            if hinge_scores:
                self.hinge_scores=self.get_fitness(kwargs['hinges'],
                                                   kwargs['edges'],
                                                   kwargs['vertices_sets'],
                                                   kwargs['branches'],
                                                   kwargs['faces'],
                                                   kwargs['faces_mat'],
                                                   kwargs['fold_tol'],
                                                   c_1=kwargs['c_1'],
                                                   c_2=kwargs['c_2'],
                                                   hinge_scores=True)

            else:
                self.fitness, self.edge_distance, self.face_dist= self.get_fitness(kwargs['hinges'],
                                                                                    kwargs['edges'],
                                                                                    kwargs['vertices_sets'],
                                                                                    kwargs['branches'],
                                                                                    kwargs['faces'],
                                                                                    kwargs['faces_mat'],
                                                                                    kwargs['fold_tol'],
                                                                                    c_1=kwargs['c_1'],
                                                                                    c_2=kwargs['c_2'])
                if np.isinf(self.fitness):
                    self.fitness = 1e10
    def get_fitness(self,
                    hinges,
                    edges,
                    vertices_sets,
                    branches,
                    faces,
                    faces_mat,
                    fold_tol,
                    c_1=1,
                    c_2=1,
                    hinge_scores=False):

        fitness=0
        for gene in range(len(self.genotype)):
            self.phenotype=fold(hinges[gene], gene, self.genotype_m[gene], self.phenotype, vertices_sets, tol=fold_tol)

        if hinge_scores:
            face_scores=[]
            for face_edges in range(len(edges)):
                face_score=0
                for edge in edges[face_edges]:
                    min_distance = 1e30
                    for face_edges_ in range(len(edges)):
                        if face_edges != face_edges_:
                            for edge_ in edges[face_edges_]:
                                avg1 = (self.phenotype[edge[1]] + self.phenotype[edge[0]]) / 2
                                avg2 = (self.phenotype[edge_[1]] + self.phenotype[edge_[0]]) / 2
                                dist = np.linalg.norm(avg2 - avg1)
                                if dist<min_distance:
                                    min_distance=dist
                    face_score += min_distance
                face_scores.append(face_score)

            hinges_scores=[]
            for i,hinge in enumerate(hinges):
                hinge_score=0
                for rank,faces in enumerate(branches[i]):
                    for face in faces:
                        hinge_score+=(1/(rank+1))*face_scores[face]
                hinges_scores.append(hinge_score)
            self.hinge_scores=hinges_scores

            return hinges_scores

        else:
            adj_m=np.zeros((len(edges),len(edges)))
            for edge in range(len(edges)):
                min_distance=1e30
                for edge_ in range(len(edges)):
                    if faces_mat[edges[edge][2]][edges[edge_][2]]==0 and edges[edge][2]!=edges[edge_][2]:
                        avg1 = (self.phenotype[edges[edge][1]] + self.phenotype[edges[edge][0]]) / 2
                        avg2=(self.phenotype[edges[edge_][1]]+self.phenotype[edges[edge_][0]])/2
                        dist = np.linalg.norm(avg2 - avg1)
                        if dist<min_distance:
                            min_distance=dist
                            o=edge_

                if adj_m[edge][o]==0:
                    fitness += min_distance
                    adj_m[edge][o] = 1
                    adj_m[o][edge] = 1

            # for edge in range(len(edges)):
            #     for edge_ in range(len(edges)):
            #         avg1=(self.phenotype[edges[edge][1]]+self.phenotype[edges[edge][0]]) / 2
            #         avg2=(self.phenotype[edges[edge_][1]]+self.phenotype[edges[edge_][0]])/2
            #         dist = np.linalg.norm(avg2 - avg1)
            #         fitness+=dist/2

            edge_dist=fitness
            fitness=fitness*c_1

            # print('############################################')
            # print('############################################')

            # for face_edges in range(len(edges)):
            #     for edge in edges[face_edges]:
            #         min_distance=1e30
            #         for face_edges_ in range(len(edges)):
            #             if face_edges!=face_edges_ and faces_mat[face_edges][face_edges_]==0:
            #                 for edge_ in edges[face_edges_]:
            #                     avg1=(self.phenotype[edge[1]]+self.phenotype[edge[0]])/2
            #                     avg2=(self.phenotype[edge_[1]]+self.phenotype[edge_[0]])/2
            #                     dist = np.linalg.norm(avg2 - avg1)
            #                     if dist<min_distance:
            #                         min_distance=dist
            #                         o=edge_
            #         fitness += min_distance
            #         print('edge:',edge)
            #         print('o:', o)
            #         print('sum:',min_distance)
            #         print('##################')
            # edge_dist = fitness/2
            # fitness=(fitness/2)*c_1
            # print('############################################')
            # print('############################################')

            face_term=0
            face_dist_sum=0
            for face in range(len(faces)):
                for face_ in range(face+1,len(faces)):
                    if faces_mat[face][face_]==1:
                        avg1=0
                        avg2=0
                        for vertex in faces[face]:
                            avg1+=self.phenotype[vertex]/len(faces[face])
                        for vertex in faces[face_]:
                            avg2+=self.phenotype[vertex]/len(faces[face_])

                        dist=np.linalg.norm(avg2-avg1)
                        face_term+=1/dist
                        face_dist_sum+=dist

            face_distance=face_term
            face_dist=face_term*c_2
            fitness+=face_dist

            # l=0
            # for gene in range(len(self.genotype)):
            #     p1=hinges[gene][0]
            #     p2=hinges[gene][1]
            #     f1=hinges[gene][2]
            #     f2=hinges[gene][3]
            #     h_c=(self.phenotype[p1]+self.phenotype[p2])/2
            #     avg1 = 0
            #     avg2 = 0
            #     for vertex in faces[f1]:
            #         avg1+=self.phenotype[vertex]/len(faces[f1])
            #     for vertex in faces[f2]:
            #         avg2+=self.phenotype[vertex]/len(faces[f2])
            #
            #     d1=np.linalg.norm(h_c-avg1)
            #     d2=np.linalg.norm(h_c-avg2)
            #
            #     l+=1/(np.sqrt(2*d1*d2*(1-np.cos(np.pi-self.genotype[gene]))))
            #
            # if round(face_distance,2)!=round(l,2):
            #     print('d:',face_distance)
            #     print('l:', l)
            #     print('#############')

            return fitness, edge_dist, face_distance

    def get_fitness_vert(self,
                    hinges,
                    edges,
                    vertices_sets,
                    branches,
                    faces,
                    faces_mat,
                    fold_tol,
                    c_1=1,
                    c_2=1,
                    hinge_scores=False):

        fitness=0
        for gene in range(len(self.genotype)):
            self.phenotype=fold(hinges[gene], gene, self.genotype_m[gene], self.phenotype, vertices_sets, tol=fold_tol)

        if hinge_scores:
            face_scores=[]
            for face_edges in range(len(edges)):
                face_score=0
                for edge in edges[face_edges]:
                    min_distance = 1e30
                    for face_edges_ in range(len(edges)):
                        if face_edges != face_edges_:
                            for edge_ in edges[face_edges_]:
                                avg1 = (self.phenotype[edge[1]] + self.phenotype[edge[0]]) / 2
                                avg2 = (self.phenotype[edge_[1]] + self.phenotype[edge_[0]]) / 2
                                dist = np.linalg.norm(avg2 - avg1)
                                if dist<min_distance:
                                    min_distance=dist
                    face_score += min_distance
                face_scores.append(face_score)

            hinges_scores=[]
            for i,hinge in enumerate(hinges):
                hinge_score=0
                for rank,faces in enumerate(branches[i]):
                    for face in faces:
                        hinge_score+=(1/(rank+1))*face_scores[face]
                hinges_scores.append(hinge_score)
            self.hinge_scores=hinges_scores

            return hinges_scores

        else:
            adj_m=np.zeros((len(edges),len(edges)))
            for edge in range(len(edges)):
                min_distance=1e30
                for edge_ in range(len(edges)):
                    if faces_mat[edges[edge][2]][edges[edge_][2]]==0 and edges[edge][2]!=edges[edge_][2]:
                        p1=self.phenotype[edges[edge][1]]
                        p2=self.phenotype[edges[edge][0]]
                        q1=self.phenotype[edges[edge_][1]]
                        q2=self.phenotype[edges[edge_][0]]
                        p1_q1=np.linalg.norm(p1-q1)
                        p1_q2 = np.linalg.norm(p1-q2)
                        if p1_q1<p1_q2:
                            p2_q2=np.linalg.norm(p2-q2)
                            dist=p1_q1+p2_q2
                        else:
                            p2_q1=np.linalg.norm(p2-q1)
                            dist = p1_q2 + p2_q1
                        if dist<min_distance:
                            min_distance=dist
                            o=edge_

                if adj_m[edge][o]==0:
                    fitness += min_distance
                    adj_m[edge][o] = 1
                    adj_m[o][edge] = 1

            # for edge in range(len(edges)):
            #     for edge_ in range(len(edges)):
            #         avg1=(self.phenotype[edges[edge][1]]+self.phenotype[edges[edge][0]]) / 2
            #         avg2=(self.phenotype[edges[edge_][1]]+self.phenotype[edges[edge_][0]])/2
            #         dist = np.linalg.norm(avg2 - avg1)
            #         fitness+=dist/2

            edge_dist=fitness
            fitness=fitness*c_1

            # print('############################################')
            # print('############################################')

            # for face_edges in range(len(edges)):
            #     for edge in edges[face_edges]:
            #         min_distance=1e30
            #         for face_edges_ in range(len(edges)):
            #             if face_edges!=face_edges_ and faces_mat[face_edges][face_edges_]==0:
            #                 for edge_ in edges[face_edges_]:
            #                     avg1=(self.phenotype[edge[1]]+self.phenotype[edge[0]])/2
            #                     avg2=(self.phenotype[edge_[1]]+self.phenotype[edge_[0]])/2
            #                     dist = np.linalg.norm(avg2 - avg1)
            #                     if dist<min_distance:
            #                         min_distance=dist
            #                         o=edge_
            #         fitness += min_distance
            #         print('edge:',edge)
            #         print('o:', o)
            #         print('sum:',min_distance)
            #         print('##################')
            # edge_dist = fitness/2
            # fitness=(fitness/2)*c_1
            # print('############################################')
            # print('############################################')

            face_term=0
            face_dist_sum=0
            for face in range(len(faces)):
                for face_ in range(face+1,len(faces)):
                    if faces_mat[face][face_]==1:
                        avg1=0
                        avg2=0
                        for vertex in faces[face]:
                            avg1+=self.phenotype[vertex]/len(faces[face])
                        for vertex in faces[face_]:
                            avg2+=self.phenotype[vertex]/len(faces[face_])

                        dist=np.linalg.norm(avg2-avg1)
                        face_term+=1/dist
                        face_dist_sum+=dist

            face_distance=face_term
            face_dist=face_term*c_2
            fitness+=face_dist

            # l=0
            # for gene in range(len(self.genotype)):
            #     p1=hinges[gene][0]
            #     p2=hinges[gene][1]
            #     f1=hinges[gene][2]
            #     f2=hinges[gene][3]
            #     h_c=(self.phenotype[p1]+self.phenotype[p2])/2
            #     avg1 = 0
            #     avg2 = 0
            #     for vertex in faces[f1]:
            #         avg1+=self.phenotype[vertex]/len(faces[f1])
            #     for vertex in faces[f2]:
            #         avg2+=self.phenotype[vertex]/len(faces[f2])
            #
            #     d1=np.linalg.norm(h_c-avg1)
            #     d2=np.linalg.norm(h_c-avg2)
            #
            #     l+=1/(np.sqrt(2*d1*d2*(1-np.cos(np.pi-self.genotype[gene]))))
            #
            # if round(face_distance,2)!=round(l,2):
            #     print('d:',face_distance)
            #     print('l:', l)
            #     print('#############')

            return fitness, edge_dist, face_distance

    def __len__(self):
        return len(self.genotype)

    def __getitem__(self, position):
        return self.genotype[position]

    def __setitem__(self, position, value):
        self.genotype[position] = value

    def copy(self,**kwargs):
        return Individual(genotype=self.genotype,**kwargs)


















