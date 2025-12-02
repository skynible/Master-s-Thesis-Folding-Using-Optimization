import networkx as nx
import plotly.graph_objects as go
import numpy as np
import random
# import random
# import json
# import os
# import copy
# from scipy.spatial.transform import Rotation as R
# from mpmath import mp
# import time

def fps(population):

    max_fitness=max(ind.fitness for ind in population)
    r=[]
    cumulative=0
    total=sum(max_fitness-ind.fitness+1e-6 for ind in population)
    for ind in population:
        cumulative+=(max_fitness-ind.fitness+1e-6)/total
        r.append(cumulative)
    r[-1]=1
    draw1=random.random()
    draw2=random.random()
    for i in range(len(population)):
        if draw1<r[i]:
            index1=i
            break
    for i in range(len(population)):
        if draw2<r[i]:
            index2=i
            break

    return population[index1], population[index2]

def tournament_selection(population, tournament_size):

    parent_list = []
    for i in range(2):
        best_fitness = 1e30
        best_ind = 0
        for _ in range(tournament_size):
            draw = random.randint(0,len(population)-1)
            if best_fitness > population[draw].fitness:
                best_ind = draw
                best_fitness = population[draw].fitness
        parent_list.append(population[best_ind])

    return parent_list[0], parent_list[1]

def nested_tournament_selection(population, tournament_size):

    parent_list=[]
    for i in range(2):
        best_face_dist=1e30
        best_ind_face_dist=0
        for __ in range(tournament_size):
            best_edge_dist = 1e30
            best_ind_edge_dist = 0
            for _ in range(tournament_size):
                draw = random.randint(0, len(population)-1)
                if best_edge_dist > population[draw].edge_dist:
                    best_ind_edge_dist = draw
                    best_edge_dist = population[draw].edge_dist
            if best_face_dist>population[best_ind_edge_dist].face_dist:
                best_ind_face_dist=best_ind_edge_dist
                best_face_dist=population[best_ind_edge_dist].face_dist
        parent_list.append(population[best_ind_face_dist])

    return parent_list[0], parent_list[1]










