import networkx as nx
import plotly.graph_objects as go
import numpy as np
import random
from collections import defaultdict
import random
import json
import os
import copy
from scipy.spatial.transform import Rotation as R
from mpmath import mp
import time


def shuffle_with_positions_duplicates(parent):
    shuffled = parent.copy()
    random.shuffle(shuffled)

    # Use defaultdict to handle duplicates
    position_dict = defaultdict(list)

    for index, value in enumerate(shuffled):
        position_dict[value].append(index)

    return shuffled, dict(position_dict)

def cycle_xo(parent1,parent2):

    indexes1=list(range(len(parent1)))
    indexes2 = list(range(len(parent2)))
    random.shuffle(indexes1)
    random.shuffle(indexes2)
    child1=[0 for _ in range(len(parent1))]
    child2=[0 for _ in range(len(parent2))]
    current=random.randint(0,len(parent1)-1)
    index_set=set(range(len(parent1)))
    used_set=set({})
    not_same=True
    while not_same:
        child1[indexes1[current]]=parent1[indexes1[current]]
        child2[indexes2[current]]=parent2[indexes2[current]]
        used_set.add(current)
        next=indexes2.index(indexes1[current])
        if next not in used_set:
            current=next
        else:
            not_same=False

    remaining_set=index_set-used_set
    for index in remaining_set:
        child1[indexes2[index]]=parent2[indexes2[index]]
        child2[indexes1[index]]=parent1[indexes1[index]]

    return child1, child2

# def PMX(parent1,parent2,window_size):
#
#     n=len(parent1)
#     start=random.randint(0, n-window_size)
#     window_indices=list(range(start, start+window_size))
#
#     child1=[None]*n
#     child2=[None]*n
#
#     for i in window_indices:
#         child1[i]=parent2[i]
#         child2[i]=parent1[i]
#
#     mapping_p1_to_p2={parent1[i]: parent2[i] for i in window_indices}
#     mapping_p2_to_p1={parent2[i]: parent1[i] for i in window_indices}
#     print('mapping_p1_to_p2:',mapping_p1_to_p2)
#     print('mapping_p2_to_p1:', mapping_p2_to_p1)
#     for i in range(n):
#         if child1[i] is None:
#             val=parent1[i]
#             while val in mapping_p1_to_p2:
#                 val=mapping_p1_to_p2[val]
#             child1[i]=val
#
#     for i in range(n):
#         if child2[i] is None:
#             val=parent2[i]
#             while val in mapping_p2_to_p1:
#                 val=mapping_p2_to_p1[val]
#             child2[i]=val
#
#     return child1,child2

def PMX(parent1, parent2, window_size):

    n = len(parent1)
    start = random.randint(0, n - window_size)
    window_indices = list(range(start, start + window_size))

    child1=[None]*n
    child2=[None]*n

    # Copy the window from parents to children (swap)
    for i in window_indices:
        child1[i] = parent2[i]
        child2[i] = parent1[i]

    mapping_p1_to_p2 = {parent1[i]: parent2[i] for i in window_indices}
    mapping_p2_to_p1 = {parent2[i]: parent1[i] for i in window_indices}

    for i in range(n):
        if child1[i] is None:
            val = parent1[i]
            visited = set()  # Track visited values to detect cycles
            while val in mapping_p1_to_p2:
                if val in visited:  # Cycle detected
                    break
                visited.add(val)
                val = mapping_p1_to_p2[val]
            child1[i] = val

    for i in range(n):
        if child2[i] is None:
            val = parent2[i]
            visited = set()
            while val in mapping_p2_to_p1:
                if val in visited:  # Cycle detected
                    break
                visited.add(val)
                val = mapping_p2_to_p1[val]
            child2[i] = val

    return child1, child2

# def PMX(parent1,parent2,window_size):
#
#
#     n = len(parent1)
#     start = random.randint(0, n - window_size)
#     window_indices = list(range(start, start + window_size))
#
#     swap_dic={}
#     swap_parent1=[None]*n
#     swap_parent2=[None]*n
#     for i in range(len(parent1)):
#         swap_dic[f'1.{i}']=parent1[i]
#         swap_dic[f'2.{i}']=parent2[i]
#         swap_parent1[i]=f'1.{i}'
#         swap_parent2[i] = f'2.{i}'
#
#     print('window indexes:',window_indices)
#     print('swap_dic:',swap_dic)
#     print('swap_parent1:', swap_parent1)
#     print('swap_parent2:', swap_parent2)
#
#     random.shuffle(swap_parent1)
#     random.shuffle(swap_parent2)
#
#     print('shuffled swap_parent1:', swap_parent1)
#     print('shuffled swap_parent2:', swap_parent2)
#
#     child1=[None]*n
#     child2=[None]*n
#
#     for i in window_indices:
#         child1[i] = swap_parent2[i]
#         child2[i] = swap_parent1[i]
#
#     visited_inds=[]
#     for i in range(len(swap_parent2)):
#         if i not in window_indices:
#             ind=swap_parent2[i][-1]
#             if ind not in visited_inds:





def geometric_xo(parent1,parent2):
    draw=random.random()
    child=(draw*parent1)+((1-draw)*parent2)
    return child

def random_crossover(parent1,parent2):
    child1=[]
    child2=[]
    for gene in range(len(parent1)):
        draw=random.random()
        if draw<0.5:
            child1.append(parent1[gene])
            child2.append(parent2[gene])
        else:
            child1.append(parent2[gene])
            child2.append(parent1[gene])
    return np.array(child1), np.array(child2)







# Example with duplicates
# list_with_duplicates = [2.345, 1.23, 2.345, 4.56, 1.23]
# shuffled, positions = shuffle_with_positions_duplicates(list_with_duplicates)
#
# print("List with duplicates:", list_with_duplicates)
# print("Shuffled:", shuffled)
# print("Positions:", positions)
# positions[2.345] might be [0, 3] if 2.345 appears at indices 0 and 3