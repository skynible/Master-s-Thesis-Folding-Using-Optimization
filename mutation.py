import networkx as nx
import plotly.graph_objects as go
import numpy as np
import random
from charles import Individual
from handling import fold
import json
import os
import copy
from scipy.spatial.transform import Rotation as R
from mpmath import mp
import time

def basic_angle_mutation(ind_genes):

    random_gene=random.randint(0, len(ind_genes)-1)
    random_angle=random.uniform(0,np.pi)
    ind_genes[random_gene]=random_angle
    return ind_genes

def basic_hinge_mutation(ind_genes):

    random_gene1 = random.randint(0, len(ind_genes) - 1)
    random_gene2 = random.randint(0, len(ind_genes)-1)
    ind_genes[random_gene1], ind_genes[random_gene2]= ind_genes[random_gene2], ind_genes[random_gene1]
    return ind_genes

def ball_mutation(ind_genes,ms,boundary_tol,single=False,adaptive=False,proportinal=False,**kwargs):

    if proportinal:
        hinge_scores = Individual(genotype=ind_genes, hinge_scores=True, **kwargs).hinge_scores
        total_score = sum(hinge_scores)
        mss=[]
        for hinge_score in hinge_scores:
            mss.append((hinge_score/total_score)*ms)
        mutation=[mss[gene]*(random.uniform(0, np.pi)-random.uniform(0,np.pi)) for gene in range(len(ind_genes))]
        new_genes = []
        for gene in range(len(ind_genes)):
            if np.isclose(ind_genes[gene]+mutation[gene],0,atol=boundary_tol) or ind_genes[gene]+mutation[gene]<0:
                new_genes.append(0)
            elif np.isclose(ind_genes[gene]+mutation[gene],np.pi,atol=boundary_tol) or ind_genes[gene]+mutation[gene]>np.pi:
                new_genes.append(np.pi)
            else:
                new_genes.append(ind_genes[gene]+mutation[gene])
        return np.array(new_genes)

    if adaptive:
        hinge_scores=Individual(genotype=ind_genes,hinge_scores=True,**kwargs).hinge_scores
        total_score=sum(hinge_scores)
        prob=0
        accumulated_prob=[]
        for hinge_score in hinge_scores:
            prob += (hinge_score/total_score)
            accumulated_prob.append(prob)
        accumulated_prob[-1] = 1
        draw=random.random()
        for index in range(len(accumulated_prob)):
            if draw<accumulated_prob[index]:
                selected_gene=index

        mutation=ms*(random.uniform(0,np.pi) - random.uniform(0,np.pi))
        if np.isclose(ind_genes[selected_gene]+mutation,0,atol=boundary_tol) or ind_genes[selected_gene]+mutation<0:
            ind_genes[selected_gene]=0
        elif np.isclose(ind_genes[selected_gene]+mutation,np.pi,atol=boundary_tol) or ind_genes[selected_gene]+mutation>np.pi:
            ind_genes[selected_gene]=np.pi
        else:
            ind_genes[selected_gene]=ind_genes[selected_gene]+mutation
        return ind_genes

    if single:
        mutation=ms*(random.uniform(0,np.pi)-random.uniform(0,np.pi))
        mut_gene=random.randint(0,len(ind_genes)-1)
        if np.isclose(ind_genes[mut_gene]+mutation,0,atol=boundary_tol) or ind_genes[mut_gene]+mutation<0:
            ind_genes[mut_gene]=0
        elif np.isclose(ind_genes[mut_gene]+mutation,np.pi,atol=boundary_tol) or ind_genes[mut_gene]+mutation>np.pi:
            ind_genes[mut_gene]=np.pi
        else:
            ind_genes[mut_gene]=ind_genes[mut_gene]+mutation

        return ind_genes

    else:
        mutation=[ms*(random.uniform(0,np.pi)-random.uniform(0,np.pi)) for gene in ind_genes]
        new_genes=[]
        for gene in range(len(ind_genes)):
            if np.isclose(ind_genes[gene]+mutation[gene],0,atol=boundary_tol) or ind_genes[gene]+mutation[gene]<0:
                new_genes.append(0)
            elif np.isclose(ind_genes[gene]+mutation[gene],np.pi,atol=boundary_tol) or ind_genes[gene]+mutation[gene]>np.pi:
                new_genes.append(np.pi)
            else:
                new_genes.append(ind_genes[gene]+mutation[gene])
        return np.array(new_genes)





