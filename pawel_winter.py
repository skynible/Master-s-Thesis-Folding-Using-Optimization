import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import copy
import itertools

#############################################################################
#  REFERENCE PAPER FOR THE ALGORITHM:                                       #
#  Winter, P. (1986). An algorithm for the enumeration of spanning trees.   #
#  BIT Numerical Mathematics, 26, 44-62.                                    #
#############################################################################

G=[[0,0,1,0,1,1],
    [0,0,0,1,1,1],
    [1,0,0,1,1,0],
    [0,1,1,0,0,1],
    [1,1,1,0,0,0],
    [1,1,0,1,0,0]]

def show_graph(G, seed=42):
    """ Provides visualization of an undirected graph G."""

    G_nx = nx.from_numpy_array(np.array(G))
    plt.figure(figsize=(8, 6))
    pos = nx.spring_layout(G_nx, seed=seed)
    nx.draw(G_nx, pos, with_labels=True, node_color='lightblue', node_size=700,
            font_size=15, font_color='black', font_weight='bold', edge_color='gray')
    plt.title("Graph from Adjacency Matrix")
    plt.show()

def node_with_label_exists(graph, label):
    node_labels = nx.get_node_attributes(graph, 'label')
    for node_id, node_label in node_labels.items():
        if node_label == label:
            return node_id
    return None

def bfs(G):

    """ Breadth first search to find a random
    spanning tree of an undirected graph G.
    Parameters:
        G(2D_array): adjacency matrix of G.
    Returns:
        T(2D_array): Edges of the spanning tree."""

    T=[] #tree edges
    tv=[] #tree vertices
    L=[] #booking list
    L_r=[]
    rank=-1
    init_v=np.random.randint(0,len(G))
    L.append(init_v)
    tv.append(init_v)

    while L:
        if len(L_r)==0:
            rank+=1
        current=L[0]
        L.pop(0)
        for neigh in range(len(G)):
            if G[current][neigh]==1 and \
            neigh not in L and \
            neigh not in tv:
                L.append(neigh)
                T.append([current,neigh])
                tv.append(neigh)
    return T
def initialization(G, relabel_viz=False,verbose=False): #verbose for debugging
    """ Labels the undirected graph G properly and
    generates the sets E, F, L and EE

    Parameters:
        G(2D_array): adjacency matrix of undirected graph G.
        relabel_viz(bool): Output G visualization.
        verbose(bool): Print details of calculation.

    Returns:
        E(3D_array): E[i][j] is an 1D_array with the edge labels connecting i and j.
        F(2D_array): F[i][j] is the first element of the array E[i][j].
        L(2D_array): L[i][j] is the last element of the array E[i][j].
        EE(3D_array): EE[i] is an 2D_array with the edges connecting to node i."""

    ##### Relabel G properly #####
    # The node label is the first index in G, so changing
    # labels means swapping lines and rows.

    T=bfs(G) #Find a random spanning tree
    if verbose:
        print('Spanning Tree:',T)
    num_nodes=len(G)
    new_G = []
    new_v=num_nodes-1
    old_labels=[] # for keeping track of the label switches
    while new_v!=1: # process every edge of T until we have one edge left in T
        leaf=False
        v=num_nodes-1
        flat_T = np.array(T).flatten()
        while not leaf:
            count=np.count_nonzero(flat_T==v)
            if count==1:
                index=int(np.where(flat_T==v)[0]/2)
                T.pop(index)
                new_G.insert(0,G[v].copy()) #append lines in the new labeling order
                old_labels.insert(0,v) #append old label
                new_v-=1
                leaf=True
            else:
                v-=1

    new_G.insert(0,G[T[0][0]].copy()) # process last edge separately (or the last node would not be renamed otherwise)
    old_labels.insert(0,T[0][0])
    new_G.insert(0,G[T[0][1]].copy())
    old_labels.insert(0,T[0][1])
    for node in range(num_nodes): # now we switch the elements in each line to match the new labels
        new_line=[]
        for old_label in old_labels:
            new_line.append(new_G[node][old_label])
        new_G[node]=new_line.copy()
    if verbose:
        print('Relabel:',old_labels)
    if relabel_viz:
        show_graph(G)
        show_graph(new_G)

    ##### generate E, F, L and EE #####
    E=copy.deepcopy(new_G)
    F=copy.deepcopy(new_G) # in a first stage F and L are the same as new_G
    L=copy.deepcopy(new_G) # deep copy is done so that when we change F, L and E, new_G does not change
    EE = []
    edge_num=1
    for i in range(num_nodes):
        EE_line=[]
        max_node=0
        for j in range(num_nodes):
            if new_G[i][j]==0:
                F[i][j]=None
                L[i][j] = None
            if new_G[i][j]==1 and j>i:  # generate E and EE knowing that E.
                EE_line.append([i,j])
                E[i][j]=[edge_num]
                F[i][j]=edge_num
                L[i][j]=edge_num
                edge_num+=1
                if j>max_node: # find MM[i]
                    max_node=j
            if new_G[i][j]==1 and j<i: # to name every edge uniquely we use the matrix symetry
                EE_line.append([i, j])
                E[i][j]=E[j][i]
                F[i][j]=F[j][i]
                L[i][j]=L[j][i]
                if j>max_node:
                    max_node=j
        EE.append(EE_line)

    #compute the inverse relabeling map
    relabeling_map=[0 for i in range(len(old_labels))]
    for new_label,old_label in enumerate(old_labels):
        relabeling_map[old_label]=new_label

    if verbose:
        print('G:', G)
        print('new_G:',new_G)
        print('E:', E)
        print('F:', F)
        print('L:', L)
        print('EE:',EE)

    return E, F, L, EE, relabeling_map
def contract(E, F, L, EE, c, r, stack, verbose=False):
    """ Contracts the graph along the edges that connect node c and r.
    Parameters:
        E(3D_array): E[i][j] is an 1D_array with the edge labels connecting i and j.
        F(2D_array): F[i][j] is the first element of the array E[i][j].
        L(2D_array): L[i][j] is the last element of the array E[i][j].
        EE(3D_array): EE[i] is an 2D_array with the edges connecting to node i.
        c(int): index of a node.
        r(int): index of a node.
        stack(2D_array): stack[0] 1D_array that keeps information about altered E arrays,
                         stack[1] 1D_array that books the r's already processed.
        verbose(bool): prints information about the calculations

    Returns:
        E(3D_array): New E after contraction.
        F(2D_array): New F after contraction.
        L(2D_array): New L after contraction.
        EE(3D_array): New EE after contraction.
        stack(2D_array): New stack after contraction. """

    EE[c]=[x for x in EE[c] if x[1]<r]+\
          [x for x in EE[c] if x[1]==r]+\
          [x for x in EE[c] if x[1]>r]

    if verbose:
        print('c:',c)
        print('r:',r)
        print('E:',E)
        print('F:', F)
        print('L:', L)
        print('EE:',EE)
        print('stack:', stack)

    for edge in EE[c]:
        if edge[1]==r:
            break
        else:
            if E[r][edge[1]]==0:
                EE[r].append([r,edge[1]])
                E[r][edge[1]]=copy.deepcopy(E[c][edge[1]])
                F[r][edge[1]]=F[c][edge[1]]
                L[r][edge[1]]=L[c][edge[1]]

            else:
                E[r][edge[1]]=E[r][edge[1]]+E[c][edge[1]]
                stack[0].append(L[r][edge[1]])
                L[r][edge[1]]=E[r][edge[1]][-1]
    if verbose:
        print('New E:',E)
        print('New F:', F)
        print('New L:', L)
        print('New EE:',EE)
        print('New stack:', stack)

    return E, F, L, EE, stack
def restore(E, F, L, EE, c, r, stack, verbose=False):
    """ Restore graph edges between node c and r.

    Parameters:
        E(3D_array): E[i][j] is an 1D_array with the edge labels connecting i and j.
        F(2D_array): F[i][j] is the first element of the array E[i][j].
        L(2D_array): L[i][j] is the last element of the array E[i][j].
        EE(3D_array): EE[i] is an 2D_array with the edges connecting to node i.
        c(int): index of a node.
        r(int): index of a node.
        stack(2D_array): stack[0] 1D_array that keeps information about altered E arrays,
                         stack[1] 1D_array that books the r's already processed.
        verbose(bool): prints information about the calculations

    Returns:
        E(3D_array): New E after restoration.
        F(2D_array): New F after restoration.
        L(2D_array): New L after restoration.
        EE(3D_array): New EE after restoration.
        stack(2D_array): New stack after restoration. """

    if verbose:
        print('c:',c)
        print('r:',r)
        print('Sorted EE[c]:',EE[c])
        print('E:',E)
        print('F:', F)
        print('L:', L)
        print('EE:',EE)
        print('stack:', stack)

    for edge in reversed(EE[c]):
        if edge[1]<r:
            if F[c][edge[1]]==F[r][edge[1]]: # original E[r][edge[1]] is empty
                E[r][edge[1]]=0
                EE[r]=[e for e in EE[r] if e[1]!=edge[1]]
                F[r][edge[1]]=None
                L[r][edge[1]]=None
            else: # original E[r][edge[1]] is not empty
                l=stack[0][-1] # the original last value of E[r][edge[1]] is on top of the stack
                E[r][edge[1]]=E[r][edge[1]][:E[r][edge[1]].index(l)+1]
                L[r][edge[1]]=l
                stack[0].pop()

    if verbose:
        print('New E:',E)
        print('New F:', F)
        print('New L:', L)
        print('New EE:',EE)
        print('New stack:', stack)

    return E, F, L, EE, stack


def PW_search(G, relabel_viz=False,verbose=False):
    """ Searches for every spanning tree of an undirected graph G
    with the Pawel Winter algorithm.

    Parameters:
        G(2d_array): adjacency matrix of an undirected graph G.
        relabel_viz(bool): Show relabeling of G.

    Returns:
        Trees(3D_array): Contains every spanning tree adjacency
                         matrix of the undirected graph G."""

    trees=[]
    E, F, L, EE, relabeling_map=initialization(G,relabel_viz=relabel_viz,verbose=verbose)
    k=0
    c=len(G)-k-1
    stack=[[],[]]
    end=False
    no_branch=True
    g = nx.DiGraph()
    g_index=0

    while not end:
        if c!=1: # if the algo does not find itself in a leaf, it contracts until it reaches a leave
            if no_branch==True:
                # if the algo is not starting a new branch of the computational flow tree,
                # r is just the biggest node index found <c
                unprocessed_edges = [edge for edge in EE[c] if edge[1] < c]
                r = max(unprocessed_edges, key=lambda x: x[1])[1]
                stack[1].append(r)
            else:
                # if the algo is starting a new branch of the computational flow tree,
                # r is defined to be the biggest node index found < the previous r
                # (done while scanning for branches)
                stack[1].append(r)
            no_branch=True # after starting a new branch the algo proceeds normally, so no_branch=True
            E, F, L, EE, stack = contract(E, F, L, EE, c, r, stack, verbose=False)
            k+=1
            c=len(G)-k-1

        else:

            # after reaching a leaf the algo outputs the trees of the corresponding branch
            temp = []
            for i,j in enumerate(stack[1]):
                temp.append(E[len(G)-1-i][j])

            temp.append(E[1][0])
            trees=trees+list(itertools.product(*temp)) # output the trees of the corresponding branch via cartesian product
            # backtracking to see if there are more branches of the computational flow tree to calculate
            while no_branch:
                k-=1
                c=len(G)-k-1
                r=stack[1][-1]
                stack[1].pop()
                E, F, L, EE, stack=restore(E, F, L, EE, c, r, stack, verbose=False)
                unprocessed_edges=[edge for edge in EE[c] if edge[1]<r]
                if unprocessed_edges: # if there is a branch to calculate, define the r to start the new branch
                    r=max(unprocessed_edges, key=lambda x: x[1])[1]
                    no_branch=False
                if not unprocessed_edges and c==len(G)-1: # if there are no more branches, end the algorithm
                    no_branch=False
                    end=True

    Trees=[]
    for tree in trees:
        e=copy.deepcopy(E)
        for node in range(len(E)):
            for node_ in range(len(E)):
                if e[node][node_]!=0:
                    if e[node][node_][0] in tree:
                        e[node][node_]=1
                    else:
                        e[node][node_]=0
        relabel_e=[]
        for label in relabeling_map:
            new_line=[]
            for label_ in relabeling_map:
                new_line.append(e[label][label_])
            relabel_e.append(new_line)
        Trees.append(relabel_e)

    return Trees

