import networkx as nx
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import numpy as np
import random
import json
import os
import pickle
import copy
from scipy.spatial.transform import Rotation as R
from mpmath import mp
from scipy import stats
from collections import deque
from pygsp import graphs
import time
#import imageio



mp.dps = 50

poly_dic={0:'Tetrahedron',1:'Cube',2:'Octahedron',3:'Dodecahedron',4:'Icosahedron'}

def adapted_dfs(faces_mat,node,ref,T):

    """ Depth-first search recursive function adapted to not visit
        a certain referenced node.

        Parameters:
            faces_mat(2D_array): adjancency matrix.
            node(int): current node being visited.
            ref(int): reference node.
            T(2D_array): List that tracks the visited nodes.
        Returns:
            T(2D_array): contains the nodes discovered by the Depth-first search.
        """

    for connection in range(len(faces_mat[node])):
        if faces_mat[node][connection]==1 and connection!=ref and connection not in T:
            T.append(connection)
            adapted_dfs(faces_mat,connection,ref,T)
    return T
def adapted_bfs(face_mat,node,ref):
    num_nodes = len(face_mat)
    ranks = []  # This will store lists of nodes grouped by rank
    visited = [False] * num_nodes  # To keep track of visited nodes
    queue = deque()

    # Start with the given node
    queue.append(node)
    visited[node] = True
    ranks.append([node])  # Rank 0 contains only the starting node

    # Perform BFS
    while queue:
        current_rank_nodes = []  # Nodes at the current rank
        for _ in range(len(queue)):  # Process all nodes at the current rank
            current_node = queue.popleft()

            # Explore neighbors
            for neighbor in range(num_nodes):
                if face_mat[current_node][neighbor] == 1 and not visited[neighbor] and neighbor!=ref:  # If neighbor is connected and unvisited
                    visited[neighbor] = True
                    current_rank_nodes.append(neighbor)
                    queue.append(neighbor)

        if current_rank_nodes:  # If there are nodes at the current rank
            ranks.append(current_rank_nodes)

    return ranks
def branch_search(hinge, faces_mat, faces):

    """ In the context of tree graphs that represent kirigami nets.
        Given a specific hinge of the net it searches for the faces
        that are in either side of the hinge and the vertices
        that are rotated if the hinge is folded. It chooses the smaller
        set of vertices to be rotated.

        Parameters:
            hinge(1D_array): contains the indices of the vertices that make up the hinge.
            faces_mat(2D_array): adjacency matrix of the face graph of the net.
            faces(2D_array): contains the indices of the vertices that make up the faces.
        Returns:
            vertices(2D_array): contains the vertices that are rotated if the hinge (identified
                                by the index) is folded. hinge 0 rotates vertices[0].
            branches(2D_array): contains the branches (list of face indexes) that are in each
                                side of the hinge. branches[0] is one side and branches[1] is the other.
        """

    T=[hinge[2]]
    branch_1=adapted_dfs(faces_mat,hinge[2],hinge[3],T)
    T=[hinge[3]]
    branch_2=adapted_dfs(faces_mat, hinge[3], hinge[2],T)

    if len(branch_1)<=len(branch_2):
        branch=branch_1
        ranks=adapted_bfs(faces_mat,hinge[2],hinge[3])
        f=hinge[2]
    if len(branch_2)<len(branch_1):
        branch = branch_2
        ranks=adapted_bfs(faces_mat,hinge[3],hinge[2])
        f=hinge[3]

    vertices=[]
    for face in branch:
        vertices=vertices+faces[face]

    vertices=list(set(vertices))
    vertices.remove(hinge[0])
    vertices.remove(hinge[1])
    #branch_1.remove(hinge[2])
    #branch_2.remove(hinge[3])

    vertices = list(set(vertices))
    branches=[branch_1,branch_2]

    return vertices, ranks, f
def graph_mean_curvature(adj_matrix, coords):
    G = graphs.Graph(adj_matrix)
    G.set_coordinates(coords)

    # Compute curvature approximation
    L = G.L  # Graph Laplacian
    curv=0
    for i in range(G.N):
        if i==0:
            # H ≈ ||L x_i|| / 2 (discrete approximation)
            curv = 0.5 * np.linalg.norm(L[i] @ coords)

    return curv
def rotate_point(ax1, ax2, angle, point,tol=1e-6):

    axis= ((ax2-ax1)/np.linalg.norm(ax2-ax1))
    r = R.from_rotvec(angle*axis)
    new_point = r.apply(point-ax1)+ax1
    for coord in range(3):
        if np.isclose(new_point[coord],0,atol=tol):
            new_point[coord]=0
    return new_point
def mp_rotate(ax1, ax2, theta, point):
    # Set precision
    mp.dps = 50  # 50 decimal places

    # High-precision rotation vector
    axis = (1 / np.linalg.norm(ax2 - ax1)) * (ax2 - ax1)

    # Rodrigues' rotation formula
    cos_theta = mp.cos(theta)
    sin_theta = mp.sin(theta)
    rotation_matrix = np.array([
        [cos_theta + axis[0]**2 * (1 - cos_theta), axis[0] * axis[1] * (1 - cos_theta) - axis[2] * sin_theta, axis[0] * axis[2] * (1 - cos_theta) + axis[1] * sin_theta],
        [axis[1] * axis[0] * (1 - cos_theta) + axis[2] * sin_theta, cos_theta + axis[1]**2 * (1 - cos_theta), axis[1] * axis[2] * (1 - cos_theta) - axis[0] * sin_theta],
        [axis[2] * axis[0] * (1 - cos_theta) - axis[1] * sin_theta, axis[2] * axis[1] * (1 - cos_theta) + axis[0] * sin_theta, cos_theta + axis[2]**2 * (1 - cos_theta)]
    ])

    # Apply rotation
    rotated_point = np.dot(rotation_matrix, point)
    rotated_point = np.array(rotated_point, dtype=np.float64)
    return rotated_point
def fold(hinge, hinge_ind, angle, vertices_coordinates, vertices_sets,tol=1e-6,adapt_direction=False):

    ax1=np.array(vertices_coordinates[hinge[0]])
    ax2=np.array(vertices_coordinates[hinge[1]])
    if adapt_direction:
        coords=vertices_coordinates.copy()
        for vertex in vertices_sets[hinge_ind]:
            coords[vertex] = rotate_point(ax1, ax2, angle, coords[vertex], tol=tol)
    else:
        for vertex in vertices_sets[hinge_ind]:
            vertices_coordinates[vertex] = rotate_point(ax1, ax2, angle, vertices_coordinates[vertex], tol=tol)

    return vertices_coordinates
def center_of_mass(vertices_coordinates, faces):

    center_of_mass=np.array([0.0,0.0,0.0])
    N=len(faces)
    for face in faces:
        face_center=np.array([0.0,0.0,0.0])
        n=len(face)
        for vertex in face:
            face_center+=(1/n)*vertices_coordinates[vertex]
        center_of_mass+=(1/N)*face_center
    return center_of_mass
def load_net(poly_dic,poly_n,net_n,verbose=False,tol=1e-6,new_format=False,return_links=False,norm_tol=1e-2):

    if new_format:
        path=f'unfolded_data/{poly_n}/{net_n}'
        with open(path) as f:
            data=json.load(f)

        vertices_coordinates=data['Vertices']
        vertices_adj_mat=data['Vertices_mat']
        faces=data['Faces']
        faces_mat=data['Faces_mat']

        v_adj_mat = np.zeros((len(vertices_coordinates), len(vertices_coordinates)))
        for edge in vertices_adj_mat:
            v_adj_mat[edge[0]][edge[1]] = 1
            v_adj_mat[edge[1]][edge[0]] = 1

        vertices_coordinates = np.array(vertices_coordinates)
        f_mat = np.zeros((len(faces), len(faces)))
        for connection in faces_mat:
            f_mat[connection[0]][connection[1]] = 1
            f_mat[connection[1]][connection[0]] = 1

    else:
        octahedron_path = os.path.join(f'0{poly_n}_{poly_dic[poly_n]}',f'{poly_dic[poly_n]}Net{net_n}.json')
        with open(octahedron_path) as f:
            data=json.load(f)

        vertices_coordinates=data['Vertices']
        vertices_adj_mat=data['VertexGraph']['AdjMat']['matrix']
        faces=data['Faces']
        faces_mat=data['FaceGraph']['AdjMat']['matrix']
        for i in vertices_coordinates:
            i.append(0)

        v_adj_mat = np.zeros((len(vertices_coordinates), len(vertices_coordinates)))
        for edge in vertices_adj_mat:
            v_adj_mat[edge[0]][edge[1]] = 1

        vertices_coordinates = np.array(vertices_coordinates)
        f_mat = np.zeros((len(faces), len(faces)))
        for connection in faces_mat:
            f_mat[connection[0]][connection[1]] = 1

    if verbose:
        print('vertices_coordinates:',vertices_coordinates)
        print('vertices_adj_mat:',vertices_adj_mat)
        print('faces:',faces)
        print('faces_mat:',f_mat)

    vertices_sets=[]
    face_branches=[]
    faces_sides=[]
    hinges = []
    fs=[]
    for face in range(len(faces)):
        face_sides=[]
        ############# Faces sides calculation #########################
        for vertex in range(len(faces[face])):
            for vertex_ in range(vertex,len(faces[face])):
                if v_adj_mat[faces[face][vertex]][faces[face][vertex_]]==1:
                    face_sides.append([faces[face][vertex], faces[face][vertex_]])
        faces_sides.append(face_sides)

        ############# Hinges, Edges and Branches calculation #################
        count=0
        temp_hinges=[]
        for face_ in range(face, len(faces)):
            common_elements = list(set(faces[face]) & set(faces[face_]))
            if len(common_elements)==2:
                hinge=common_elements+[face,face_]
                hinges.append(hinge)
                temp_hinges.append(hinge)
                vertex_set, branches, f=branch_search(hinge,f_mat,faces)
                fs.append(f)
                vertices_sets.append(vertex_set)
                face_branches.append(branches)
                count+=1

    edges=[]
    for face in range(len(faces_sides)):
        hinges_sets = [set(hinge[:2]) for hinge in hinges]
        for side in faces_sides[face]:
            if set(side) not in hinges_sets:
                side.append(face)
                edges.append(side)

    ################################################################

    edge_norm=np.linalg.norm(vertices_coordinates[hinges[0][0]]-vertices_coordinates[hinges[0][1]])
    vertices_coordinates=np.array(vertices_coordinates)

    #clean vertices_coordinates to avoid rounding errors
    for vertex in range(len(vertices_coordinates)):
        for coord in range(3):
            if np.isclose(vertices_coordinates[vertex][coord],0,atol=tol):
                vertices_coordinates[vertex][coord]=0
    first=True
    for ind in range(len(hinges)):
        p1=hinges[ind][0]
        p2=hinges[ind][1]
        ax=vertices_coordinates[p2]-vertices_coordinates[p1]
        f=fs[ind]
        center=center_of_mass(vertices_coordinates,[faces[f]])
        hinge_center=(vertices_coordinates[p2]+vertices_coordinates[p1])/2
        C=center-hinge_center
        norm=np.cross(ax,C)
        norm=norm/np.linalg.norm(norm)
        if first:
            first=False
            ref_norm=norm
        else:
            dot_prod=np.dot(ref_norm,norm)
            if np.isclose(dot_prod,-1,atol=norm_tol):
                hinges[ind][0],hinges[ind][1]=hinges[ind][1],hinges[ind][0]

    if return_links:
        return vertices_coordinates, v_adj_mat, f_mat, faces, faces_sides, hinges, edges, vertices_sets, face_branches, edge_norm,vertices_adj_mat

    return vertices_coordinates, v_adj_mat, f_mat, faces, faces_sides, hinges, edges, vertices_sets, face_branches, edge_norm
def triangulate_face(face):
    """Triangulates a polygonal face into triangles."""
    triangles = []
    for i in range(1, len(face) - 1):
        triangles.append([face[0], face[i], face[i + 1]])
    return triangles
def graph_viz(vertices_coordinates,
              vertices_adj_mat,
              specific_faces=None,
              colored_faces=None,
              reference_planes=True,
              center_of_mass=[],
              vertice_labels=False,
              face_labels=False,
              save=None,
              gif=None,
              planes=None,
              show=None):

    G = nx.Graph()
    if specific_faces is None:
        for i, coord in enumerate(vertices_coordinates):
            G.add_node(i, pos=coord)
        for vertex in range(len(vertices_adj_mat)):
            for vertex_ in range(vertex, len(vertices_adj_mat)):
                if vertices_adj_mat[vertex][vertex_] == 1:
                    G.add_edge(int(vertex), int(vertex_))
    else:
        for face in specific_faces:
            for vertex in face:
                G.add_node(vertex, pos=vertices_coordinates[vertex])
            for vertex in face:
                for vertex_ in face:
                    if vertices_adj_mat[vertex][vertex_] == 1:
                        G.add_edge(int(vertex), int(vertex_))

    pos = nx.get_node_attributes(G, 'pos')

    x_nodes = [pos[i][0] for i in G.nodes()]
    y_nodes = [pos[i][1] for i in G.nodes()]
    z_nodes = [pos[i][2] for i in G.nodes()]

    edge_x = []
    edge_y = []
    edge_z = []
    for edge in G.edges():
        x0, y0, z0 = pos[edge[0]]
        x1, y1, z1 = pos[edge[1]]
        edge_x += [x0, x1, None]
        edge_y += [y0, y1, None]
        edge_z += [z0, z1, None]

    fig = go.Figure()
    fig.add_trace(go.Scatter3d(x=edge_x, y=edge_y, z=edge_z, mode='lines', line=dict(color='blue', width=2)))
    fig.add_trace(go.Scatter3d(x=x_nodes, y=y_nodes, z=z_nodes, mode='markers', marker=dict(size=5, color='red')))

    # Add colored areas if specified
    if colored_faces:
        face_labels_x = []
        face_labels_y = []
        face_labels_z = []
        face_text = []

        for face_idx, face in enumerate(colored_faces):
            # Compute the centroid of the face
            x_coords = [vertices_coordinates[v][0] for v in face]
            y_coords = [vertices_coordinates[v][1] for v in face]
            z_coords = [vertices_coordinates[v][2] for v in face]

            centroid_x = sum(x_coords) / len(x_coords)
            centroid_y = sum(y_coords) / len(y_coords)
            centroid_z = sum(z_coords) / len(z_coords)

            # Store the centroid and label
            face_labels_x.append(centroid_x)
            face_labels_y.append(centroid_y)
            face_labels_z.append(centroid_z)
            if face_labels:
                face_text.append(f"{face_idx}")

        # Add the face labels as a Scatter3d trace
        fig.add_trace(go.Scatter3d(
            x=face_labels_x,
            y=face_labels_y,
            z=face_labels_z,
            mode='text',
            text=face_text,
            textfont=dict(color='black', size=12),
            showlegend=False
        ))

        for face in colored_faces:
            # Triangulate the face into multiple triangles
            triangles = triangulate_face(face)

            # Flatten vertex coordinates for all triangles
            x_face = []
            y_face = []
            z_face = []
            index_map = {}  # Maps vertex index to its position in x_face, y_face, z_face
            counter = 0

            for tri in triangles:
                for vertex in tri:
                    if vertex not in index_map:
                        index_map[vertex] = counter
                        counter += 1
                        x_face.append(vertices_coordinates[vertex][0])
                        y_face.append(vertices_coordinates[vertex][1])
                        z_face.append(vertices_coordinates[vertex][2])

            # Create indices for the Mesh3d
            i, j, k = zip(*[
                (index_map[tri[0]], index_map[tri[1]], index_map[tri[2]]) for tri in triangles
            ])

            # Add the Mesh3d trace
            fig.add_trace(go.Mesh3d(
                x=x_face,
                y=y_face,
                z=z_face,
                i=i,
                j=j,
                k=k,
                opacity=0.9,
                color='lightblue'
            ))

    # Calculate the unified center and maximum range
    x_min, x_max = min(x_nodes), max(x_nodes)
    y_min, y_max = min(y_nodes), max(y_nodes)
    z_min, z_max = min(z_nodes), max(z_nodes)

    center_x = (x_min + x_max) / 2
    center_y = (y_min + y_max) / 2
    center_z = (z_min + z_max) / 2

    max_range = max(x_max - x_min, y_max - y_min, z_max - z_min) / 2

    # Define consistent ranges
    x_range = [center_x - max_range, center_x + max_range]
    y_range = [center_y - max_range, center_y + max_range]
    z_range = [center_z - max_range, center_z + max_range]

    # Lock the aspect ratio and update the layout
    fig.update_layout(
        scene=dict(
            aspectmode='cube',  # Uniform scaling
            xaxis=dict(range=x_range),
            yaxis=dict(range=y_range),
            zaxis=dict(range=z_range),
        )
    )

    if not reference_planes:
        fig.update_layout(
            scene=dict(
                xaxis=dict(visible=False),  # Hide the X-axis
                yaxis=dict(visible=False),  # Hide the Y-axis
                zaxis=dict(visible=False),  # Hide the Z-axis
                bgcolor='rgba(0,0,0,0)'  # Transparent background
            )
        )

    if len(center_of_mass)!=0:
        for center in center_of_mass:
            fig.add_trace(go.Scatter3d(
                x=[center[0]],
                y=[center[1]],
                z=[center[2]],
                mode='markers',
                marker=dict(size=8, color='purple'),
                name='Center of Mass'
            ))

    if vertice_labels:

        vertex_labels_x = []
        vertex_labels_y = []
        vertex_labels_z = []
        vertex_labels_text = []

        for node, coord in pos.items():
            vertex_labels_x.append(coord[0])
            vertex_labels_y.append(coord[1])
            vertex_labels_z.append(coord[2])
            vertex_labels_text.append(str(node))  # Use node index as label

        fig.add_trace(go.Scatter3d(
            x=vertex_labels_x,
            y=vertex_labels_y,
            z=vertex_labels_z,
            mode='text',
            text=vertex_labels_text,
            textfont=dict(color='black', size=12),
            showlegend=False
        ))
    if save!=None:
        path=os.path.join('plots',f'{save}.html')
        fig.write_html(path)

    if gif!=None:
        frames = []
        for angle in range(0, 360, 2):
            frames.append(go.Frame(layout=dict(scene_camera=dict(
                eye=dict(x=2.1 * np.cos(np.radians(angle)), y=2.1 * np.sin(np.radians(angle)), z=0.5)))))

        fig.frames = frames
        fig.update_layout(
            updatemenus=[dict(
                type="buttons",
                buttons=[
                    dict(label="Play",
                         method="animate",
                         args=[None, {"frame": {"duration": 50, "redraw": True}, "fromcurrent": True}]),
                    dict(label="Pause",
                         method="animate",
                         args=[[None], {"frame": {"duration": 0, "redraw": True}, "mode": "immediate"}]),
                ],
                showactive=False,
                x=0.1,
                y=0,
            )]
        )
        gif_path=os.path.join('plots',f'{gif}_gif.html')
        fig.write_html(gif_path)

    if planes is not None:
        for plane in planes:
            a = plane.get('a', 0)
            b = plane.get('b', 0)
            c = plane.get('c', 0)
            d = plane.get('d', 0)
            color = plane.get('color', 'rgba(255,0,0,0.3)')  # Default to semi-transparent red

            # Skip invalid planes
            if a == 0 and b == 0 and c == 0:
                continue  # Not a valid plane equation

            coeffs = np.array([a, b, c], dtype=float)
            max_idx = np.argmax(np.abs(coeffs))

            try:
                if max_idx == 2:  # Solve for z
                    x_vals = np.linspace(x_range[0], x_range[1], 20)
                    y_vals = np.linspace(y_range[0], y_range[1], 20)
                    X, Y = np.meshgrid(x_vals, y_vals)
                    Z = (d - a * X - b * Y) / c
                elif max_idx == 1:  # Solve for y
                    x_vals = np.linspace(x_range[0], x_range[1], 20)
                    z_vals = np.linspace(z_range[0], z_range[1], 20)
                    X, Z = np.meshgrid(x_vals, z_vals)
                    Y = (d - a * X - c * Z) / b
                else:  # Solve for x
                    y_vals = np.linspace(y_range[0], y_range[1], 20)
                    z_vals = np.linspace(z_range[0], z_range[1], 20)
                    Y, Z = np.meshgrid(y_vals, z_vals)
                    X = (d - b * Y - c * Z) / a

                # Create the surface trace
                surface_color = np.zeros_like(X)
                fig.add_trace(go.Surface(
                    x=X,
                    y=Y,
                    z=Z,
                    surfacecolor=surface_color,
                    colorscale=[[0, color], [1, color]],
                    showscale=False,
                    opacity=0.5,
                    name=f'Plane {a}x + {b}y + {c}z = {d}'
                ))
            except ZeroDivisionError:
                print(f"Could not plot plane {a}x + {b}y + {c}z = {d} due to division by zero.")
                continue

    if show!=None:
        fig.show()


def combined_graph_viz_grid(graphs_data,
                            reference_planes=True,
                            vertice_labels=False,
                            face_labels=False,
                            save=None,
                            gif=None,
                            show=None,
                            cols=2,
                            main_title="Multiple Graph Visualization",
                            subplot_titles=None,
                            edge_color='blue',
                            vertex_color='red',
                            face_color='lightblue',
                            center_color='purple',
                            vertex_label_color='black',
                            face_label_color='black',
                            edge_width=2,
                            vertex_size=5,
                            compact=True,
                            subplot_width=350,
                            subplot_height=350,
                            title_padding=1):
    """
    Combine multiple graphs into a grid of 3D visualizations.

    Args:
        graphs_data: List of dictionaries, each containing graph data
        cols: Number of columns in the grid
        main_title: Overall title for the entire figure
        subplot_titles: List of titles for each subplot. If None, uses "Graph 1", "Graph 2", etc.
        edge_color: Color for all edges in all subplots
        vertex_color: Color for all vertices in all subplots
        face_color: Color for all faces in all subplots
        center_color: Color for center of mass markers
        vertex_label_color: Color for vertex labels
        face_label_color: Color for face labels
        edge_width: Width of all edges
        vertex_size: Size of all vertices
        compact: If True, uses compact layout with smaller spacing
        subplot_width: Width of each individual subplot
        subplot_height: Height of each individual subplot
        title_padding: Padding between main title and subplots (in pixels)
        Other parameters same as graph_viz function
    """
    n_graphs = len(graphs_data)
    rows = (n_graphs + cols - 1) // cols  # Calculate rows needed

    # Handle subplot titles
    if subplot_titles is None:
        # Default titles: "Graph 1", "Graph 2", etc.
        subplot_titles = [f'Graph {i + 1}' for i in range(n_graphs)]
    elif len(subplot_titles) != n_graphs:
        print(f"Warning: Expected {n_graphs} subplot titles, got {len(subplot_titles)}. Using default titles.")
        subplot_titles = [f'Graph {i + 1}' for i in range(n_graphs)]

    # Adjust spacing based on compact mode
    if compact:
        vertical_spacing = 0.005  # Even more compact
        horizontal_spacing = 0.005
        margin_left = 10
        margin_right = 10
        margin_top = 40 + title_padding  # Add title padding to top margin
        margin_bottom = 10
    else:
        vertical_spacing = 0.01
        horizontal_spacing = 0.01
        margin_left = 20
        margin_right = 20
        margin_top = 60 + title_padding  # Add title padding to top margin
        margin_bottom = 20

    # Create subplot grid with compact spacing
    fig = make_subplots(
        rows=rows,
        cols=cols,
        specs=[[{'type': 'scene'} for _ in range(cols)] for _ in range(rows)],
        subplot_titles=subplot_titles,
        vertical_spacing=vertical_spacing,
        horizontal_spacing=horizontal_spacing
    )

    for graph_idx, graph_data in enumerate(graphs_data):
        # Calculate grid position
        row = graph_idx // cols + 1
        col = graph_idx % cols + 1

        vertices_coordinates = graph_data['vertices_coordinates']
        vertices_adj_mat = graph_data['vertices_adj_mat']
        specific_faces = graph_data.get('specific_faces', None)
        colored_faces = graph_data.get('colored_faces', None)
        center_of_mass = graph_data.get('center_of_mass', [])

        # Create graph
        G = nx.Graph()
        if specific_faces is None:
            for i, coord in enumerate(vertices_coordinates):
                G.add_node(i, pos=coord)
            for vertex in range(len(vertices_adj_mat)):
                for vertex_ in range(vertex, len(vertices_adj_mat)):
                    if vertices_adj_mat[vertex][vertex_] == 1:
                        G.add_edge(int(vertex), int(vertex_))
        else:
            for face in specific_faces:
                for vertex in face:
                    G.add_node(vertex, pos=vertices_coordinates[vertex])
                for vertex in face:
                    for vertex_ in face:
                        if vertices_adj_mat[vertex][vertex_] == 1:
                            G.add_edge(int(vertex), int(vertex_))

        pos = nx.get_node_attributes(G, 'pos')

        # Extract node positions
        x_nodes = [pos[i][0] for i in G.nodes()]
        y_nodes = [pos[i][1] for i in G.nodes()]
        z_nodes = [pos[i][2] for i in G.nodes()]

        # Create edges
        edge_x = []
        edge_y = []
        edge_z = []
        for edge in G.edges():
            x0, y0, z0 = pos[edge[0]]
            x1, y1, z1 = pos[edge[1]]
            edge_x += [x0, x1, None]
            edge_y += [y0, y1, None]
            edge_z += [z0, z1, None]

        # Add edges trace to subplot with consistent color and width
        fig.add_trace(go.Scatter3d(
            x=edge_x, y=edge_y, z=edge_z,
            mode='lines',
            line=dict(color=edge_color, width=edge_width),
            name=f'Graph {graph_idx + 1} Edges',
            showlegend=False
        ), row=row, col=col)

        # Add nodes trace to subplot with consistent color and size
        fig.add_trace(go.Scatter3d(
            x=x_nodes, y=y_nodes, z=z_nodes,
            mode='markers',
            marker=dict(size=vertex_size, color=vertex_color),
            name=f'Graph {graph_idx + 1} Nodes',
            showlegend=False
        ), row=row, col=col)

        # Add colored faces if specified
        if colored_faces:
            face_labels_x = []
            face_labels_y = []
            face_labels_z = []
            face_text = []

            for face_idx, face in enumerate(colored_faces):
                x_coords = [vertices_coordinates[v][0] for v in face]
                y_coords = [vertices_coordinates[v][1] for v in face]
                z_coords = [vertices_coordinates[v][2] for v in face]

                centroid_x = sum(x_coords) / len(x_coords)
                centroid_y = sum(y_coords) / len(y_coords)
                centroid_z = sum(z_coords) / len(z_coords)

                face_labels_x.append(centroid_x)
                face_labels_y.append(centroid_y)
                face_labels_z.append(centroid_z)
                if face_labels:
                    face_text.append(f"{face_idx}")

            # Add face labels
            if face_labels:
                fig.add_trace(go.Scatter3d(
                    x=face_labels_x,
                    y=face_labels_y,
                    z=face_labels_z,
                    mode='text',
                    text=face_text,
                    textfont=dict(color=face_label_color, size=10),
                    showlegend=False,
                    name=f'Graph {graph_idx + 1} Face Labels'
                ), row=row, col=col)

            # Add colored faces with consistent color
            for face in colored_faces:
                triangles = triangulate_face(face)

                x_face = []
                y_face = []
                z_face = []
                index_map = {}
                counter = 0

                for tri in triangles:
                    for vertex in tri:
                        if vertex not in index_map:
                            index_map[vertex] = counter
                            counter += 1
                            x_face.append(vertices_coordinates[vertex][0])
                            y_face.append(vertices_coordinates[vertex][1])
                            z_face.append(vertices_coordinates[vertex][2])

                i, j, k = zip(*[
                    (index_map[tri[0]], index_map[tri[1]], index_map[tri[2]]) for tri in triangles
                ])

                fig.add_trace(go.Mesh3d(
                    x=x_face,
                    y=y_face,
                    z=z_face,
                    i=i,
                    j=j,
                    k=k,
                    opacity=0.7,
                    color=face_color,
                    name=f'Graph {graph_idx + 1} Faces',
                    showlegend=False
                ), row=row, col=col)

        # Add center of mass if specified
        if center_of_mass:
            for center_idx, center in enumerate(center_of_mass):
                fig.add_trace(go.Scatter3d(
                    x=[center[0]],
                    y=[center[1]],
                    z=[center[2]],
                    mode='markers',
                    marker=dict(size=10, color=center_color, symbol='diamond'),
                    name=f'Graph {graph_idx + 1} Center {center_idx + 1}',
                    showlegend=False
                ), row=row, col=col)

        # Add vertex labels if specified
        if vertice_labels:
            vertex_labels_x = []
            vertex_labels_y = []
            vertex_labels_z = []
            vertex_labels_text = []

            for node, coord in pos.items():
                vertex_labels_x.append(coord[0])
                vertex_labels_y.append(coord[1])
                vertex_labels_z.append(coord[2])
                vertex_labels_text.append(f"{node}")

            fig.add_trace(go.Scatter3d(
                x=vertex_labels_x,
                y=vertex_labels_y,
                z=vertex_labels_z,
                mode='text',
                text=vertex_labels_text,
                textfont=dict(color=vertex_label_color, size=10),
                showlegend=False
            ), row=row, col=col)

    # After adding all traces, set the aspect ratio for each subplot
    for graph_idx in range(n_graphs):
        row = graph_idx // cols + 1
        col = graph_idx % cols + 1

        # Get the correct scene name - Plotly names them scene, scene2, scene3, etc.
        if graph_idx == 0:
            scene_name = 'scene'
        else:
            scene_name = f'scene{graph_idx + 1}'

        # Get the graph data for this subplot
        graph_data = graphs_data[graph_idx]
        vertices_coordinates = graph_data['vertices_coordinates']

        # Calculate the range for this specific graph
        x_coords = [coord[0] for coord in vertices_coordinates]
        y_coords = [coord[1] for coord in vertices_coordinates]
        z_coords = [coord[2] for coord in vertices_coordinates]

        if x_coords:  # Only if we have coordinates
            x_min, x_max = min(x_coords), max(x_coords)
            y_min, y_max = min(y_coords), max(y_coords)
            z_min, z_max = min(z_coords), max(z_coords)

            center_x = (x_min + x_max) / 2
            center_y = (y_min + y_max) / 2
            center_z = (z_min + z_max) / 2

            max_range = max(x_max - x_min, y_max - y_min, z_max - z_min) / 2
            padding = max_range * 0.1

            # Build scene configuration
            scene_config = {
                'aspectmode': 'cube',
                'xaxis': {
                    'range': [center_x - max_range - padding, center_x + max_range + padding],
                    'showgrid': reference_planes,
                    'visible': reference_planes
                },
                'yaxis': {
                    'range': [center_y - max_range - padding, center_y + max_range + padding],
                    'showgrid': reference_planes,
                    'visible': reference_planes
                },
                'zaxis': {
                    'range': [center_z - max_range - padding, center_z + max_range + padding],
                    'showgrid': reference_planes,
                    'visible': reference_planes
                },
                'bgcolor': 'rgba(0,0,0,0)' if not reference_planes else 'white'
            }

            # Update the specific scene
            fig.update_layout({scene_name: scene_config})

    # Calculate dynamic title position based on padding
    # The title_y position needs to account for the actual figure height
    total_height = subplot_height * rows
    title_position = 1.0 - (title_padding / total_height)  # Position from top

    # Update overall layout with compact sizing and title padding
    fig.update_layout(
        height=subplot_height * rows,  # Dynamic height based on subplot size
        width=subplot_width * cols,  # Dynamic width based on subplot size
        title_text=main_title,
        title_x=0.5,  # Center the title
        title_y=title_position,  # Dynamic position based on padding
        title_xanchor='center',
        title_yanchor='top',
        showlegend=False,
        margin=dict(l=margin_left, r=margin_right, t=margin_top, b=margin_bottom)
    )

    # Save and show options
    if save is not None:
        path = os.path.join('plots', f'{save}.html')
        fig.write_html(path)

    if gif is not None:
        print("GIF functionality not available for subplot grids")

    if show is not None:
        fig.show()

    return fig

def compare_configs(metric, configs, title='Fitness History',
                    error_bar_step=20, figsize=(8, 6), skip_gen=0, labels=None,
                    solo_run=False,x_label='Generation',y_label='Fitness',save=None):

    plt.figure(figsize=figsize)
    if solo_run:
        for config in range(len(configs)):
            plt.scatter(range(len(configs[config])),configs[config],label=labels[config])
        plt.title(title)
        plt.xlabel(x_label)
        plt.ylabel(y_label)
        plt.legend()
        plt.minorticks_on()
        plt.grid(which="minor", linestyle=":", linewidth=0.75)
        plt.grid()
        if save!=None:
            os.makedirs(f'plots', exist_ok=True)
            plt.savefig(os.path.join('plots', f'{save}.png'))
            return None
        else:
            plt.show()
            return None

    #for i, config in enumerate(configs):
    if metric == 'mean':
        y = np.mean(configs, axis=1)
        yerr = np.std(configs, ddof=1, axis=1) / np.sqrt(len(configs[0]))  #len(config[0])=n.trials

        if skip_gen > 0:
            y = y[skip_gen:]
            yerr = yerr[skip_gen:]

    elif metric == 'median':
        y = np.median(configs, axis=1)
        if skip_gen > 0:
            y = y[skip_gen:]
    else:
        raise ValueError('Invalid metric. Accepted are "mean" and "median".')

    x = range(len(y))

    # Plot the main line
    line, = plt.plot(x, y)
    color = line.get_color()

    # Adding error bars (mean only)
    if (error_bar_step > 0) & (metric != 'median'):
        # Plot error bars at intervals
        error_x = x[::error_bar_step]
        error_y = y[::error_bar_step]
        error_yerr = yerr[::error_bar_step]
        plt.errorbar(error_x, error_y, yerr=error_yerr, fmt='o', capsize=5, color=color)

    plt.title(title,fontsize=18)
    plt.xlabel(x_label,fontsize=16)
    plt.ylabel(f'{y_label}',fontsize=16)
    plt.legend()
    plt.minorticks_on()
    plt.grid(which="minor", linestyle=":", linewidth=0.75)
    plt.grid()
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    if save != None:
        os.makedirs(f'plots', exist_ok=True)
        plt.savefig(os.path.join('plots', f'{save}.png'))
        return None
    else:
        plt.show()
        return None

def points_plot(net_series):
    color_dic={0:'blue',1:'red',2:'purple',3:'green',4:'yellow',5:'orange',6:'pink',7:'black',8:'magenta',9:'teal',10:'brown'}
    fig = go.Figure()
    for series in range(len(net_series)):
        for coordinates in net_series[series]:
            fig.add_trace(go.Scatter3d(
                x=[point[0] for point in coordinates],
                y=[point[1] for point in coordinates],
                z=[point[2] for point in coordinates],
                mode='markers',
                marker=dict(size=8, color=color_dic[series])
            ))

    fig.show()
def array_division(array_1,array_2,tol=1e-6):

    ratios=[]
    for coord in range(len(array_1)):
        if (np.isclose(array_1[coord], 0, atol=tol) and ~np.isclose(array_2[coord], 0, atol=tol)):
            ratios.append(0)
        if (~np.isclose(array_1[coord], 0, atol=tol) and np.isclose(array_2[coord], 0, atol=tol)):
            ratios.append(1e30)
        if np.isclose(array_1[coord], 0, atol=tol) and np.isclose(array_2[coord], 0, atol=tol):
            continue
        if ~np.isclose(array_1[coord], 0, atol=tol) and ~np.isclose(array_2[coord], 0, atol=tol):
            ratio = array_1[coord] / array_2[coord]
            ratios.append(ratio)
    return ratios
def plane_coefs(points):

    p1=np.array(points[0])
    p2=np.array(points[1])
    p3=np.array(points[2])
    v1=p2-p1
    v2=p3-p1
    normal_vector=np.cross(v1, v2)
    a,b,c=normal_vector
    d=-np.dot(normal_vector, p1)

    return np.array([a, b, c, d])
def same_plane_intersection(face_1, face_2,faces_sides,vertices_coordinates,tol=1e-6):

    sides_1 = faces_sides[face_1]
    sides_2 = faces_sides[face_2]
    inter_bool = []
    n_edges=len(sides_1)
    for side_1 in sides_1:
        for side_2 in sides_2:

            p1=np.array(vertices_coordinates[side_1[0]])
            p2=np.array(vertices_coordinates[side_1[1]])
            q1=np.array(vertices_coordinates[side_2[0]])
            q2=np.array(vertices_coordinates[side_2[1]])

            vec1=p2-p1
            vec2=q2-q1
            theta=np.arccos((np.dot(vec1,vec2))/(np.linalg.norm(vec1)*np.linalg.norm(vec2)))

            #check if the segments are overlaped
            if (np.all(np.isclose(p1,q1,atol=tol)) and np.all(np.isclose(p2,q2,atol=tol))) or \
               (np.all(np.isclose(p1,q2,atol=tol)) and np.all(np.isclose(p2,q1,atol=tol))):
                inter_bool.append(1)
                break
            #check if the segments are parallel
            if np.isclose(theta,0,atol=tol) or np.isclose(theta,np.pi,atol=tol) or np.isnan(theta):
                inter_bool.append(0)
                #break

            #if they are not parallel or coincident then calculate intersection
            #Set up the system of equations p1+t * vec1 = q1+u * vec2 <=> vec1 * t-vec2 * u = q1-p1
            A=np.array([vec1, -vec2]).T  # Coefficient matrix
            B=q1-p1

            #Solve the system A*[t, u]=B
            try:
                #t,u=np.linalg.solve(A,B)
                t,u=mp.lu_solve(A, B)
                t=float(t)
                u=float(u)
                if (np.isclose(t,0,atol=tol) or t>0) and (np.isclose(t,1,atol=tol) or t<1) and\
                   (np.isclose(u,0,atol=tol) or u>0) and (np.isclose(u,1,atol=tol) or u<1):
                    if np.isclose(t,0,atol=tol) or np.isclose(t,1,atol=tol) or\
                       np.isclose(u,0,atol=tol) or np.isclose(u,1,atol=tol):
                        inter_bool.append(0)
                    else:
                        return True
                else:
                    inter_bool.append(0)

            except np.linalg.LinAlgError:
                print('SOMETHING WENT WRONG SAME PLANE. THEY SHOULD NOT BE PARALLEL')

    inter_bool=np.array(inter_bool)
    if np.count_nonzero(inter_bool==1)==n_edges:
        return True
    else:
        return False
def diff_plane_intersection(face_1, face_2, faces_sides, point, vec, vertices_coordinates,edge_norm,tol=1e-6):

    sides_1 = faces_sides[face_1]
    sides_2 = faces_sides[face_2]
    sides_1=np.array(sides_1)
    sides_2=np.array(sides_2)
    reduced_point=point[:2]
    reduced_vec=vec[:2]
    inter_points_1=[]
    inter_points_2=[]

    for side_1 in sides_1:

        p1=np.array(vertices_coordinates[side_1[0]])
        p2=np.array(vertices_coordinates[side_1[1]])
        edge=p2-p1

        reduced_p1 = p1[:2]
        reduced_p2 = p2[:2]
        reduced_edge = edge[:2]
        theta=np.arccos((np.dot(vec,edge))/(np.linalg.norm(vec)*np.linalg.norm(edge)))

        #check if the edge is parallel to the intersection line
        if np.isclose(theta,0,atol=tol) or np.isclose(theta,np.pi,atol=tol) or np.isnan(theta):
            continue

        #if it is not then solve the intersection
        # Set up the system of equations p1+t * vec1 = q1+u * vec2 <=> vec1 * t-vec2 * u = q1-p1
        A = np.array([reduced_edge, -reduced_vec]).T  # Coefficient matrix
        B = reduced_point-reduced_p1

        try:
            #t, u = np.linalg.solve(A, B)
            t,u=mp.lu_solve(A,B)
            t=float(t)
            u=float(u)
            if (np.isclose(t, 0, atol=tol) or t>0) and (np.isclose(t, 1, atol=tol) or t<1):
                inter_points_1.append(p1+(t*edge))

        except ZeroDivisionError:
            print('SOMETHING WENT WRONG DIFF PLANE. THEY SHOULD NOT BE PARALLEL')

    for side_2 in sides_2:

        p1=np.array(vertices_coordinates[side_2[0]])
        p2=np.array(vertices_coordinates[side_2[1]])
        edge=p2-p1

        reduced_p1=p1[:2]
        reduced_p2=p2[:2]
        reduced_edge=edge[:2]
        theta = np.arccos((np.dot(vec, edge)) / (np.linalg.norm(vec) * np.linalg.norm(edge)))

        # check if the edge is parallel to the intersection line
        if np.isclose(theta, 0, atol=tol) or np.isclose(theta,np.pi,atol=tol) or np.isnan(theta):
            continue

        # if it is not then solve the intersection
        # Set up the system of equations p1+t * vec1 = q1+u * vec2 <=> vec1 * t-vec2 * u = q1-p1
        A = np.array([reduced_edge, -reduced_vec]).T  # Coefficient matrix
        B = reduced_point - reduced_p1

        try:
            #t, u = np.linalg.solve(A, B)
            t, u = mp.lu_solve(A, B)
            t=float(t)
            u=float(u)

            if (np.isclose(t, 0, atol=tol) or t>0) and (np.isclose(t, 1, atol=tol) or t<1):
                inter_points_2.append(p1+(t*edge))

        except ZeroDivisionError:
            print('SOMETHING WENT WRONG DIFF PLANE. THEY SHOULD NOT BE PARALLEL')

    if len(inter_points_1)>2:
        removed=[]
        temp_inter_points=[]
        for array in range(len(inter_points_1)):
            if array not in removed:
                temp_inter_points.append(inter_points_1[array])
                for array_ in range(array,len(inter_points_1)):
                    if array_ not in removed:
                        if np.all(np.isclose(inter_points_1[array],inter_points_1[array_],atol=tol)):
                            removed.append(array_)
        inter_points_1=temp_inter_points.copy()

    if len(inter_points_2) > 2:
        removed = []
        temp_inter_points = []
        for array in range(len(inter_points_2)):
            if array not in removed:
                temp_inter_points.append(inter_points_2[array])
                for array_ in range(array, len(inter_points_2)):
                    if array_ not in removed:
                        if np.all(np.isclose(inter_points_2[array], inter_points_2[array_], atol=tol)):
                            removed.append(array_)
        inter_points_2 = temp_inter_points.copy()

    if len(inter_points_1)==0 or len(inter_points_2)==0 or \
       np.all(np.isclose(inter_points_1, inter_points_1[0], atol=tol)) or \
       np.all(np.isclose(inter_points_2, inter_points_2[0], atol=tol)):
        #print('empty inter')
        return False

    else:
        p1=inter_points_1[0]
        p2=inter_points_1[1]
        q1=inter_points_2[0]
        q2=inter_points_2[1]

        vec1=p2-p1
        vec2=q2-q1
        diff_vec_1=p1-q1
        diff_vec_2=p2-q1

        coef_1=array_division(diff_vec_1,vec2,tol=tol)[0]
        coef_2=array_division(diff_vec_2,vec2,tol=tol)[0]

        #when intersection segments are the same
        if (np.isclose(coef_1,0,atol=tol) and np.isclose(coef_2,1,atol=tol)) or \
           (np.isclose(coef_1, 1, atol=tol) and np.isclose(coef_2, 0, atol=tol)):
            norm=np.linalg.norm(vec1)

            if np.isclose(norm,edge_norm,atol=tol): #polygons connected by an edge
                #print('same edge')
                return False
            else: # overlap
                #print('not same edge')
                return True

        #check if the intersection segments are the continuation of one another
        if (np.isclose(coef_1,0,atol=tol) and (~np.isclose(coef_2,0,atol=tol) and coef_2<0)) or \
           (np.isclose(coef_2,0,atol=tol) and (~np.isclose(coef_1,0,atol=tol) and coef_1<0)) or \
           (np.isclose(coef_1,1,atol=tol) and (~np.isclose(coef_2,1,atol=tol) and coef_2>1)) or \
           (np.isclose(coef_2,1,atol=tol) and (~np.isclose(coef_1,1,atol=tol) and coef_1>1)):
            #print('continuation')
            return False

        if ((np.isclose(coef_1,0,atol=tol) or coef_1<0) and (np.isclose(coef_2,1,atol=tol) or coef_2>1)) or \
           ((np.isclose(coef_2,0,atol=tol) or coef_2<0) and (np.isclose(coef_1,1,atol=tol) or coef_1>1)):
            #print('inside')
            return True

        if ((np.isclose(coef_1,0,atol=tol) or coef_1>0) and (np.isclose(coef_1,1,atol=tol) or coef_1<1)) or \
           ((np.isclose(coef_2,0, atol=tol) or coef_2>0) and (np.isclose(coef_2, 1, atol=tol) or coef_2<1)):
            #print('intersection')
            return True

        if ((np.isclose(coef_1,0, atol=tol) or coef_1<0) and (np.isclose(coef_2,0, atol=tol) or coef_2<0)) or \
           ((np.isclose(coef_1,1, atol=tol) or coef_1>1) and (np.isclose(coef_2,1,atol=tol) or coef_2>1)):
            #print('no intersection')
            return False
def plane_intersect(plane_1,plane_2,tol=1e-6):

    a_vec,b_vec=np.array(plane_1[:3]),np.array(plane_2[:3])

    norm_vec=np.cross(a_vec, b_vec)

    if np.all(np.isclose(norm_vec,0,atol=tol)):
        return [None], [None]

    A=np.array([a_vec, b_vec, norm_vec])
    d=np.array([-plane_1[3], -plane_2[3], 0.]).reshape(3,1)

    #p_inter_np=np.linalg.solve(A, d).T
    p_inter=mp.lu_solve(A,d).T
    p_inter=np.array(p_inter, dtype=np.float64)

    return np.array(p_inter),norm_vec
    #return p_inter[0], norm_vec
def overlap_check(faces_1, faces_2, faces, faces_sides, vertices_coordinates,edge_norm,tol=1e-6):

    for face_1 in faces_1:
        for face_2 in faces_2:
            face_1_coords=np.array([vertices_coordinates[faces[face_1][i]] for i in range(len(faces[face_1]))])
            face_2_coords=np.array([vertices_coordinates[faces[face_2][i]] for i in range(len(faces[face_2]))])
            plane_coefs_1=plane_coefs(face_1_coords)
            plane_coefs_2=plane_coefs(face_2_coords)
            ratios=array_division(plane_coefs_1,plane_coefs_2,tol=tol)

            if np.all(np.isclose(ratios, ratios[0], atol=tol)): #same plane

                intersection_bool=same_plane_intersection(face_1, face_2,faces_sides,vertices_coordinates,tol=tol)
                if intersection_bool:
                    return True

            else: #not same plane
                point,vec=plane_intersect(plane_coefs_1, plane_coefs_2,tol=tol)
                if point[0]==None and vec[0]==None:
                    continue

                intersection_bool=diff_plane_intersection(face_1, face_2, faces_sides, point, vec, vertices_coordinates, edge_norm, tol=tol)
                if intersection_bool:
                    return True
    return False
def permutations(data):
    import itertools

    # Extract the first indices
    first_indices = [sublist[0] for sublist in data]

    # Generate all permutations of the first indices
    permutations = list(itertools.permutations(first_indices))

    # Reconstruct the sublists based on the permuted first indices
    all_permuted_lists = []
    for perm in permutations:
        permuted_list = [[index, next(sublist[1] for sublist in data if sublist[0] == index)] for index in perm]
        all_permuted_lists.append(permuted_list)

    return all_permuted_lists
def inertia_tensor(vertices_coordinates, faces,center_of_mass,round=4):

    inertia_tensor=np.zeros((3,3))
    face_centers=[]
    centered_coordinates=vertices_coordinates-center_of_mass
    for face in faces:
        face_center=np.array([0.0,0.0,0.0])
        n=len(face)
        for vertex in face:
            face_center+=(1/n)*centered_coordinates[vertex]
        face_centers.append(face_center)

    for i in range(len(inertia_tensor)):
        for j in range(i,len(inertia_tensor)):
            if i==j:
                for face_center in face_centers:
                    r_norm=(np.linalg.norm(face_center))**2
                    #print(r_norm)
                    inertia_tensor[i][j]+=r_norm-(face_center[i]*face_center[j])
            else:
                for face_center in face_centers:
                    inertia_tensor[i][j] += -face_center[i]*face_center[j]
                    inertia_tensor[j][i] += -face_center[i]*face_center[j]

    return inertia_tensor.round(decimals=round)
def fit_plane_lstsq(points):

    x = points[:, 0]
    y = points[:, 1]
    z = points[:, 2]
    #Create the design matrix A: [x, y, 1]
    A = np.column_stack((x, y, np.ones_like(x)))
    #Solve the system A * [a, b, c]^T = z
    coefficients, residuals, rank, singular_vals = np.linalg.lstsq(A, z, rcond=None)
    a, b, c = coefficients

    return a, b, c
def fit_plane_svd(points):

    #Find the centroid (a point on the plane)
    centroid = points.mean(axis=0)
    #Center all points by subtracting the centroid
    centered_points = points - centroid
    #Perform Singular Value Decomposition (SVD) on the centered points
    #The last right singular vector (Vh[-1]) is the normal vector
    u, s, vh = np.linalg.svd(centered_points, full_matrices=False)
    normal = vh[2]  #This is the normal vector [a, b, c]

    return centroid, normal

def gamma(n_edges,n_hinges):

    gamma=abs(((0.2246*n_edges)-(0.1792*n_hinges)-0.5239)*(n_edges/n_hinges))
    return gamma

def radius_gyration(vertices_coordinates):

    center_of_mass=np.mean(vertices_coordinates, axis=0)
    radius=0
    N=len(vertices_coordinates)
    for coord in vertices_coordinates:
        dist=np.linalg.norm(center_of_mass-coord)
        radius=(1/N)*(dist**2)
    return np.sqrt(radius)

def face_connectivity(face_adj_mat,n_sides):

    N=len(face_adj_mat)
    track_con=[0 for _ in range(n_sides)]
    for face in face_adj_mat:
        con=0
        for face_ in face:
            if face_==1:
                con+=1
        track_con[con-1]+=1

    return track_con

def load_net_neves(folder_number,poly_n,net_n,verbose=False,tol=1e-6,return_links=False,norm_tol=1e-2):

    base_dir = "neves_data"
    folder_path = os.path.join(base_dir, str(folder_number))

    if not os.path.exists(folder_path):
        raise FileNotFoundError(f"Folder {folder_number} does not exist in {base_dir}")

    # Load each object
    with open(os.path.join(folder_path, "inter_matrix.pkl"), 'rb') as f:
        f_mat = pickle.load(f)

    with open(os.path.join(folder_path, "edges.pkl"), 'rb') as f:
        vertices_adj_mat = pickle.load(f)

    with open(os.path.join(folder_path, "faces.pkl"), 'rb') as f:
        faces = pickle.load(f)

    with open(os.path.join(folder_path, "new_vertices.pkl"), 'rb') as f:
        vertices_coordinates = pickle.load(f)

    v_adj_mat = np.zeros((len(vertices_coordinates), len(vertices_coordinates)))
    for edge in vertices_adj_mat:
        v_adj_mat[edge[0]][edge[1]] = 1
        v_adj_mat[edge[1]][edge[0]] = 1

    vertices_coordinates = np.array(vertices_coordinates)
    f_mat = [matrix.tolist()[0] for matrix in f_mat]
    # f_mat = np.zeros((len(faces), len(faces)))
    # for connection in faces_mat:
    #     f_mat[connection[0]][connection[1]] = 1
    #     f_mat[connection[1]][connection[0]] = 1

    if verbose:
        print('vertices_coordinates:',vertices_coordinates)
        print('vertices_adj_mat:',vertices_adj_mat)
        print('faces:',faces)
        print('faces_mat:',f_mat)

    ##########################################################
    octahedron_path = os.path.join(f'0{poly_n}_{poly_dic[poly_n]}', f'{poly_dic[poly_n]}Net{net_n}.json')
    with open(octahedron_path) as f:
        data = json.load(f)

    faces_mat = data['FaceGraph']['AdjMat']['matrix']
    f_mat_net = np.zeros((len(faces), len(faces)))
    for connection in faces_mat:
        f_mat_net[connection[0]][connection[1]] = 1

    vertices_sets=[]
    face_branches=[]
    faces_sides=[]
    hinges = []
    fs=[]
    for face in range(len(faces)):
        face_sides=[]
        ############# Faces sides calculation #########################
        for vertex in range(len(faces[face])):
            for vertex_ in range(vertex,len(faces[face])):
                if v_adj_mat[faces[face][vertex]][faces[face][vertex_]]==1:
                    face_sides.append([faces[face][vertex], faces[face][vertex_]])
        faces_sides.append(face_sides)

        ############# Hinges, Edges and Branches calculation #################
        count=0
        temp_hinges=[]
        for face_ in range(face, len(faces)):
            common_elements = list(set(faces[face]) & set(faces[face_]))
            if len(common_elements)==2:
                hinge=common_elements+[face,face_]
                hinges.append(hinge)
                temp_hinges.append(hinge)
                vertex_set, branches, f=branch_search(hinge,f_mat,faces)
                fs.append(f)
                vertices_sets.append(vertex_set)
                face_branches.append(branches)
                count+=1

    edges=[]
    for face in range(len(faces_sides)):
        hinges_sets = [set(hinge[:2]) for hinge in hinges]
        for side in faces_sides[face]:
            if set(side) not in hinges_sets:
                side.append(face)
                edges.append(side)

    ################################################################

    edge_norm=np.linalg.norm(vertices_coordinates[hinges[0][0]]-vertices_coordinates[hinges[0][1]])
    vertices_coordinates=np.array(vertices_coordinates)

    #clean vertices_coordinates to avoid rounding errors
    for vertex in range(len(vertices_coordinates)):
        for coord in range(3):
            if np.isclose(vertices_coordinates[vertex][coord],0,atol=tol):
                vertices_coordinates[vertex][coord]=0
    first=True
    for ind in range(len(hinges)):
        p1=hinges[ind][0]
        p2=hinges[ind][1]
        ax=vertices_coordinates[p2]-vertices_coordinates[p1]
        f=fs[ind]
        center=center_of_mass(vertices_coordinates,[faces[f]])
        hinge_center=(vertices_coordinates[p2]+vertices_coordinates[p1])/2
        C=center-hinge_center
        norm=np.cross(ax,C)
        norm=norm/np.linalg.norm(norm)
        if first:
            first=False
            ref_norm=norm
        else:
            dot_prod=np.dot(ref_norm,norm)
            if np.isclose(dot_prod,-1,atol=norm_tol):
                hinges[ind][0],hinges[ind][1]=hinges[ind][1],hinges[ind][0]

    if return_links:
        return vertices_coordinates, v_adj_mat, f_mat, faces, faces_sides, hinges, edges, vertices_sets, face_branches, edge_norm,vertices_adj_mat

    return vertices_coordinates, v_adj_mat, f_mat, faces, faces_sides, hinges, edges, vertices_sets, face_branches, edge_norm, f_mat_net

def get_fitness_neves(v_coords,
                      edges,
                      faces,
                      faces_mat,
                      c_1=1,
                      c_2=1):

    fitness=0
    adj_m=np.zeros((len(edges),len(edges)))
    for edge in range(len(edges)):
        min_distance=1e30
        for edge_ in range(len(edges)):
            if faces_mat[edges[edge][2]][edges[edge_][2]]==0 and edges[edge][2]!=edges[edge_][2]:
                avg1 = (v_coords[edges[edge][1]] + v_coords[edges[edge][0]]) / 2
                avg2=(v_coords[edges[edge_][1]]+v_coords[edges[edge_][0]])/2
                dist = np.linalg.norm(avg2 - avg1)
                if dist<min_distance:
                    min_distance=dist
                    o=edge_

        if adj_m[edge][o]==0:
            fitness += min_distance
            adj_m[edge][o] = 1
            adj_m[o][edge] = 1

    edge_dist=fitness
    fitness=fitness*c_1

    face_term=0
    face_dist_sum=0
    for face in range(len(faces)):
        for face_ in range(face+1,len(faces)):
            if faces_mat[face][face_]==1:
                avg1=0
                avg2=0
                for vertex in faces[face]:
                    avg1+=v_coords[vertex]/len(faces[face])
                for vertex in faces[face_]:
                    avg2+=v_coords[vertex]/len(faces[face_])

                dist=np.linalg.norm(avg2-avg1)
                face_term+=1/dist
                face_dist_sum+=dist

    face_distance=face_term
    face_dist=face_term*c_2
    fitness+=face_dist

    return fitness, edge_dist, face_distance

def load_net_plotter(vertices_coordinates,
                     vertices_adj_mat,
                     faces,
                     f_mat,
                     verbose=False,
                     tol=1e-6,
                     return_links=False,
                     norm_tol=1e-2):



    v_adj_mat = np.zeros((len(vertices_coordinates), len(vertices_coordinates)))
    for edge in vertices_adj_mat:
        v_adj_mat[edge[0]][edge[1]] = 1
        v_adj_mat[edge[1]][edge[0]] = 1

    vertices_coordinates = np.array(vertices_coordinates)

    if verbose:
        print('vertices_coordinates:',vertices_coordinates)
        print('vertices_adj_mat:',vertices_adj_mat)
        print('faces:',faces)
        print('faces_mat:',f_mat)

    vertices_sets=[]
    face_branches=[]
    faces_sides=[]
    hinges = []
    fs=[]
    for face in range(len(faces)):
        face_sides=[]
        ############# Faces sides calculation #########################
        for vertex in range(len(faces[face])):
            for vertex_ in range(vertex,len(faces[face])):
                if v_adj_mat[faces[face][vertex]][faces[face][vertex_]]==1:
                    face_sides.append([faces[face][vertex], faces[face][vertex_]])
        faces_sides.append(face_sides)

        ############# Hinges, Edges and Branches calculation #################
        count=0
        temp_hinges=[]
        for face_ in range(face, len(faces)):
            common_elements = list(set(faces[face]) & set(faces[face_]))
            if len(common_elements)==2:
                hinge=common_elements+[face,face_]
                hinges.append(hinge)
                temp_hinges.append(hinge)
                vertex_set, branches, f=branch_search(hinge,f_mat,faces)
                fs.append(f)
                vertices_sets.append(vertex_set)
                face_branches.append(branches)
                count+=1

    edges=[]
    for face in range(len(faces_sides)):
        hinges_sets = [set(hinge[:2]) for hinge in hinges]
        for side in faces_sides[face]:
            if set(side) not in hinges_sets:
                side.append(face)
                edges.append(side)

    ################################################################

    edge_norm=np.linalg.norm(vertices_coordinates[hinges[0][0]]-vertices_coordinates[hinges[0][1]])
    vertices_coordinates=np.array(vertices_coordinates)

    #clean vertices_coordinates to avoid rounding errors
    for vertex in range(len(vertices_coordinates)):
        for coord in range(3):
            if np.isclose(vertices_coordinates[vertex][coord],0,atol=tol):
                vertices_coordinates[vertex][coord]=0
    first=True
    for ind in range(len(hinges)):
        p1=hinges[ind][0]
        p2=hinges[ind][1]
        ax=vertices_coordinates[p2]-vertices_coordinates[p1]
        f=fs[ind]
        center=center_of_mass(vertices_coordinates,[faces[f]])
        hinge_center=(vertices_coordinates[p2]+vertices_coordinates[p1])/2
        C=center-hinge_center
        norm=np.cross(ax,C)
        norm=norm/np.linalg.norm(norm)
        if first:
            first=False
            ref_norm=norm
        else:
            dot_prod=np.dot(ref_norm,norm)
            if np.isclose(dot_prod,-1,atol=norm_tol):
                hinges[ind][0],hinges[ind][1]=hinges[ind][1],hinges[ind][0]

    if return_links:
        return vertices_coordinates, v_adj_mat, f_mat, faces, faces_sides, hinges, edges, vertices_sets, face_branches, edge_norm,vertices_adj_mat

    return vertices_coordinates, v_adj_mat, f_mat, faces, faces_sides, hinges, edges, vertices_sets, face_branches, edge_norm, f_mat_net

def gluing_map(ind,**kwargs):

    faces_gluing_sets=[[] for _ in range(len(kwargs['faces']))]
    for edge in range(len(kwargs['edges'])):
        min_distance = 1e30
        for edge_ in range(len(kwargs['edges'])):
            if kwargs['faces_mat'][kwargs['edges'][edge][2]][kwargs['edges'][edge_][2]] == 0 and kwargs['edges'][edge][2] != kwargs['edges'][edge_][2]:
                avg1 = (ind.phenotype[kwargs['edges'][edge][1]] + ind.phenotype[kwargs['edges'][edge][0]]) / 2
                avg2 = (ind.phenotype[kwargs['edges'][edge_][1]] + ind.phenotype[kwargs['edges'][edge_][0]]) / 2
                dist = np.linalg.norm(avg2 - avg1)
                if dist < min_distance:
                    min_distance = dist
                    glued_face=kwargs['edges'][edge_][2]

        faces_gluing_sets[kwargs['edges'][edge][2]].append(glued_face)

    return faces_gluing_sets


    # for face_ind in range(len(kwargs['faces'])):
    #     face_gluing_set=[]
    #     for edge in kwargs['edges']:
    #         if edge[3]==face_ind:
