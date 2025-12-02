import os
import sys
import json
from handling import load_net, poly_dic
project_git_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'project_git'))
sys.path.append(project_git_path)

from kirigami_functions import unfold_solid_full_pack

def unfold_data(n_faces,From=None):
    reached=True
    if From!=None:
        reached=False
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'project_git', 'data'))
    json_dir = os.path.join(data_dir, f'{n_faces}')
    for filename in os.listdir(json_dir):
        if filename.endswith('.json'):
            if reached:
                print('started',filename)
                file_path = os.path.join(json_dir, filename)
                id=filename.removeprefix("processed_")
                id=id.removesuffix(".json")
                output_path=f'unfolded_data/{n_faces}'
                unfold_solid_full_pack(file_path=file_path,output_path=output_path,solid_id=id)
            if filename==From:
                reached=True


def find_s(directory,n_faces):
    os.makedirs(f'dif_faces/{n_faces}', exist_ok=True)
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith('.json'):
                file_path = os.path.join(root, file)
                with open(file_path, 'r') as f:
                    data = json.load(f)
                lens_faces=[len(face) for face in data['Faces']]
                s=set(lens_faces)
                size=len(s)
                parts = root.split(os.sep)
                end_number = parts[-1]
                with open(f'dif_faces/{n_faces}/{size}.txt', 'a') as outfile:
                    outfile.write(f"{end_number} {s}\n")
                break

def find_edge_face(directory,n_faces):
    os.makedirs(f'equal_edges/{n_faces}', exist_ok=True)
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith('.json'):
                file_path = os.path.join(root, file)
                parts = root.split(os.sep)
                end_number = parts[-1]
                (v_coords,
                 v_mat,
                 faces_mat,
                 faces,
                 faces_sides,
                 hinges,
                 edges,
                 v_sets,
                 branches,
                 edge_norm,
                 links)=load_net(poly_dic,f'{n_faces}/{end_number}',f'{end_number}_0.json',tol=1e-2,new_format=True,return_links=True)
                lens_faces=[len(face) for face in faces]
                s=set(lens_faces)
                count=0
                for face in edges:
                    count+=len(face)

                with open(f'equal_edges/{n_faces}/{count}.txt', 'a') as outfile:
                    outfile.write(f"{end_number} {s} \n")
                break

dir='unfolded_data/7'
#find_s(dir,n_faces=7)
#find_edge_face(dir,n_faces=7)
file_name='processed_10_05448.json'
unfold_data(8,From=file_name)