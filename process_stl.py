import sys
import numpy as np
from stl import mesh
from collections import defaultdict

def get_combinatorial_mesh(file_path):
    """
    Reads an STL file and builds a combinatorial representation of the mesh.
    Returns:
        faces: A list/array where each element is a list of 3 integer vertex indices.
        adjacency: A list where each element is a list of 3 adjacent triangle indices.
    """
    print(f"Loading {file_path}...")
    try:
        stl_mesh = mesh.Mesh.from_file(file_path)
    except Exception as e:
        print(f"Error loading STL file: {e}")
        return None, None
    
    vectors = stl_mesh.vectors
    N = vectors.shape[0]
    print(f"Found {N} triangles. Processing vertices...")
    
    # Flatten to a list of all points (N*3 points, 3 coords each)
    flat_vertices = vectors.reshape(-1, 3)
    
    # STL files often have floating point inaccuracies for shared vertices.
    # We round slightly to ensure vertices that should be the same are merged.
    flat_vertices = np.round(flat_vertices, decimals=5)
    
    # unique_vertices: distinct points
    # inverse_indices: maps each original point in flat_vertices to its index in unique_vertices
    unique_vertices, inverse_indices = np.unique(flat_vertices, axis=0, return_inverse=True)
    
    # Now each triangle is defined by 3 integer vertex indices
    faces = inverse_indices.reshape(N, 3)
    print(f"Extracted {len(unique_vertices)} unique vertices.")
    
    print("Building adjacency information (this may take a moment)...")
    # edge_to_faces maps an edge (tuple of 2 sorted vertex indices) to a list of face indices sharing it
    edge_to_faces = defaultdict(list)
    
    for face_idx, face in enumerate(faces):
        v0, v1, v2 = face
        edges = [
            tuple(sorted((v0, v1))),
            tuple(sorted((v1, v2))),
            tuple(sorted((v2, v0)))
        ]
        for edge in edges:
            edge_to_faces[edge].append(face_idx)
            
    print("Linking adjacent triangles...")
    # For each face, find its adjacent faces
    adjacency = []
    for face_idx, face in enumerate(faces):
        v0, v1, v2 = face
        edges = [
            tuple(sorted((v0, v1))),
            tuple(sorted((v1, v2))),
            tuple(sorted((v2, v0)))
        ]
        
        adj_faces = []
        for edge in edges:
            # Find the faces sharing this edge, excluding the current face
            shared_by = edge_to_faces[edge]
            neighbors = [f for f in shared_by if f != face_idx]
            
            # For a perfectly closed, manifold mesh, there should be exactly 1 neighbor.
            # If it's a boundary, there might be 0.
            if neighbors:
                adj_faces.append(neighbors[0])
            else:
                adj_faces.append(None)
                
        adjacency.append(adj_faces)
        
    return faces, adjacency

def check_connectivity(adjacency):
    nc = 0
    seen = [0]*len(adjacency)
    for i in range(len(adjacency)):
        if seen[i]:
            continue
        nc += 1
        stack = [i]
        seen[i] = nc
        while stack:
            t = stack.pop()
            for t2 in adjacency[t]:
                if not seen[t2]:
                    seen[t2] = nc
                    stack.append(t2)
    return nc

def check_alignment(faces, adjacency):
    for i in range(len(faces)):
        t = faces[i]
        s = adjacency[i]
        for j in range(3):
            assert(t[j] in faces[s[j]])
            assert(t[(j+1)%3] in faces[s[j]])

def check_orientation(faces, adjacency):
    for i in range(len(faces)):
        t = faces[i]
        s = adjacency[i]
        for j in range(3):
            k = np.min(np.nonzero(faces[s[j]] == t[(j+1)%3])[0])
            assert(faces[s[j]][(k+1)%3] == t[j])
            

def main():
    if len(sys.argv) < 2:
        print("Usage: python display_stl.py <file_path>")
        exit(1)

    file_path = sys.argv[1]
    faces, adjacency = get_combinatorial_mesh(file_path)
    
    if faces is not None:
        print(f"\nSuccessfully created combinatorial representation.")
        f = len(faces)  # number of triangles
        m = f*3//2  # number of edges
        n = max([max(t) for t in faces]) + 1   # number of vertices
        degrees = [0]*n
        for t in faces:
            for v in t:
                degrees[v] += 1
        D = sum(degrees)
        print(f"Number of vertices n = {n}")
        print(f"Number of triangles f = {f}")
        print(f"Number of edges m = {m}")
        print(f"Sum of degrees 2m = {D}")
        assert(2*m == D)
        g = (m+2) - (n+f)
        print(f"Euler genus g = {g}")
        nc = check_connectivity(adjacency)
        print(f"Number of connected components nc = {nc}")
        
        print("Checking if triangles are aligned and oriented consistently")
        try:
            check_alignment(faces, adjacency)
            check_orientation(faces, adjacency)
        except AssertionError:
            print("AssertionError: Triangles are not aligned or oriented consistently")
            exit(1)
        print("Triangles are aligned and oriented consistently")
        if (g == 0 and nc == 1):
            print("The mesh is a sphere.")
            print("Writing a file suitable for fatripar")
            with open(file_path + ".tri", "w") as f:
                f.write(f"{n}\n")
                for i in range(len(faces)):
                    t = faces[i]
                    s = adjacency[i]
                    for j in range(3):
                        assert(t[j] in faces[s[j]])
                        assert(t[(j+1)%3] in faces[s[j]])

                    f.write(f"{t[0]} {t[1]} {t[2]} {s[0]} {s[1]} {s[2]}\n")
        exit(0)

if __name__ == '__main__':
    main()
