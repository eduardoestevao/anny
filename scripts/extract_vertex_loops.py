"""
One-time script to extract ordered vertex loops for body circumference measurements.

Uses mesh cross-section cutting: for each measurement, defines a cutting plane,
finds edges that cross it, chains them into an ordered loop, and maps to nearest
mesh vertices.

Output: src/anny/data/vertex_loops.json
"""

import sys
import os
import json
import math

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import torch
import anny


def build_face_adjacency(faces):
    """Build edge-to-face mapping from quad faces.

    Returns dict: (v_min, v_max) -> list of face indices sharing that edge.
    """
    edge_to_faces = {}
    for fi, face in enumerate(faces):
        n = len(face)
        for i in range(n):
            v0, v1 = int(face[i]), int(face[(i + 1) % n])
            edge = (min(v0, v1), max(v0, v1))
            edge_to_faces.setdefault(edge, []).append(fi)
    return edge_to_faces


def cut_mesh_with_plane(vertices, faces, plane_point, plane_normal):
    """Cut a mesh with a plane, returning ordered intersection points.

    For each face that crosses the plane, computes intersection segments.
    Then chains segments into ordered loops via face adjacency.

    Args:
        vertices: [V, 3] tensor
        plane_point: [3] point on the plane
        plane_normal: [3] unit normal of the plane

    Returns:
        List of loops, each a list of [3] intersection points (ordered).
    """
    plane_normal = plane_normal / plane_normal.norm()

    # Signed distance of each vertex to plane
    dists = (vertices - plane_point.unsqueeze(0)) @ plane_normal  # [V]

    # For each face, find crossing edges and compute intersection points
    # A face "crosses" if it has vertices on both sides
    face_segments = {}  # face_idx -> (point1, point2, edge1, edge2)

    for fi, face in enumerate(faces):
        face_verts = [int(v) for v in face]
        n = len(face_verts)

        crossings = []
        for i in range(n):
            v0, v1 = face_verts[i], face_verts[(i + 1) % n]
            d0, d1 = dists[v0].item(), dists[v1].item()

            # Edge crosses if signs differ (one positive, one negative)
            if d0 * d1 < 0:
                # Interpolate: find t where d0 + t*(d1-d0) = 0
                t = d0 / (d0 - d1)
                point = vertices[v0] * (1 - t) + vertices[v1] * t
                edge = (min(v0, v1), max(v0, v1))
                crossings.append((point, edge))

        if len(crossings) == 2:
            face_segments[fi] = (crossings[0][0], crossings[1][0],
                                 crossings[0][1], crossings[1][1])

    if not face_segments:
        return []

    # Build edge-to-face mapping for crossing faces only
    edge_to_crossing_face = {}
    for fi, (p1, p2, e1, e2) in face_segments.items():
        edge_to_crossing_face.setdefault(e1, []).append(fi)
        edge_to_crossing_face.setdefault(e2, []).append(fi)

    # Chain segments into ordered loops
    used_faces = set()
    loops = []

    for start_fi in face_segments:
        if start_fi in used_faces:
            continue

        loop_points = []
        current_fi = start_fi
        # Start walking from edge2 of start face
        p1, p2, e1, e2 = face_segments[current_fi]
        loop_points.append(p1)
        loop_points.append(p2)
        used_faces.add(current_fi)
        current_edge = e2

        # Walk forward
        while True:
            neighbors = edge_to_crossing_face.get(current_edge, [])
            next_fi = None
            for fi in neighbors:
                if fi not in used_faces:
                    next_fi = fi
                    break

            if next_fi is None:
                break

            used_faces.add(next_fi)
            p1, p2, e1, e2 = face_segments[next_fi]

            # Which edge did we enter from? The other edge is the exit
            if e1 == current_edge:
                loop_points.append(p2)
                current_edge = e2
            else:
                loop_points.append(p1)
                current_edge = e1

        # Walk backward from start
        current_edge = face_segments[start_fi][2]  # e1 of start
        backward_points = []
        while True:
            neighbors = edge_to_crossing_face.get(current_edge, [])
            next_fi = None
            for fi in neighbors:
                if fi not in used_faces:
                    next_fi = fi
                    break

            if next_fi is None:
                break

            used_faces.add(next_fi)
            p1, p2, e1, e2 = face_segments[next_fi]

            if e1 == current_edge:
                backward_points.append(p2)
                current_edge = e2
            else:
                backward_points.append(p1)
                current_edge = e1

        if backward_points:
            backward_points.reverse()
            loop_points = backward_points + loop_points

        if len(loop_points) >= 3:
            loops.append(loop_points)

    return loops


def snap_loop_to_vertices(loop_points, vertices):
    """Map each intersection point to the nearest mesh vertex.

    Returns ordered list of unique vertex indices.
    """
    loop_tensor = torch.stack(loop_points)  # [N, 3]

    # For each loop point, find nearest vertex
    # Use batched distance computation
    dists = torch.cdist(loop_tensor.unsqueeze(0), vertices.unsqueeze(0))[0]  # [N, V]
    nearest_indices = dists.argmin(dim=1).tolist()

    # Deduplicate while preserving order
    seen = set()
    unique_indices = []
    for idx in nearest_indices:
        if idx not in seen:
            seen.add(idx)
            unique_indices.append(idx)

    return unique_indices


def filter_loop_by_bone_proximity(loop_points, bone_point, max_radius):
    """Filter a loop to only include points within max_radius of a reference point.

    Returns list of contiguous sub-loops within the radius.
    """
    filtered = []
    for p in loop_points:
        dist = (p - bone_point).norm().item()
        if dist <= max_radius:
            filtered.append(p)
    return filtered


def select_body_loop(loops, vertices, bone_center=None, max_radius=None,
                     is_bilateral=False, side='L'):
    """Select the correct loop when multiple loops are found.

    For torso measurements (symmetric around x=0): pick the largest loop.
    For limb measurements: pick the loop closest to bone_center and smallest.
    """
    if not loops:
        return None

    if bone_center is not None:
        # For limb measurements: pick loop whose centroid is closest to bone_center
        # AND that is reasonably small (limb, not torso)
        scored = []
        for loop in loops:
            center = torch.stack(loop).mean(dim=0)
            dist = (center - bone_center).norm().item()
            size = len(loop)
            scored.append((dist, size, loop))

        # Sort by distance to bone, then by size (prefer smaller)
        scored.sort(key=lambda x: (x[0], x[1]))
        best_loop = scored[0][2]

        # Apply radius filter if specified
        if max_radius is not None:
            best_loop = filter_loop_by_bone_proximity(best_loop, bone_center, max_radius)

        return best_loop if len(best_loop) >= 3 else None

    if len(loops) == 1:
        return loops[0]

    # For torso: pick the longest loop (most points)
    return max(loops, key=len)


def get_horizontal_plane(z_height, dtype=torch.float64):
    """Create a horizontal cutting plane at given Z height."""
    return (torch.tensor([0.0, 0.0, z_height], dtype=dtype),
            torch.tensor([0.0, 0.0, 1.0], dtype=dtype))


def get_perpendicular_plane(bone_head, bone_tail, fraction=0.5):
    """Create a plane perpendicular to a bone at a given fraction along it.

    Args:
        bone_head: [3] start of bone
        bone_tail: [3] end of bone
        fraction: 0.0=head, 1.0=tail, 0.5=midpoint
    """
    point = bone_head + fraction * (bone_tail - bone_head)
    normal = bone_tail - bone_head
    normal = normal / normal.norm()
    return point.double(), normal.double()


def convert_to_base_mesh_indices(model_indices, base_mesh_vertex_indices):
    """Convert model-internal vertex indices back to base mesh indices."""
    return [int(base_mesh_vertex_indices[i]) for i in model_indices]


def validate_loop(name, vertex_indices, vertices):
    """Compute and print circumference for validation."""
    loop_verts = vertices[vertex_indices]
    rolled = torch.roll(loop_verts, shifts=1, dims=0)
    circ = torch.sum(torch.linalg.norm(rolled - loop_verts, dim=-1)).item()
    n_verts = len(vertex_indices)
    print(f"  {name:25s}: {n_verts:3d} vertices, circumference = {circ:.4f} m")
    return circ


def main():
    print("Loading model...")
    model = anny.create_fullbody_model(local_changes=True)

    with torch.no_grad():
        output = model(phenotype_kwargs={
            k: torch.tensor([0.5]) for k in model.phenotype_labels
        })

    rest_verts = output['rest_vertices'][0].double()  # [V, 3]
    rest_bone_heads = output['rest_bone_heads'][0].double()  # [J, 3]
    rest_bone_tails = output['rest_bone_tails'][0].double()  # [J, 3]
    faces = model.faces  # [F, 4]
    base_mesh_indices = model.base_mesh_vertex_indices

    bone_idx = {label: i for i, label in enumerate(model.bone_labels)}
    bh = lambda name: rest_bone_heads[bone_idx[name]]
    bt = lambda name: rest_bone_tails[bone_idx[name]]

    print(f"Mesh: {rest_verts.shape[0]} vertices, {faces.shape[0]} faces")
    print(f"Z range: {rest_verts[:,2].min():.4f} to {rest_verts[:,2].max():.4f}")
    print()

    vertex_loops = {}

    # ===== TORSO CIRCUMFERENCES (horizontal planes) =====

    torso_measurements = {
        # name: Z height (from bone data)
        # spine01 Z=0.39, spine02 Z=0.26, spine03 Z=0.19, spine04 Z=0.12
        # neck01 Z=0.56, pelvis Z=0.05, root Z=0.03
        'chest': bh('spine01')[2].item(),  # chest at spine01 level (~nipple line)
        'waist': (bh('spine02')[2].item() + bh('spine03')[2].item()) / 2,  # waist between spine02/03
        'hip': bh('spine05')[2].item() - 0.02,  # hip just below spine05/pelvis
        'neck': (bh('neck01')[2].item() + bh('neck02')[2].item()) / 2,  # mid-neck
    }

    print("=== Torso circumferences (horizontal planes) ===")
    for name, z_height in torso_measurements.items():
        print(f"Cutting {name} at Z={z_height:.4f}...")
        plane_point, plane_normal = get_horizontal_plane(z_height)
        loops = cut_mesh_with_plane(rest_verts, faces, plane_point, plane_normal)

        loop = select_body_loop(loops, rest_verts)
        if loop is None:
            print(f"  WARNING: No loop found for {name}!")
            continue

        model_indices = snap_loop_to_vertices(loop, rest_verts)
        base_indices = convert_to_base_mesh_indices(model_indices, base_mesh_indices)
        validate_loop(name, model_indices, rest_verts)
        vertex_loops[name] = base_indices

    # ===== HEAD CIRCUMFERENCE =====
    print("\n=== Head circumference ===")
    head_z = (bh('head')[2].item() + bt('head')[2].item()) / 2
    plane_point, plane_normal = get_horizontal_plane(head_z)
    loops = cut_mesh_with_plane(rest_verts, faces, plane_point, plane_normal)
    loop = select_body_loop(loops, rest_verts)
    if loop:
        model_indices = snap_loop_to_vertices(loop, rest_verts)
        base_indices = convert_to_base_mesh_indices(model_indices, base_mesh_indices)
        validate_loop('head', model_indices, rest_verts)
        vertex_loops['head'] = base_indices

    # ===== LIMB CIRCUMFERENCES (perpendicular to bone) =====

    # Use bones AWAY from torso junction to avoid cross-cutting the body
    # upperleg02 (thigh shaft), lowerleg01 (calf), upperarm02 (arm shaft),
    # lowerarm01 (forearm), wrist, lowerleg02 (ankle area)
    limb_measurements = {
        # name: (bone_name, fraction, max_radius for filtering)
        'thigh': ('upperleg02', 0.25, 0.15),
        'calf': ('lowerleg01', 0.6, 0.10),
        'bicep': ('upperarm02', 0.15, 0.10),
        'forearm': ('lowerarm01', 0.6, 0.10),
        'wrist': ('wrist', 0.3, 0.06),
        'ankle': ('lowerleg02', 0.95, 0.08),
    }

    print("\n=== Limb circumferences (perpendicular to bone) ===")
    for name, (bone_base, fraction, max_radius) in limb_measurements.items():
        for side in ['L', 'R']:
            bone_name = f"{bone_base}.{side}"
            key = f"{name}_{side.lower()}"

            head = bh(bone_name)
            tail = bt(bone_name)
            plane_point, plane_normal = get_perpendicular_plane(head, tail, fraction)

            loops = cut_mesh_with_plane(rest_verts, faces, plane_point, plane_normal)

            n_loops = len(loops)
            loop = select_body_loop(
                loops, rest_verts, bone_center=plane_point,
                max_radius=max_radius
            )

            if loop is None:
                print(f"  WARNING: No loop found for {key}! ({n_loops} raw loops)")
                continue

            model_indices = snap_loop_to_vertices(loop, rest_verts)
            base_indices = convert_to_base_mesh_indices(model_indices, base_mesh_indices)
            validate_loop(key, model_indices, rest_verts)
            vertex_loops[key] = base_indices

    # ===== SAVE =====
    output_path = os.path.join(
        os.path.dirname(__file__), '..', 'src', 'anny', 'data', 'vertex_loops.json'
    )
    output_path = os.path.normpath(output_path)

    with open(output_path, 'w') as f:
        json.dump(vertex_loops, f, indent=2)

    print(f"\nSaved {len(vertex_loops)} vertex loops to {output_path}")

    # Print summary
    print("\n=== Summary ===")
    for name, indices in vertex_loops.items():
        print(f"  {name}: {len(indices)} vertices")


if __name__ == '__main__':
    main()
