# Anny
# Copyright (C) 2025 NAVER Corp.
# Apache License, Version 2.0
import json
import os

import torch

# Original waist loop (kept for backward compatibility)
BASE_MESH_WAIST_VERTICES = [4121, 10763, 10760, 10757, 10777, 10776, 10779, 10780, 10778, 10781, 10771, 10773, 10772, 10775, 10774, 10814, 10834, 10816, 10817, 10818, 10819, 10820, 10821, 4181, 4180, 4179, 4178, 4177, 4176, 4175, 4196, 4173, 4131, 4132, 4129, 4130, 4128, 4138, 4135, 4137, 4136, 4133, 4134, 4108, 4113, 4118]

# Bone chains for length measurements
# Each chain is a list of bone labels; length = sum of head-to-head distances along the chain
ARM_BONE_CHAIN = ['shoulder01', 'upperarm01', 'upperarm02', 'lowerarm01', 'lowerarm02', 'wrist']
LEG_BONE_CHAIN = ['upperleg01', 'upperleg02', 'lowerleg01', 'lowerleg02', 'foot']

_VERTEX_LOOPS_CACHE = None


def _load_vertex_loops():
    global _VERTEX_LOOPS_CACHE
    if _VERTEX_LOOPS_CACHE is None:
        loops_path = os.path.join(os.path.dirname(__file__), 'data', 'vertex_loops.json')
        with open(loops_path, 'r') as f:
            _VERTEX_LOOPS_CACHE = json.load(f)
    return _VERTEX_LOOPS_CACHE


class Anthropometry:
    def __init__(self, model):
        base_mesh_vertex_indices = model.base_mesh_vertex_indices.detach().cpu().numpy().tolist()
        self.model = model
        self.triangular_faces = model.get_triangular_faces()

        # Build bone label -> index mapping for length measurements
        self.bone_label_to_idx = {label: i for i, label in enumerate(model.bone_labels)}

        def remap(base_ids):
            return [base_mesh_vertex_indices.index(i) for i in base_ids]

        # Load original waist loop
        try:
            self.waist_vertex_indices = remap(BASE_MESH_WAIST_VERTICES)
        except ValueError:
            raise ValueError("Base mesh vertex indices do not contain all waist vertices.")

        # Load extended vertex loops
        vertex_loops = _load_vertex_loops()
        self._circumference_loops = {}

        loop_names = [
            'chest', 'hip', 'neck', 'head',
            'thigh_l', 'thigh_r', 'calf_l', 'calf_r',
            'bicep_l', 'bicep_r', 'forearm_l', 'forearm_r',
            'wrist_l', 'wrist_r', 'ankle_l', 'ankle_r',
        ]
        for name in loop_names:
            if name in vertex_loops:
                try:
                    self._circumference_loops[name] = remap(vertex_loops[name])
                except ValueError:
                    pass  # Loop vertex not present in this model variant

    # ===== Generic circumference computation =====

    def _circumference(self, rest_vertices, vertex_indices):
        """Compute circumference from an ordered vertex loop.

        Args:
            rest_vertices: [B, V, 3]
            vertex_indices: list of ordered vertex indices forming a closed loop

        Returns:
            [B] circumference values in meters
        """
        loop_verts = rest_vertices[:, vertex_indices]  # [B, N, 3]
        rolled = torch.roll(loop_verts, shifts=1, dims=1)  # [B, N, 3]
        return torch.sum(torch.linalg.norm(rolled - loop_verts, dim=-1), dim=-1)

    def _bilateral_circumference(self, rest_vertices, name):
        """Compute average of left and right circumferences."""
        left = self._circumference_loops.get(f'{name}_l')
        right = self._circumference_loops.get(f'{name}_r')
        if left is not None and right is not None:
            return (self._circumference(rest_vertices, left) +
                    self._circumference(rest_vertices, right)) / 2
        elif left is not None:
            return self._circumference(rest_vertices, left)
        elif right is not None:
            return self._circumference(rest_vertices, right)
        raise ValueError(f"No vertex loop found for '{name}'")

    # ===== Existing measurements =====

    def height(self, rest_vertices):
        return torch.max(rest_vertices[..., 2], dim=1)[0] - torch.min(rest_vertices[..., 2], dim=1)[0]

    def waist_circumference(self, rest_vertices):
        waist_vertices = rest_vertices[:, self.waist_vertex_indices]
        waist_vertices_rolled = torch.roll(waist_vertices, shifts=1, dims=1)
        waist_circumference = torch.sum(torch.linalg.norm(waist_vertices_rolled - waist_vertices, dim=-1), dim=-1)
        return waist_circumference

    def volume(self, rest_vertices):
        faces = self.triangular_faces
        v0 = rest_vertices[:, faces[:, 0]]
        v1 = rest_vertices[:, faces[:, 1]]
        v2 = rest_vertices[:, faces[:, 2]]
        cross = torch.cross(v0, v1, dim=-1)
        signed = (cross * v2).sum(dim=-1) / 6.0
        volume = signed.sum(dim=-1).abs()
        return volume

    def mass(self, rest_vertices):
        volume = self.volume(rest_vertices)
        density = 980  # kg/m^3
        mass = volume * density
        return mass

    def bmi(self, rest_vertices):
        height = self.height(rest_vertices)
        mass = self.mass(rest_vertices)
        bmi = mass / (height ** 2)
        return bmi

    # ===== New circumference measurements =====

    def chest_circumference(self, rest_vertices):
        return self._circumference(rest_vertices, self._circumference_loops['chest'])

    def hip_circumference(self, rest_vertices):
        return self._circumference(rest_vertices, self._circumference_loops['hip'])

    def neck_circumference(self, rest_vertices):
        return self._circumference(rest_vertices, self._circumference_loops['neck'])

    def head_circumference(self, rest_vertices):
        return self._circumference(rest_vertices, self._circumference_loops['head'])

    def thigh_circumference(self, rest_vertices):
        return self._bilateral_circumference(rest_vertices, 'thigh')

    def calf_circumference(self, rest_vertices):
        return self._bilateral_circumference(rest_vertices, 'calf')

    def bicep_circumference(self, rest_vertices):
        return self._bilateral_circumference(rest_vertices, 'bicep')

    def forearm_circumference(self, rest_vertices):
        return self._bilateral_circumference(rest_vertices, 'forearm')

    def wrist_circumference(self, rest_vertices):
        return self._bilateral_circumference(rest_vertices, 'wrist')

    def ankle_circumference(self, rest_vertices):
        return self._bilateral_circumference(rest_vertices, 'ankle')

    # ===== Length measurements (bone-based) =====

    def _bone_chain_length(self, rest_bone_heads, chain_labels, side):
        """Sum of bone head-to-head distances along a bone chain."""
        total = torch.zeros(rest_bone_heads.shape[0],
                            dtype=rest_bone_heads.dtype,
                            device=rest_bone_heads.device)
        for i in range(len(chain_labels) - 1):
            label_a = f"{chain_labels[i]}.{side}"
            label_b = f"{chain_labels[i + 1]}.{side}"
            idx_a = self.bone_label_to_idx[label_a]
            idx_b = self.bone_label_to_idx[label_b]
            total = total + torch.linalg.norm(
                rest_bone_heads[:, idx_b] - rest_bone_heads[:, idx_a], dim=-1
            )
        return total

    def arm_length(self, rest_bone_heads):
        """Arm length: shoulder to wrist, averaged L/R."""
        left = self._bone_chain_length(rest_bone_heads, ARM_BONE_CHAIN, 'L')
        right = self._bone_chain_length(rest_bone_heads, ARM_BONE_CHAIN, 'R')
        return (left + right) / 2

    def leg_length(self, rest_bone_heads):
        """Leg length: hip to ankle, averaged L/R."""
        left = self._bone_chain_length(rest_bone_heads, LEG_BONE_CHAIN, 'L')
        right = self._bone_chain_length(rest_bone_heads, LEG_BONE_CHAIN, 'R')
        return (left + right) / 2

    def shoulder_breadth(self, rest_bone_heads):
        """Distance between left and right shoulder joints."""
        idx_l = self.bone_label_to_idx['shoulder01.L']
        idx_r = self.bone_label_to_idx['shoulder01.R']
        return torch.linalg.norm(
            rest_bone_heads[:, idx_l] - rest_bone_heads[:, idx_r], dim=-1
        )

    def shoulder_to_crotch(self, rest_bone_heads):
        """Vertical distance from neck base to crotch (root)."""
        idx_neck = self.bone_label_to_idx['neck01']
        idx_root = self.bone_label_to_idx['root']
        # Use Z (vertical) component difference
        return torch.abs(
            rest_bone_heads[:, idx_neck, 2] - rest_bone_heads[:, idx_root, 2]
        )

    # ===== Unified call =====

    def __call__(self, rest_vertices, rest_bone_heads=None):
        measurements = dict(
            height=self.height(rest_vertices),
            waist_circumference=self.waist_circumference(rest_vertices),
            volume=self.volume(rest_vertices),
            mass=self.mass(rest_vertices),
            bmi=self.bmi(rest_vertices),
        )

        # Add extended circumferences (only if loops are available)
        circ_methods = {
            'chest_circumference': self.chest_circumference,
            'hip_circumference': self.hip_circumference,
            'neck_circumference': self.neck_circumference,
            'head_circumference': self.head_circumference,
            'thigh_circumference': self.thigh_circumference,
            'calf_circumference': self.calf_circumference,
            'bicep_circumference': self.bicep_circumference,
            'forearm_circumference': self.forearm_circumference,
            'wrist_circumference': self.wrist_circumference,
            'ankle_circumference': self.ankle_circumference,
        }
        for name, method in circ_methods.items():
            try:
                measurements[name] = method(rest_vertices)
            except (KeyError, ValueError):
                pass  # Loop not available for this model variant

        # Add length measurements if bone data provided
        if rest_bone_heads is not None:
            try:
                measurements['arm_length'] = self.arm_length(rest_bone_heads)
                measurements['leg_length'] = self.leg_length(rest_bone_heads)
                measurements['shoulder_breadth'] = self.shoulder_breadth(rest_bone_heads)
                measurements['shoulder_to_crotch'] = self.shoulder_to_crotch(rest_bone_heads)
            except KeyError:
                pass  # Bones not available for this model variant

        return measurements
