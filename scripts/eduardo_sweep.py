"""
Systematic parameter sweep for Eduardo's 3D body reconstruction.
Tests each parameter individually, rendering side+front view grids.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import torch
import numpy as np
import trimesh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

import anny
from anny.anthropometry import Anthropometry

# ===== Global setup =====
MODEL = None
ANTHRO = None
EDUARDO_DENSITY = 1046.0
Z_SCALE = None  # computed from baseline

BASELINE_PK = {
    'gender': 0.0, 'age': 0.67, 'height': 0.40,
    'weight': 0.82, 'muscle': 0.15, 'proportions': 0.70,
}

BASELINE_LC = {
    'stomach-tone-incr': -0.5, 'stomach-navel-up': -0.4,
    'stomach-navel-out': 0.3, 'bulge-incr': 0.4,
    'torso-scale-depth-incr': 0.1, 'torso-trans-forward': 0.15,
    'torso-scale-horiz-incr': 0.15, 'hip-scale-depth-incr': 0.1,
    'measure-waist-circ-incr': -0.5, 'measure-hips-circ-incr': -0.5,
    'measure-thigh-circ-incr': -0.45,
    'l-lowerarm-fat-incr': 0.5, 'r-lowerarm-fat-incr': 0.5,
    'l-lowerarm-muscle-incr': 0.4, 'r-lowerarm-muscle-incr': 0.4,
    'l-upperarm-fat-incr': 0.2, 'r-upperarm-fat-incr': 0.2,
    'measure-wrist-circ-incr': -1.0, 'measure-ankle-circ-incr': -0.7,
    'measure-calf-circ-incr': -0.6,
    'measure-neck-circ-incr': 0.1, 'neck-double-incr': 0.3,
    'head-fat-incr': 0.25, 'l-cheek-volume-incr': 0.15, 'r-cheek-volume-incr': 0.15,
    'torso-muscle-dorsi-incr': -0.2, 'buttocks-volume-incr': 0.15,
    'l-upperleg-fat-incr': 0.15, 'r-upperleg-fat-incr': 0.15,
}

SCANECA_TARGETS = {
    'neck': 45.5, 'chest': 115.2, 'waist': 99.8, 'hip': 112.4,
    'bicep': 38.05, 'forearm': 31.6, 'thigh': 61.0, 'calf': 41.75,
    'wrist': 18.05, 'ankle': 28.75,
}


def init_model():
    global MODEL, ANTHRO, Z_SCALE
    MODEL = anny.create_fullbody_model(
        local_changes=True, extrapolate_phenotypes=True,
        rig="default-noeyes-notongue-noexpression"
    )
    ANTHRO = Anthropometry(MODEL)
    # Compute Z_SCALE from baseline
    verts = generate_verts(BASELINE_PK, BASELINE_LC)
    h = (verts[:, 2].max() - verts[:, 2].min()).item()
    Z_SCALE = 1.750 / h
    print(f"Model initialized. Z_SCALE={Z_SCALE:.4f} (from {h*100:.1f}cm → 175.0cm)")


def generate_verts(pk_overrides, lc_overrides):
    """Generate mesh vertices from phenotype + local change dicts."""
    pk = {k: torch.tensor([0.5]) for k in MODEL.phenotype_labels}
    for k, v in pk_overrides.items():
        pk[k] = torch.tensor([v])

    lc = {k: torch.tensor([0.0]) for k in MODEL.local_change_labels}
    for k, v in lc_overrides.items():
        lc[k] = torch.tensor([v])

    with torch.no_grad():
        out = MODEL(phenotype_kwargs=pk, local_changes_kwargs=lc)
    return out['rest_vertices'][0]


def measure(verts):
    """Compute key measurements from vertices (after Z-scale)."""
    v = verts.clone()
    v[:, 2] *= Z_SCALE
    rv = v.unsqueeze(0)
    m = {}
    m['height'] = ANTHRO.height(rv).item() * 100
    m['mass'] = ANTHRO.volume(rv).item() * EDUARDO_DENSITY
    m['waist'] = ANTHRO.waist_circumference(rv).item() * 100
    m['chest'] = ANTHRO.chest_circumference(rv).item() * 100
    m['hip'] = ANTHRO.hip_circumference(rv).item() * 100
    m['thigh'] = ANTHRO.thigh_circumference(rv).item() * 100
    m['bicep'] = ANTHRO.bicep_circumference(rv).item() * 100
    m['forearm'] = ANTHRO.forearm_circumference(rv).item() * 100
    m['calf'] = ANTHRO.calf_circumference(rv).item() * 100
    m['neck'] = ANTHRO.neck_circumference(rv).item() * 100
    m['wrist'] = ANTHRO.wrist_circumference(rv).item() * 100
    m['ankle'] = ANTHRO.ankle_circumference(rv).item() * 100
    return m


def render_doublesided(ax, verts_np, faces_np, rot_z=0, rot_x=0, title="", crop=None):
    """Render mesh with double-sided faces."""
    mesh = trimesh.Trimesh(vertices=verts_np, faces=faces_np, process=True)
    v, f = mesh.vertices, mesh.faces
    rz, rx = np.radians(rot_z), np.radians(rot_x)
    Rz = np.array([[np.cos(rz),np.sin(rz),0],[-np.sin(rz),np.cos(rz),0],[0,0,1]])
    Rx = np.array([[1,0,0],[0,np.cos(rx),-np.sin(rx)],[0,np.sin(rx),np.cos(rx)]])
    rv = (Rx @ Rz @ v.T).T
    v0, v1, v2 = rv[f[:,0]], rv[f[:,1]], rv[f[:,2]]
    n = np.cross(v1-v0, v2-v0)
    nl = np.linalg.norm(n, axis=1, keepdims=True); nl[nl<1e-10]=1; n /= nl
    n_ds = n.copy(); n_ds[n[:,1]<0] *= -1
    cy = ((v0+v1+v2)/3)[:,1]; si = np.argsort(-cy)
    light = np.array([0.3,0.7,0.5]); light /= np.linalg.norm(light)
    inten = np.clip(np.abs(n_ds @ light), 0.08, 1.0)
    polys, cols = [], []
    for fi in si:
        polys.append(rv[f[fi]][:,[0,2]])
        c = float(inten[fi])*0.6+0.25
        cols.append([c*0.88, c*0.90, c*0.95, 1])
    ax.add_collection(PolyCollection(polys, facecolors=cols, edgecolors='none'))
    if crop:
        ax.set_xlim(crop[0], crop[1]); ax.set_ylim(crop[2], crop[3])
    else:
        xr = rv[:,0].max()-rv[:,0].min(); zr = rv[:,2].max()-rv[:,2].min()
        cx, cz = rv[:,0].mean(), rv[:,2].mean(); half = max(xr,zr)/2+0.1
        ax.set_xlim(cx-half, cx+half); ax.set_ylim(cz-half, cz+half)
    ax.set_aspect('equal')
    ax.set_title(title, fontsize=8, fontweight='bold', pad=3)
    ax.axis('off')


def sweep_parameter(param_name, values, is_phenotype=False, output_dir="sweep_results",
                    round_num=0, param_idx=0, pk_base=None, lc_base=None):
    """Sweep a single parameter and render comparison grid."""
    if pk_base is None: pk_base = dict(BASELINE_PK)
    if lc_base is None: lc_base = dict(BASELINE_LC)

    faces_np = MODEL.faces.numpy()
    n_vals = len(values)

    # 2 rows (side + front) × n_vals columns
    fig, axes = plt.subplots(2, n_vals, figsize=(4*n_vals, 10), facecolor='white')
    if n_vals == 1:
        axes = axes.reshape(2, 1)

    fig.suptitle(f"R{round_num}.{param_idx}: {param_name}",
                 fontsize=14, fontweight='bold', y=0.98)

    results = []
    for i, val in enumerate(values):
        pk = dict(pk_base)
        lc = dict(lc_base)

        if is_phenotype:
            pk[param_name] = val
        else:
            lc[param_name] = val

        verts = generate_verts(pk, lc)
        verts_scaled = verts.clone()
        verts_scaled[:, 2] *= Z_SCALE
        verts_np = verts_scaled.detach().numpy()

        m = measure(verts)
        results.append((val, m))

        # Side view
        val_str = f"{val:+.2f}" if val != 0 else "0"
        mass_str = f"{m['mass']:.0f}kg"
        waist_str = f"w={m['waist']:.0f}"
        render_doublesided(axes[0, i], verts_np, faces_np, rot_z=90, title=f"Side | {val_str}\n{mass_str} {waist_str}")
        # Front view
        render_doublesided(axes[1, i], verts_np, faces_np, rot_z=0, title=f"Front | {val_str}")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fname = f"{output_dir}/R{round_num:02d}_{param_idx:02d}_{param_name.replace('/', '_')}.png"
    plt.savefig(fname, dpi=120, bbox_inches='tight', facecolor='white')
    plt.close()

    # Print measurement table
    print(f"\n  {param_name}:")
    print(f"  {'val':>6s} {'mass':>6s} {'waist':>6s} {'chest':>6s} {'hip':>6s} {'thigh':>6s} {'bicep':>6s}")
    for val, m in results:
        print(f"  {val:+6.2f} {m['mass']:6.1f} {m['waist']:6.1f} {m['chest']:6.1f} {m['hip']:6.1f} {m['thigh']:6.1f} {m['bicep']:6.1f}")

    return fname, results


def run_round(round_num, params, pk_base=None, lc_base=None):
    """Run a full round of parameter sweeps."""
    print(f"\n{'='*60}")
    print(f"  ROUND {round_num}")
    print(f"{'='*60}")

    for idx, (name, values, is_pheno) in enumerate(params):
        fname, _ = sweep_parameter(
            name, values, is_phenotype=is_pheno,
            round_num=round_num, param_idx=idx+1,
            pk_base=pk_base, lc_base=lc_base,
        )
        print(f"  → {fname}")


# ===== Main =====
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--round', type=int, default=1, help='Which round to run (1-13)')
    args = parser.parse_args()

    init_model()

    if args.round == 1:
        run_round(1, [
            ('weight', [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9], True),
            ('muscle', [0.0, 0.1, 0.2, 0.25, 0.3, 0.5], True),
            ('proportions', [0.0, 0.25, 0.5, 0.75, 1.0], True),
            ('age', [0.5, 0.6, 0.67, 0.75, 0.85], True),
            ('height', [0.35, 0.38, 0.40, 0.42], True),
            ('gender', [0.0, 0.05, 0.1, 0.15], True),
        ])

    elif args.round == 2:
        run_round(2, [
            ('torso-scale-depth-incr', [0.0, 0.2, 0.4, 0.6, 0.8], False),
            ('torso-scale-horiz-incr', [-0.5, 0, 0.3, 0.6], False),
            ('torso-trans-forward', [0.0, 0.2, 0.4, 0.6], False),
            ('torso-trans-out', [0.0, 0.3, 0.6], False),
            ('torso-muscle-dorsi-incr', [-0.5, -0.3, 0, 0.3, 0.5], False),
            ('torso-muscle-pectoral-incr', [0.0, 0.2, 0.4, 0.6], False),
            ('torso-vshape-incr', [-0.3, 0, 0.3, 0.6], False),
            ('torso-scale-vert-incr', [-0.3, 0, 0.3], False),
            ('torso-trans-up', [-0.3, 0, 0.3], False),
        ])

    elif args.round == 3:
        run_round(3, [
            ('stomach-tone-incr', [-1.0, -0.7, -0.5, -0.3, 0], False),
            ('stomach-navel-out', [0.0, 0.3, 0.5, 0.8, 1.0], False),
            ('stomach-navel-up', [-0.8, -0.5, -0.3, 0, 0.3], False),
            ('bulge-incr', [0.0, 0.3, 0.5, 0.8, 1.0], False),
        ])

    elif args.round == 4:
        run_round(4, [
            ('hip-scale-depth-incr', [0.0, 0.2, 0.4, 0.6], False),
            ('hip-scale-horiz-incr', [-0.5, -0.3, 0, 0.3, 0.5], False),
            ('hip-trans-forward', [-0.3, 0, 0.3], False),
            ('hip-trans-out', [0.0, 0.2, 0.4], False),
            ('hip-scale-vert-incr', [-0.3, 0, 0.3], False),
            ('hip-waist-up', [-0.3, 0, 0.3], False),
            ('hip-trans-up', [-0.3, 0, 0.3], False),
        ])

    elif args.round == 5:
        run_round(5, [
            ('buttocks-volume-incr', [-0.5, 0, 0.3, 0.5, 0.8], False),
            ('pelvis-tone-incr', [-0.5, 0, 0.5], False),
        ])

    elif args.round == 6:
        run_round(6, [
            ('neck-scale-depth-incr', [0.0, 0.2, 0.4], False),
            ('neck-scale-horiz-incr', [0.0, 0.2, 0.4], False),
            ('neck-back-scale-depth-incr', [0.0, 0.2, 0.4], False),
            ('neck-double-incr', [0.0, 0.3, 0.5, 0.8], False),
            ('neck-trans-forward', [0.0, 0.2, 0.4], False),
            ('neck-trans-out', [0.0, 0.2], False),
        ])

    elif args.round == 7:
        run_round(7, [
            ('head-fat-incr', [0.0, 0.25, 0.5, 0.75, 1.0], False),
            ('l-cheek-volume-incr', [0.0, 0.3, 0.5, 0.8], False),
            ('chin-width-incr', [0.0, 0.3, 0.5], False),
            ('chin-jaw-drop-incr', [-0.3, 0, 0.3], False),
            ('head-scale-horiz-incr', [0.0, 0.2, 0.4], False),
        ])

    elif args.round == 8:
        run_round(8, [
            ('l-upperarm-fat-incr', [0.0, 0.2, 0.4, 0.6], False),
            ('l-upperarm-muscle-incr', [0.0, 0.2, 0.4], False),
            ('l-upperarm-shoulder-muscle-incr', [0.0, 0.3, 0.5], False),
            ('l-upperarm-scale-depth-incr', [0.0, 0.2, 0.4], False),
            ('l-upperarm-scale-horiz-incr', [0.0, 0.2, 0.4], False),
        ])

    elif args.round == 9:
        run_round(9, [
            ('l-lowerarm-fat-incr', [0.0, 0.3, 0.5, 0.7], False),
            ('l-lowerarm-muscle-incr', [0.0, 0.3, 0.5], False),
            ('l-lowerarm-scale-depth-incr', [0.0, 0.2], False),
            ('l-lowerarm-scale-horiz-incr', [0.0, 0.2], False),
        ])

    elif args.round == 10:
        run_round(10, [
            ('l-upperleg-fat-incr', [0.0, 0.2, 0.4, 0.6], False),
            ('l-upperleg-muscle-incr', [0.0, 0.2, 0.4], False),
            ('l-upperleg-scale-depth-incr', [0.0, 0.2, 0.4], False),
            ('l-upperleg-scale-horiz-incr', [0.0, 0.2, 0.4], False),
        ])

    elif args.round == 11:
        run_round(11, [
            ('l-lowerleg-fat-incr', [-0.3, 0, 0.3], False),
            ('l-lowerleg-muscle-incr', [-0.3, 0, 0.3], False),
            ('l-lowerleg-scale-depth-incr', [-0.2, 0, 0.2], False),
            ('l-lowerleg-scale-horiz-incr', [-0.2, 0, 0.2], False),
        ])

    elif args.round == 12:
        run_round(12, [
            ('measure-waist-circ-incr', [-0.8, -0.5, -0.3, 0], False),
            ('measure-hips-circ-incr', [-0.8, -0.5, -0.3, 0], False),
            ('measure-thigh-circ-incr', [-0.6, -0.3, 0], False),
            ('measure-calf-circ-incr', [-0.8, -0.5, -0.3, 0], False),
            ('measure-ankle-circ-incr', [-1.0, -0.7, -0.3, 0], False),
            ('measure-wrist-circ-incr', [-1.0, -0.7, -0.3, 0], False),
            ('measure-neck-circ-incr', [-0.3, 0, 0.3], False),
            ('measure-upperarm-circ-incr', [-0.3, 0, 0.3], False),
            ('measure-knee-circ-incr', [-0.3, 0, 0.3], False),
        ])

    elif args.round == 13:
        run_round(13, [
            ('l-leg-valgus-incr', [-0.5, 0, 0.5], False),
            ('measure-shoulder-dist-incr', [-0.5, 0, 0.3, 0.5], False),
        ])

    else:
        print(f"Unknown round: {args.round}")
