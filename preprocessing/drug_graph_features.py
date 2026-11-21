"""
Builds drug molecular graphs (92-dim atoms, 10-dim edges) AND ECFP fingerprints
from SMILES. Returns a dict {drug_name: {'graph': PyG Data, 'ecfp': FloatTensor}}.
"""
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import AllChem
from torch_geometric.data import Data

SYMBOLS = [
    'K','Y','V','Sm','Dy','In','Lu','Hg','Co','Mg','Cu','Rh','Hf','O','As','Ge','Au','Mo',
    'Br','Ce','Zr','Ag','Ba','N','Cr','Sr','Fe','Gd','I','Al','B','Se','Pr','Te','Cd','Pd',
    'Si','Zn','Pb','Sn','Cl','Mn','Cs','Na','S','Ti','Ni','Ru','Ca','Nd','W','H','Li','Sb',
    'Bi','La','Pt','Nb','P','F','C','Re','Ta','Ir','Be','Tl',
]
HYBRIDIZATIONS = [
    Chem.rdchem.HybridizationType.S, Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2, Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D, Chem.rdchem.HybridizationType.SP3D2, 'other',
]
STEREOS = [
    Chem.rdchem.BondStereo.STEREONONE, Chem.rdchem.BondStereo.STEREOANY,
    Chem.rdchem.BondStereo.STEREOZ, Chem.rdchem.BondStereo.STEREOE,
]


def smiles_to_graph(smiles, mol_node_dim=92, mol_edge_dim=10):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    xs = []
    for atom in mol.GetAtoms():
        symbol = [0.0]*len(SYMBOLS)
        sym = atom.GetSymbol()
        if sym in SYMBOLS: symbol[SYMBOLS.index(sym)] = 1.0
        degree = [0.0]*8; degree[min(atom.GetDegree(),7)] = 1.0
        hyb = [0.0]*len(HYBRIDIZATIONS)
        h = atom.GetHybridization()
        hyb[HYBRIDIZATIONS.index(h) if h in HYBRIDIZATIONS else len(HYBRIDIZATIONS)-1] = 1.0
        hydrogens = [0.0]*5; hydrogens[min(atom.GetTotalNumHs(),4)] = 1.0
        chirality_type = [0.0]*2
        if atom.HasProp('_CIPCode'):
            cip = atom.GetProp('_CIPCode')
            if cip in ('R','S'): chirality_type[['R','S'].index(cip)] = 1.0
        x = (symbol + degree + [atom.GetFormalCharge(), atom.GetNumRadicalElectrons()] +
             hyb + [1.0 if atom.GetIsAromatic() else 0.0] + hydrogens +
             [1.0 if atom.HasProp('_ChiralityPossible') else 0.0] + chirality_type)
        xs.append(x)
    x_tensor = torch.tensor(xs, dtype=torch.float32)
    edge_indices, edge_attrs = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edge_indices += [[i,j],[j,i]]
        bt = bond.GetBondType()
        stereo = [0.0]*4
        s = bond.GetStereo()
        if s in STEREOS: stereo[STEREOS.index(s)] = 1.0
        ea = [1.0 if bt==Chem.rdchem.BondType.SINGLE else 0.0,
              1.0 if bt==Chem.rdchem.BondType.DOUBLE else 0.0,
              1.0 if bt==Chem.rdchem.BondType.TRIPLE else 0.0,
              1.0 if bt==Chem.rdchem.BondType.AROMATIC else 0.0,
              1.0 if bond.GetIsConjugated() else 0.0,
              1.0 if bond.IsInRing() else 0.0] + stereo
        edge_attrs += [ea, ea]
    if len(edge_attrs) == 0:
        edge_index = torch.zeros((2,0), dtype=torch.long)
        edge_attr = torch.zeros((0, mol_edge_dim), dtype=torch.float32)
    else:
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attrs, dtype=torch.float32)
    return Data(x=x_tensor, edge_index=edge_index, edge_attr=edge_attr)


def smiles_to_ecfp(smiles, nbits=512, radius=2):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nbits)
    return torch.tensor(list(fp), dtype=torch.float32)


def placeholder_graph(mol_node_dim=92, mol_edge_dim=10):
    return Data(x=torch.zeros((1, mol_node_dim), dtype=torch.float32),
                edge_index=torch.zeros((2,0), dtype=torch.long),
                edge_attr=torch.zeros((0, mol_edge_dim), dtype=torch.float32))


def build_drug_features(smiles_csv, mol_node_dim=92, mol_edge_dim=10, ecfp_nbits=512):
    """Returns {drug_name: {'graph': Data, 'ecfp': FloatTensor[ecfp_nbits]}}."""
    df = pd.read_csv(smiles_csv)
    required = {'drug_name','smiles'}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"CSV must have columns {required}, missing: {missing}")
    drug_features = {}
    n_failed = 0
    for _, row in df.iterrows():
        name = row['drug_name']
        smi = row['smiles']
        if not isinstance(smi, str) or len(smi.strip()) == 0:
            drug_features[name] = {
                'graph': placeholder_graph(mol_node_dim, mol_edge_dim),
                'ecfp': torch.zeros(ecfp_nbits, dtype=torch.float32),
            }
            n_failed += 1
            continue
        smi = smi.strip()
        g = smiles_to_graph(smi, mol_node_dim, mol_edge_dim)
        e = smiles_to_ecfp(smi, ecfp_nbits)
        if g is None or e is None:
            drug_features[name] = {
                'graph': placeholder_graph(mol_node_dim, mol_edge_dim),
                'ecfp': torch.zeros(ecfp_nbits, dtype=torch.float32),
            }
            n_failed += 1
        else:
            drug_features[name] = {'graph': g, 'ecfp': e}
    print(f"Built drug features for {len(drug_features)} drugs ({n_failed} failed -> placeholder)")
    return drug_features
