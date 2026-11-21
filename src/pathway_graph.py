"""
Prepares the 54 pathway-level PPI subgraphs (from pathway_subgraphs.pt) into two
complementary representations, both precomputed once and reused every forward pass:

1. PER-PATHWAY BATCHED GRAPH (original): 54 disjoint subgraphs concatenated into a
   single PyG-style batch, with duplicated genes (a gene in 3 pathways appears 3 times).
   Used by PathwayPerturbationDualContext to run 54 independent attention networks.

2. UNIFIED PPI GRAPH (new): a single graph where every gene appears EXACTLY ONCE.
   Edges from all 54 pathway subgraphs are merged (deduplicated). Each pathway's
   membership is recorded so per-pathway representations can be extracted after
   message-passing. Used by PPIAttentionGATNoDrug.

   An `owner_global_pos` index maps each unified gene to the position in the
   concatenated (duplicated) perturbed_full where its first-owner pathway's
   perturbation lives, enabling efficient extraction of a [batch, n_unique_nodes]
   tensor from the [batch, total_nodes] per-pathway output.

Each entry in pathway_subgraphs.pt looks like:
    {
        'node_indices': np.ndarray [n_i],   # indices into the 10560-gene vector
        'edge_index':   LongTensor [2, E_i], # LOCAL indices (0..n_i-1)
        'edge_weight':  FloatTensor [E_i],
        'n_nodes':      int,
    }

Gene-coverage handling
----------------------
Every gene index here is already guaranteed to be a valid position in the profiled
10,560-gene expression vector -- genes from a pathway's *canonical* definition that
aren't part of that expression panel were already dropped before pathway_subgraphs.pt
was built, so nothing here can be "missing" in a way that breaks indexing.

However, the *measured* pathway size (n_nodes) can be a small, and pathway-dependent,
fraction of the pathway's true/canonical gene membership -- e.g. two pathways that both
show up with 34 measured genes here might have canonical sizes of 36 and 120 respectively,
meaning one is nearly fully observed and the other is mostly invisible to the model. Left
unaccounted for, the model has no way to calibrate how much to trust a given pathway's
representation.

If the caller supplies `canonical_gene_sets` (a dict: pathway_name -> either an int gene
count, or a list/set of canonical gene identifiers), we compute a `coverage_ratio` per
pathway (measured_size / canonical_size, clipped to <= 1.0) and expose it as
`self.coverage_ratio` for the model to use as an extra conditioning signal. If not
supplied, coverage_ratio defaults to 1.0 for every pathway (i.e. "unknown/assumed full
coverage"), which is exactly the original behavior -- so this is fully backward compatible.
"""
import json
import torch
import numpy as np


class PathwayGraphBatch:
    """Static, precomputed batched representation of all pathway subgraphs."""

    def __init__(self, pathway_subgraphs: dict, pathway_names: list, device='cpu',
                 canonical_gene_sets: dict = None):
        self.pathway_names = pathway_names
        self.n_pathways = len(pathway_names)

        node_indices_list = []   # gene index (into 10560-dim vector) for each node, concatenated
        edge_index_list = []
        edge_weight_list = []
        pathway_of_node = []     # which pathway each concatenated node belongs to
        sizes = []
        coverage_list = []

        node_offset = 0
        for p_idx, name in enumerate(pathway_names):
            sg = pathway_subgraphs[name]
            n_nodes = int(sg['n_nodes'])
            sizes.append(n_nodes)

            node_indices_list.append(torch.as_tensor(np.asarray(sg['node_indices']), dtype=torch.long))
            pathway_of_node.append(torch.full((n_nodes,), p_idx, dtype=torch.long))

            ei = sg['edge_index']
            if not torch.is_tensor(ei):
                ei = torch.as_tensor(ei, dtype=torch.long)
            edge_index_list.append(ei + node_offset)  # shift to global (within-batch) node ids

            ew = sg.get('edge_weight', None)
            if ew is None:
                ew = torch.ones(ei.size(1), dtype=torch.float32)
            elif not torch.is_tensor(ew):
                ew = torch.as_tensor(ew, dtype=torch.float32)
            edge_weight_list.append(ew)

            node_offset += n_nodes

            # --- coverage ratio (measured / canonical), defaults to 1.0 if unknown ---
            if canonical_gene_sets is not None and name in canonical_gene_sets:
                ref = canonical_gene_sets[name]
                canonical_size = ref if isinstance(ref, (int, float)) else len(ref)
                if canonical_size > 0:
                    coverage_list.append(min(1.0, n_nodes / canonical_size))
                else:
                    coverage_list.append(1.0)
            else:
                coverage_list.append(1.0)

        self.sizes = sizes  # nodes per pathway, list[int] length 54
        self.total_nodes = node_offset
        # gene_index[i] = which of the 10560 genes global-node i corresponds to
        self.gene_index = torch.cat(node_indices_list).to(device)          # [total_nodes]
        self.edge_index = torch.cat(edge_index_list, dim=1).to(device)     # [2, total_edges]
        self.edge_weight = torch.cat(edge_weight_list).to(device)          # [total_edges]
        self.pathway_of_node = torch.cat(pathway_of_node).to(device)       # [total_nodes]
        self.coverage_ratio = torch.tensor(coverage_list, dtype=torch.float32, device=device)  # [n_pathways]
        self.has_coverage_info = canonical_gene_sets is not None

        if self.has_coverage_info:
            cov = self.coverage_ratio
            print(f"[pathway_graph] Pathway gene coverage (measured / canonical): "
                  f"mean={cov.mean():.1%}, min={cov.min():.1%}, max={cov.max():.1%}")
            worst = sorted(range(self.n_pathways), key=lambda i: coverage_list[i])[:5]
            print("[pathway_graph] Lowest-coverage pathways:")
            for i in worst:
                print(f"    {pathway_names[i]:45s} measured={sizes[i]:4d}  coverage={coverage_list[i]:.1%}")
        else:
            print("[pathway_graph] No canonical_gene_sets provided -- coverage_ratio defaults to "
                  "1.0 for all pathways (i.e. coverage is unknown, not necessarily complete).")

        # Precompute start/end offsets per pathway for scatter/split operations
        offsets = np.cumsum([0] + sizes)
        self.offsets = offsets  # length 55

        # =================================================================
        # UNIFIED PPI GRAPH: single graph, unique genes, merged edges
        # =================================================================
        gene_ids_np = self.gene_index.cpu().numpy()

        # Unique gene IDs (sorted for determinism) and reverse mapping
        unique_gene_ids = sorted(set(int(g) for g in gene_ids_np))
        gene_to_unified = {g: i for i, g in enumerate(unique_gene_ids)}
        self.n_unique_nodes = len(unique_gene_ids)
        # unified_gene_index[j] = expression-vector index for unified node j
        self.unified_gene_index = torch.tensor(unique_gene_ids, dtype=torch.long, device=device)

        # Per-pathway membership in the unified graph
        # pathway_unified_nodes[i] = LongTensor of unified node IDs for pathway i
        pw_unified_nodes = []
        for i in range(self.n_pathways):
            start, end = int(offsets[i]), int(offsets[i + 1])
            pw_genes = gene_ids_np[start:end]
            unified_ids = sorted(set(gene_to_unified[int(g)] for g in pw_genes))
            pw_unified_nodes.append(torch.tensor(unified_ids, dtype=torch.long, device=device))
        self.pathway_unified_nodes = pw_unified_nodes

        # Merge edges from all pathway subgraphs (deduplicate)
        unified_edge_set = set()
        for i, name in enumerate(pathway_names):
            sg = pathway_subgraphs[name]
            start = int(offsets[i])
            local_to_gene = gene_ids_np[start:start + int(sg['n_nodes'])]
            ei = sg['edge_index']
            if not torch.is_tensor(ei):
                ei = torch.as_tensor(ei, dtype=torch.long)
            for e_idx in range(ei.size(1)):
                src_gene = int(local_to_gene[int(ei[0, e_idx])])
                dst_gene = int(local_to_gene[int(ei[1, e_idx])])
                unified_edge_set.add((gene_to_unified[src_gene],
                                      gene_to_unified[dst_gene]))

        if unified_edge_set:
            src_list, dst_list = zip(*unified_edge_set)
            self.unified_edge_index = torch.tensor(
                [list(src_list), list(dst_list)], dtype=torch.long, device=device)
        else:
            self.unified_edge_index = torch.zeros((2, 0), dtype=torch.long, device=device)

        # First-owner mapping: for each unified gene, the position in the
        # concatenated perturbed_full (with duplicates) where the first pathway's
        # perturbation lives.  Enables: unified = perturbed_full[:, owner_global_pos]
        gene_ownership = {}  # gene_id -> global position in concatenated node list
        for i in range(self.n_pathways):
            start, end = int(offsets[i]), int(offsets[i + 1])
            for global_pos in range(start, end):
                gene_id = int(gene_ids_np[global_pos])
                if gene_id not in gene_ownership:
                    gene_ownership[gene_id] = global_pos  # first pathway wins

        owner_global_positions = [gene_ownership[g] for g in unique_gene_ids]
        self.owner_global_pos = torch.tensor(
            owner_global_positions, dtype=torch.long, device=device)

        n_dupes = self.total_nodes - self.n_unique_nodes
        print(f"[pathway_graph] Unified PPI: {self.n_unique_nodes} unique genes "
              f"({n_dupes} duplicates removed), "
              f"{self.unified_edge_index.size(1)} merged edges")

    def to(self, device):
        # Per-pathway batched graph
        self.gene_index = self.gene_index.to(device)
        self.edge_index = self.edge_index.to(device)
        self.edge_weight = self.edge_weight.to(device)
        self.pathway_of_node = self.pathway_of_node.to(device)
        # Unified PPI graph
        self.unified_gene_index = self.unified_gene_index.to(device)
        self.unified_edge_index = self.unified_edge_index.to(device)
        self.owner_global_pos = self.owner_global_pos.to(device)
        self.pathway_unified_nodes = [t.to(device) for t in self.pathway_unified_nodes]
        return self

    def gather_gene_expr(self, gene_expr: torch.Tensor) -> torch.Tensor:
        """
        gene_expr: [batch, 10560] (or [batch, 10560, n_feat] flattened to 2D beforehand)
        returns:   [batch, total_nodes]  -- gene expression value at each pathway-subgraph node
        """
        return gene_expr[:, self.gene_index]

    def batch_vector(self, batch_size: int) -> torch.Tensor:
        """Standard PyG-style batch index: for `batch_size` repeats of this fixed graph,
        returns [batch_size * total_nodes] mapping each node to its sample index."""
        return torch.arange(batch_size, device=self.gene_index.device).repeat_interleave(self.total_nodes)

    def tiled_edge_index(self, batch_size: int) -> torch.Tensor:
        """Replicate edge_index for `batch_size` disjoint copies (standard PyG batching)."""
        reps = torch.arange(batch_size, device=self.edge_index.device).view(-1, 1, 1) * self.total_nodes
        tiled = self.edge_index.unsqueeze(0) + reps  # [batch, 2, E]
        return tiled.permute(1, 0, 2).reshape(2, -1)

    def tiled_edge_weight(self, batch_size: int) -> torch.Tensor:
        return self.edge_weight.repeat(batch_size)

    def tiled_unified_edge_index(self, batch_size: int) -> torch.Tensor:
        """Replicate unified_edge_index for `batch_size` disjoint copies."""
        reps = (torch.arange(batch_size, device=self.unified_edge_index.device)
                .view(-1, 1, 1) * self.n_unique_nodes)
        tiled = self.unified_edge_index.unsqueeze(0) + reps  # [batch, 2, E]
        return tiled.permute(1, 0, 2).reshape(2, -1)


def load_canonical_gene_sets(path: str) -> dict:
    """
    Loads an optional reference file mapping pathway_name -> canonical gene set, used only
    to compute coverage_ratio (measured / canonical) in PathwayGraphBatch.

    Supports two formats, auto-detected by file extension:
      - .pkl / .pickle: a pickled dict {pathway_name: array/list of gene symbols}, e.g. the
        pathways.pkl file used to originally generate pathway_subgraphs.pt. This is the
        expected/preferred format when you have the original pathway definitions.
      - .json: {"HALLMARK_ANGIOGENESIS": 36, ...}                      (just the canonical count)
               {"HALLMARK_ANGIOGENESIS": ["VEGFA", "FLT1", ...], ...}  (full canonical gene list)

    If you have a .gmt file (the standard MSigDB format) instead, convert it first, e.g.:
        gene_sets = {}
        with open("h.all.v2024.1.Hs.symbols.gmt") as f:
            for line in f:
                parts = line.strip().split("\t")
                gene_sets[parts[0]] = parts[2:]  # name, description, genes...
        json.dump(gene_sets, open("canonical_gene_sets.json", "w"))
    """
    if path.endswith('.pkl') or path.endswith('.pickle'):
        import pickle
        with open(path, 'rb') as f:
            return pickle.load(f)
    with open(path, 'r') as f:
        return json.load(f)
