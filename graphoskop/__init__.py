"""
Graphoskop: analysis of networks and of vectors defined on their nodes.

All public functions and classes are available at the top level of the package.

Quick start, with an edge list ``edges.tsv``::

   source   target   weight
   alice    bob      1.5
   bob      carol    2.0

and a node table ``nodes.tsv``::

   id       age   height   city
   alice    34    170      Rome
   carol    29    165      Oslo

.. code-block:: python

   import graphoskop as gsk

   net = gsk.load_network("edges.tsv", "nodes.tsv")
   g = net.components[0]      # largest weakly connected component
   g.edge_index               # edges, internal node ids
   g.edge_attr                # weight, one row per edge
   g.node_attr                # age and height (numeric), one row per node
   net.qualitative_node_attr  # city (qualitative), always in CPU memory
   net.node_map["alice"]      # (component, index)

Networks are read from and written to the files of other programs, and converted to and from
NetworkX, igraph and graph-tool (see :doc:`formats`). They are turned into other networks:
undirected, without self loops or parallel edges, restricted to a component, a set of nodes or an
ego network, with nodes and edges added or removed, with the nodes in a given order (e.g. that of
another network), collapsed into groups, combined with another network (union, sum, difference,
intersection), or made into line graphs and complements (see :doc:`transformations`).

Multilayer networks are loaded with ``multilayer = True`` from an edge list with a ``layer``
column; nodes are then copies ``(entity, layer)`` (see :doc:`multilayer`). Signed networks carry
a +1 / -1 sign on their edges, built from a positive and a negative layer or by thresholding a
weight (see :doc:`signed`). Hypergraphs and simplicial complexes, interactions among any number of
nodes, are loaded with :func:`load_hypergraph` and :func:`load_simplicial_complex` and stored as
incidence graphs; functions say whether they support them (see :doc:`higher_order`). Laplacians of
all these networks (signed ones included: opposing, repelling, magnetic signed and sign-magnetic),
their pseudoinverses and Laplacian solvers run on the device of the network (see
:doc:`laplacians`).

Simple properties of networks are degrees and their distributions (with power law fits),
reciprocity and connected components, random walks (stationary distributions, hitting times,
effective resistances), density, clustering coefficients, cliques, independent sets and graph
coloring (see :doc:`network_statistics`).

Shortest paths are found from one or all nodes, and networks explored by breadth first and depth
first search (see :doc:`shortest_paths`); centralities rank nodes and edges by their paths, walks
and neighbors (see :doc:`centrality`), and equivalences tell how far two nodes have the same role
(see :doc:`equivalence`).

Synthetic networks come from generators, which can also randomize an existing network, keeping
its nodes and their attributes, or, with neural generators such as GraphRNN, learn to produce
networks like observed ones (see :doc:`generators`). A statistic of a network is tested against
such null models, edge swaps, or exponential random graph models, with node attributes and dyadic
covariates, of ties or of counts on the edges, written and fitted as in R's ``ergm`` and
``ergm.count`` packages (see :doc:`ergm`).

Epidemics spread on networks with compartmental models (SI, SIS, SIR), by simple or complex
contagion, simulated in parallel runs (see :doc:`epidemics`). The robustness of a network to node
or edge failures and attacks, another percolation process, and cascades of failures driven by
loads and capacities are in :doc:`robustness`.

Link prediction hides some edges of a network and scores the hidden pairs, and as many
unconnected ones, from the rest of the network (see :doc:`link_prediction`).

Bipartite networks are projected onto one of their node types, connecting the nodes sharing
neighbors or, optionally, all pairs of nodes (see :doc:`bipartite_projections`), and weighted
networks reduced to their backbones, the edges stronger than expected (see :doc:`backboning`).
Network error correction does both jobs of cleaning observed networks, finding
spurious and missing edges, with the nested stochastic blockmodel (see :doc:`error_correction`).

Assortativity measures how much nodes link to nodes with similar degrees or attributes (see
:doc:`assortativity`). Core-periphery structures, a dense core of nodes and a sparse periphery
attached to it, are fit with the discrete and continuous models of Borgatti and Everett and the
model of Rombach et al., and nestedness is measured in bipartite networks (see
:doc:`core_periphery`). Hierarchy measures tell how far directed networks are organized in levels
(see :doc:`hierarchy`). Simplicial complexes have generalized degrees, holes and signals on their
simplices, and on them and on hypergraphs contagion spreads through groups of nodes; higher-order
dependencies in paths (where
one goes next depends on where one came from) are kept in an ordinary directed network by
:func:`higher_order_dependency_network` and :func:`memory_network` (see
:doc:`high_order_dynamics`). Oscillators coupled on the nodes of a network, or on the edges and
triangles of a simplicial complex, synchronize with the Kuramoto model and its higher-order
versions (see :doc:`synchronization`).

Communities are found by fitting stochastic blockmodels, by Infomap, label propagation, Leiden
and hierarchical random graphs, overlapping ones by BigCLAM, DEMON, OSLOM and link communities;
the quality of partitions is measured, and partitions compared with each other (see
:doc:`communities`).

Isomorphism tests tell whether two networks are the same up to a relabeling of their nodes, and
whether a network contains another one, exactly (a compiled parallel search) or approximately
(Weisfeiler-Leman color refinement and candidate filtering on tensors; see :doc:`isomorphism`).
Frequent subgraph mining finds the labeled patterns that occur in many components of a network,
or many times in a single network (minimum image based support), with gSpan, and the association
rules between patterns that differ by one edge (see :doc:`frequent_subgraphs`). Node2vec,
Laplacian eigenmaps and locally linear embeddings give every node a vector from the structure
alone, struc2vec one that reflects its structural role, metapath2vec one from walks along chains
of node types, and DiffPool every graph; graph neural networks predict a node attribute from the
others and the network, with the layers of PyTorch Geometric (GCN, GraphSAGE, GAT and GATv2), in
one call that prepares the features, splits the nodes, trains and scores; graph autoencoders (GAE
and VGAE) learn node vectors from the attributes and the edges without a target (see :doc:`gnn`).

Vectors defined on the nodes are compared by the generalized Euclidean distance and other
distances that account for the network (also signed, through the signed Laplacians), their
variance, correlation and entropy are measured on it, and they are expanded on the graph Fourier
basis (see :doc:`node_vector_analysis`).

Layouts place the nodes in the plane or in space to draw the network, storing the positions as node
attributes ``pos_x``, ``pos_y`` (and ``pos_z``); the circular and grid layouts make sectors and
blocks of groups (nested for hierarchical groups), and the matrix layout orders the rows and
columns of adjacency matrices (independently in bipartite networks); the hierarchical layout draws
layers (directed acyclic networks, trees), top-down or radially; the force-directed layout keeps
groups of densely connected nodes together; UMAP lays out node attributes, node embeddings or the
adjacency matrix; any layout can be mirrored, rotated and zoomed, and its overlaps removed, also
for nodes of different sizes, and its edges bundled along a hierarchy of groups (see
:doc:`layouts`).

A graphical interface, in the ``gui`` folder of the source tree, draws networks and runs the
library on them (see :doc:`gui`). Long computations show a progress bar with the time left, at no
measurable cost (see :ref:`progress-bars`).
"""

from importlib.metadata import version, PackageNotFoundError

from .network import BIPARTITE, LAYER, Network, Hyperedge, Simplex, load_network, save_network, load_pickled_network, load_matrix, save_matrix, correlation_network
from .formats import FORMATS, VISUAL_ATTRIBUTES, read_network, write_network, from_networkx, from_igraph, from_graph_tool, to_networkx, to_igraph, to_graph_tool
from .higher_order import load_hypergraph, load_simplicial_complex, incidence_network, clique_expansion, generalized_degree, incidence_number, is_uniform, is_pure, is_pseudomanifold, hypergraph_walk_network, boundary_matrix, hodge_laplacian, simplicial_random_walk, betti_numbers, euler_characteristic, hodge_decomposition, simplicial_fourier_basis, simplicial_fourier_transform, inverse_simplicial_fourier_transform, set_hypergraph_route
from .multilayer import layer_network, aggregate_network
from .transformations import to_undirected, remove_isolates, largest_component, remove_self_loops, remove_parallel_edges, subgraph, ego_network, to_strongly_connected, add_nodes, add_edges, remove_nodes, remove_edges, flip_edge_direction, reorder_nodes, network_union, network_sum, network_difference, network_intersection, quotient_network, network_condensation, clique_promotion, line_graph, complement
from .signed import SIGN, signed_network, signed_adjacency, structural_balance, signed_triangle_counts, signed_clustering, SIGNED_CLUSTERING
from .utils import laplacian, laplacian_pinv, laplacian_solver, stationary_distribution, effective_resistance, hitting_time, fundamental_matrix
from .shortest_paths import shortest_path, shortest_path_length, single_source_shortest_paths, single_source_shortest_path_lengths, all_pairs_shortest_paths, all_pairs_shortest_path_lengths, shortest_path_length_distribution, diameter
from .communities import modularity, codelength, conductance, internal_density, out_degree_fraction
from .communities import normalized_mutual_information, adjusted_mutual_information, adjusted_rand_index
from .communities import maximal_cliques, bigclam_communities, block_model_communities, hierarchical_random_graph_communities, infomap_communities
from .communities import community_tree, demon_communities, hierarchical_link_communities, line_graph_communities, oslom_communities
from .communities import label_propagation_communities, leiden_communities
from .core_periphery import discrete_core_periphery, continuous_core_periphery, rombach_core_periphery, nestedness, nestedness_isocline
from .coloring import graph_coloring, maximum_independent_set
from .exploration import bfs, dfs, random_walk, metropolis_hastings_random_walk
from .centrality import closeness_centrality, harmonic_centrality, betweenness_centrality, edge_betweenness_centrality, flow_centrality, reach_centrality, eigenvector_centrality, pagerank, katz_centrality, alpha_centrality, hits, k_core_centrality, springrank, centralization, node_edge_centrality
from .hierarchy import global_reach_centrality, flow_hierarchy, arborescence_hierarchy, agony_hierarchy
from .isomorphism import is_isomorphic, isomorphisms
from .gnn import gcn, mlp, graphsage, gat, gatv2, hgnn, scnn, gae, vgae, node2vec, laplacian_eigenmaps, locally_linear_embedding, diffpool, struc2vec, metapath2vec
from .neural_generators import graphrnn, GraphRNNFit
from .progress import set_progress
from .frequent_subgraphs import transactional_graph_mining, single_graph_mining, graph_association_rules
from .equivalence import structural_equivalence, automorphic_equivalence, pairwise_structural_equivalence, pairwise_automorphic_equivalence, regular_equivalence, pairwise_regular_equivalence, path_regular_equivalence, pairwise_path_regular_equivalence
from .network_statistics import connected_components_count, connected_components_nodes, degree, average_degree, degree_power_law, degree_centralization, hyperedge_size, density, reciprocity, average_shortest_path_length, local_clustering, global_clustering, average_clustering, assortativity, local_triangle_closure, global_triangle_closure, two_node_clustering
from .backboning import noise_corrected, convex_skeleton, disparity_filter, polya_filter, doubly_stochastic, high_salience_skeleton, extract_backbone, threshold_filter, test_bb_thresholds, find_bb_thresholds, spanning_tree, maximally_filtered_graph, triangulated_filtered_graph
from .bipartite_projections import simple_count_projection, hist_intersection_projection, hyperbolic_projection, resource_allocation_projection, random_walk_projection, cosine_similarity_projection, pearson_correlation_projection, inverse_euclidean_projection
from .generators import chain_graph, gnm_random_graph, gnp_random_graph, configuration_model, edge_swap, kronecker_graph, geometric_graph, caveman_graph, watts_strogatz_graph, barabasi_albert_graph, link_selection_graph, copying_graph, holme_kim_graph, planted_partition_graph, stochastic_block_model, degree_corrected_block_model, mixed_membership_block_model, nested_block_model, girvan_newman_graph, lfr_benchmark_graph, randomization_test, growing_manifold, simplicial_configuration_model, hypergraph_configuration_model
from .ergms import ergm, ergm_statistics, ERGMFit
from .epidemics import si_model, sis_model, sir_model, complex_si_model, complex_sis_model, complex_sir_model, complex_nonprogressive_model, higher_order_si_model, higher_order_sis_model, higher_order_sir_model
from .robustness import node_removal, edge_removal, cascade_failures
from .higher_order_dependencies import higher_order_dependency_network, memory_network, first_order_values
from .synchronization import kuramoto_model, simplicial_kuramoto_model, node_link_kuramoto_model
from .error_correction import fit_nested_block_model, measured_network_correction, uncertain_network_correction
from .link_prediction import association_rules_lp, embedding_lp, link_prediction_split, preferential_attachment_lp, common_neighbors_lp, common_neighbors_jaccard_lp, adamic_adar_lp, resource_allocation_lp, car_index_lp, mutual_information_index_lp, local_random_walk_lp, simrank_lp, vertex_similarity_lp, hierarchical_random_graph_lp, block_model_reliability_lp, ensemble_link_prediction, link_prediction_evaluation, link_prediction_sign_evaluation
from .layouts import circular_layout, force_directed_layout, grid_layout, hierarchical_layout, matrix_layout, umap_layout, mirror_layout, rotate_layout, scale_layout, remove_overlaps, bundle_edges, route_edges
from .node_vector_analysis import generalized_euclidean, pairwise_generalized_euclidean, network_correlation, pairwise_network_correlation, network_variance, network_entropy, graph_fourier_basis, graph_fourier_transform, inverse_graph_fourier_transform, earth_movers_distance, annihilation_distance

try:
   __version__ = version("graphoskop")
except PackageNotFoundError:
   __version__ = "unknown"

__all__ = ["BIPARTITE", "LAYER", "Network", "Hyperedge", "Simplex", "load_network", "save_network",
           "load_pickled_network", "load_matrix", "save_matrix", "correlation_network", "FORMATS", "VISUAL_ATTRIBUTES",
           "read_network", "write_network", "from_networkx", "from_igraph", "from_graph_tool",
           "to_networkx", "to_igraph", "to_graph_tool", "load_hypergraph",
           "load_simplicial_complex", "incidence_network", "clique_expansion", "generalized_degree",
           "incidence_number", "is_uniform", "is_pure", "is_pseudomanifold",
           "hypergraph_walk_network", "boundary_matrix", "hodge_laplacian",
           "simplicial_random_walk", "betti_numbers", "euler_characteristic", "hodge_decomposition",
           "simplicial_fourier_basis", "simplicial_fourier_transform",
           "inverse_simplicial_fourier_transform", "layer_network", "aggregate_network",
           "to_undirected", "remove_isolates", "largest_component", "remove_self_loops",
           "remove_parallel_edges", "subgraph", "ego_network", "to_strongly_connected", "add_nodes",
           "add_edges", "remove_nodes", "remove_edges", "flip_edge_direction", "reorder_nodes",
           "network_union", "network_sum", "network_difference", "network_intersection", "quotient_network", "network_condensation",
           "clique_promotion", "line_graph", "complement", "SIGN", "signed_network", "signed_adjacency", "structural_balance",
           "signed_triangle_counts", "signed_clustering", "SIGNED_CLUSTERING", "laplacian", "laplacian_pinv", "laplacian_solver",
           "stationary_distribution", "effective_resistance", "hitting_time", "fundamental_matrix",
           "shortest_path", "shortest_path_length", "single_source_shortest_paths",
           "single_source_shortest_path_lengths", "all_pairs_shortest_paths",
           "all_pairs_shortest_path_lengths", "shortest_path_length_distribution", "diameter",
           "modularity", "codelength", "conductance", "internal_density", "out_degree_fraction",
           "normalized_mutual_information", "adjusted_mutual_information", "adjusted_rand_index",
           "maximal_cliques", "bigclam_communities", "block_model_communities", "demon_communities",
           "hierarchical_link_communities", "hierarchical_random_graph_communities",
           "infomap_communities", "label_propagation_communities", "leiden_communities",
           "line_graph_communities", "oslom_communities", "community_tree", "discrete_core_periphery",
           "continuous_core_periphery", "rombach_core_periphery", "nestedness",
           "nestedness_isocline", "graph_coloring", "maximum_independent_set", "bfs", "dfs",
           "random_walk", "metropolis_hastings_random_walk", "closeness_centrality",
           "harmonic_centrality", "betweenness_centrality", "edge_betweenness_centrality",
           "flow_centrality", "reach_centrality", "eigenvector_centrality", "pagerank",
           "katz_centrality", "alpha_centrality", "hits", "k_core_centrality", "springrank",
           "centralization", "global_reach_centrality", "flow_hierarchy", "arborescence_hierarchy",
           "agony_hierarchy", "structural_equivalence", "automorphic_equivalence",
           "pairwise_structural_equivalence", "pairwise_automorphic_equivalence",
           "regular_equivalence", "pairwise_regular_equivalence", "path_regular_equivalence",
           "pairwise_path_regular_equivalence", "is_isomorphic", "isomorphisms",
           "transactional_graph_mining", "single_graph_mining", "graph_association_rules", "gcn",
           "graphsage", "gat", "gatv2", "mlp", "gae", "vgae", "node2vec", "laplacian_eigenmaps",
           "locally_linear_embedding", "diffpool", "struc2vec", "metapath2vec", "set_progress",
           "connected_components_count", "connected_components_nodes", "degree", "average_degree",
           "degree_power_law", "degree_centralization", "hyperedge_size", "density", "reciprocity",
           "average_shortest_path_length", "local_clustering", "global_clustering",
           "average_clustering", "assortativity", "noise_corrected", "convex_skeleton",
           "disparity_filter", "polya_filter", "doubly_stochastic", "high_salience_skeleton",
           "extract_backbone", "threshold_filter", "test_bb_thresholds", "find_bb_thresholds", "spanning_tree",
           "maximally_filtered_graph", "triangulated_filtered_graph", "simple_count_projection",
           "hist_intersection_projection", "hyperbolic_projection",
           "resource_allocation_projection", "random_walk_projection",
           "cosine_similarity_projection", "pearson_correlation_projection",
           "inverse_euclidean_projection", "chain_graph", "gnm_random_graph", "gnp_random_graph",
           "configuration_model", "edge_swap", "kronecker_graph", "geometric_graph",
           "caveman_graph", "watts_strogatz_graph", "barabasi_albert_graph", "link_selection_graph",
           "copying_graph", "holme_kim_graph", "planted_partition_graph", "stochastic_block_model",
           "degree_corrected_block_model", "mixed_membership_block_model", "nested_block_model",
           "girvan_newman_graph", "lfr_benchmark_graph", "randomization_test", "growing_manifold",
           "simplicial_configuration_model", "graphrnn", "GraphRNNFit", "ergm", "ergm_statistics",
           "ERGMFit", "si_model", "sis_model", "sir_model", "complex_si_model", "complex_sis_model",
           "complex_sir_model", "complex_nonprogressive_model", "node_removal", "edge_removal",
           "cascade_failures", "link_prediction_split", "association_rules_lp", "embedding_lp",
           "preferential_attachment_lp", "common_neighbors_lp", "common_neighbors_jaccard_lp",
           "adamic_adar_lp", "resource_allocation_lp", "car_index_lp",
           "mutual_information_index_lp", "local_random_walk_lp", "simrank_lp",
           "vertex_similarity_lp", "hierarchical_random_graph_lp", "block_model_reliability_lp",
           "ensemble_link_prediction", "link_prediction_evaluation",
           "link_prediction_sign_evaluation", "generalized_euclidean",
           "pairwise_generalized_euclidean", "network_correlation", "pairwise_network_correlation",
           "graph_fourier_basis", "graph_fourier_transform", "inverse_graph_fourier_transform",
           "earth_movers_distance", "annihilation_distance", "network_variance", "network_entropy",
           "fit_nested_block_model", "measured_network_correction", "uncertain_network_correction",
           "kuramoto_model", "simplicial_kuramoto_model", "node_link_kuramoto_model",
           "higher_order_si_model", "higher_order_sis_model", "higher_order_sir_model", "hgnn",
           "scnn", "set_hypergraph_route", "hypergraph_configuration_model", "node_edge_centrality",
           "local_triangle_closure", "global_triangle_closure", "two_node_clustering",
           "higher_order_dependency_network", "memory_network", "first_order_values",
           "force_directed_layout", "umap_layout", "circular_layout", "hierarchical_layout",
           "grid_layout", "mirror_layout", "rotate_layout", "scale_layout", "remove_overlaps",
           "matrix_layout", "bundle_edges", "route_edges"]
