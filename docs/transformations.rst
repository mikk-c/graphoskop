Transformations
===============

.. automodule:: graphoskop.transformations
   :no-members:

*Atlas:* simple graphs without self loops and parallel edges, Section 6.1 (Simple Graphs); directed
graphs, Section 6.2 (Directed Graphs); connected components, Section 10.4 (Connected Components);
induced subgraphs, Section 29.1 (Induced); ego networks, Section 30.1 (Ego Networks).

.. code-block:: python

   import numpy as np
   import graphoskop as gsk

   net = gsk.load_network("trust.tsv", directed = True)          # columns weight, sign
   und = gsk.to_undirected(net)                                    # weights summed: A + A^T
   und = gsk.to_undirected(net, combine = "max", disagree = "positive")
   core = gsk.remove_isolates(net)                                 # nodes without edges dropped
   giant = gsk.largest_component(net)                              # the largest (weakly) connected component
   clean = gsk.remove_isolates(gsk.remove_self_loops(net))         # no self loops, then no isolates
   simple = gsk.remove_parallel_edges(net)                         # one edge per pair (per direction)
   sub = gsk.subgraph(net, ["alice", "bob", "carol"])              # induced subgraph
   ego = gsk.ego_network(net, "alice")                             # alice, her neighbors, their edges
   alters = gsk.ego_network(net, "alice", include_ego = False)     # without alice and her edges
   scc = gsk.to_strongly_connected(net)                            # one component per strongly connected component
   rev = gsk.flip_edge_direction(net)                              # all edges reversed: A^T
   rev = gsk.flip_edge_direction(net, ("alice", "bob"))            # only alice -> bob, now bob -> alice
   same = gsk.reorder_nodes(other, np.concatenate(net.node_ids))   # other's nodes in the order of net's

Nodes and edges are added or removed one at a time, from any iterable, or from a
:class:`pandas.DataFrame` table. Missing attributes are NaN, except edge weights, which default to 1.

.. code-block:: python

   import pandas as pd

   net = gsk.add_nodes(net, "dave")                                # node attributes NaN
   net = gsk.add_nodes(net, pd.DataFrame({"id": ["erin"], "age": [41]}))
   net = gsk.add_edges(net, [("alice", "dave"), ("dave", "frank")])   # weight 1, frank added
   net = gsk.add_edges(net, pd.DataFrame({"source": ["bob"], "target": ["erin"], "weight": [2.5]}))
   net = gsk.remove_edges(net, ("alice", "bob"))                   # all edges between them
   net = gsk.remove_nodes(net, ["carol", "dave"])                  # with their edges

See also :func:`~graphoskop.layer_network` and :func:`~graphoskop.aggregate_network` for multilayer
networks, and :func:`~graphoskop.signed_network`.

.. autofunction:: graphoskop.ego_network

.. autofunction:: graphoskop.flip_edge_direction

.. autofunction:: graphoskop.largest_component

.. autofunction:: graphoskop.remove_isolates

.. autofunction:: graphoskop.remove_parallel_edges

.. autofunction:: graphoskop.remove_self_loops

.. autofunction:: graphoskop.reorder_nodes

.. autofunction:: graphoskop.subgraph

.. autofunction:: graphoskop.to_strongly_connected

.. autofunction:: graphoskop.to_undirected

Adding and removing nodes and edges
-----------------------------------

.. autofunction:: graphoskop.add_edges

.. autofunction:: graphoskop.add_nodes

.. autofunction:: graphoskop.remove_edges

.. autofunction:: graphoskop.remove_nodes

Collapsing nodes
----------------

*Atlas:* Section 46.1 (Aggregation); the condensation of a directed network, Section 33.2 (Cycles).

:func:`quotient_network` collapses sets of nodes into single nodes, merging the edges between them;
:func:`network_condensation` collapses the strongly connected components of a directed network,
giving a directed acyclic graph.

.. code-block:: python

   blocks = gsk.quotient_network(net, [{"alice", "bob"}, {"carol", "dave"}])   # nodes 0 and 1
   blocks = gsk.quotient_network(net, [{"alice", "bob"}], self_loops = False)
   dag = gsk.network_condensation(net)   # node i: i-th strongly connected component

.. autofunction:: graphoskop.network_condensation

.. autofunction:: graphoskop.quotient_network

Combining networks
------------------

Set operations on the edges of two networks with the same node ids, in any order and with any
nodes missing from either: two edges are the same if they join the same two nodes. Attributes come
from the first network, completed by the second, except in the sum, which adds up the numeric
attributes of the edges in both.

.. code-block:: python

   both = gsk.network_union(week1, week2)            # edges of either
   total = gsk.network_sum(week1, week2)             # edges of either, weights of both added up
   gone = gsk.network_difference(week1, week2)       # edges of week1 not in week2
   kept = gsk.network_intersection(week1, week2)     # edges of week1 also in week2

.. autofunction:: graphoskop.network_difference

.. autofunction:: graphoskop.network_intersection

.. autofunction:: graphoskop.network_sum

.. autofunction:: graphoskop.network_union

Line graphs
-----------

*Atlas:* Section 6.1 (Simple Graphs); link communities, found on line graphs, Section 38.5
(Clustering Links).

:func:`line_graph` makes the edges of a network the nodes of a new one, joined when the edges share
a node (in directed networks, when one edge ends where the other starts). Hypergraphs and
simplicial complexes give the line graph of their hyperedges or facets, joined when they share
nodes; the number of shared nodes is the edge attribute ``shared``.

.. code-block:: python

   lg = gsk.line_graph(net)                                # nodes: the edges of net, with source and target
   gsk.degree(lg)                                          # how many edges each edge touches

.. autofunction:: graphoskop.line_graph

Complement
----------

*Atlas:* Section 6.1 (Simple Graphs).

:func:`complement` keeps the nodes and inverts the edges: the pairs of nodes that are joined are
not, and those that are not are (in bipartite networks, the pairs of nodes of different types).
The complement of a sparse network is dense, so it is refused beyond ``max_edges`` edges.

.. code-block:: python

   comp = gsk.complement(net)
   gsk.complement(net, self_loops = True)                  # every node also gets a self loop

.. autofunction:: graphoskop.complement

Higher-order networks
---------------------

*Atlas:* Section 7.3 (Many-to-Many Relationships).

:func:`clique_promotion` turns the maximal cliques of a network into the facets of a simplicial
complex (its clique complex) or into hyperedges; :func:`clique_expansion` goes back, from a
hypergraph or a simplicial complex to the network of the nodes sharing a hyperedge or a facet (for
a simplicial complex, its 1-skeleton). See :doc:`higher_order`.

.. code-block:: python

   sc = gsk.clique_promotion(net)                          # simplicial complex
   hg = gsk.clique_promotion(net, kind = "hypergraph")
   back = gsk.clique_expansion(sc)                         # the edges of net, weighted by facets

.. autofunction:: graphoskop.clique_expansion

.. autofunction:: graphoskop.clique_promotion
