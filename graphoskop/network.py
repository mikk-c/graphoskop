"""
Network container, loading of networks from edge list and node attribute tables or from
(bi)adjacency matrices, conversion back to tables and matrices, and saving to disk.

Node attributes are either numeric or qualitative. Numeric attributes are stored in the
``node_attr`` tensor of each component, on the device of the network. Qualitative attributes
(strings, categories, any non-numeric value) are stored once for the whole network in
:attr:`Network.qualitative_node_attr`, a :class:`pandas.DataFrame` that always stays in CPU
memory, whatever the device.

Edge attributes are numeric or qualitative too, and are stored the same way: numeric ones in the
``edge_attr`` tensor of each component, on the device of the network; qualitative ones once for
the whole network in :attr:`Network.qualitative_edge_attr`, a :class:`pandas.DataFrame` of
categorical columns that always stays in CPU memory, with one row per edge as given in input (an
undirected edge once, although ``edge_index`` stores it in both directions).

A network loaded with ``bipartite = True`` has two node types, given by the mandatory node
attribute :data:`BIPARTITE`, and no edge between two nodes of the same type. A network loaded from
a rectangular matrix with :func:`load_matrix` is bipartite, with the types set from the rows and
the columns.

A network loaded with ``multilayer = True`` is stored as its supra-graph: every node is a copy of
an entity in one layer, with input id ``(entity, layer)``, and intra-layer edges, couplings
(interlayer edges between copies of the same entity) and other interlayer edges are all ordinary
edges (see :doc:`multilayer`).
"""

import contextlib
import ctypes
import warnings

import io

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from scipy.sparse.csgraph import connected_components
from torch_geometric.data import Data
from ._policy import _higher_order

#: Name of the node attribute holding the node type in bipartite networks.
BIPARTITE = "bipartite_type"

#: Default name of the edge table column holding the layer of each edge in multilayer networks.
LAYER = "layer"


class _HigherOrderId:
   """
   Base of the ids of hyperedges and simplices (see :doc:`higher_order`): objects of their own
   type, so that they never equal a node id.
   """
   __slots__ = ()


class Hyperedge(_HigherOrderId):
   """
   Id of a hyperedge: ``Hyperedge(label)`` never equals a node id, so a node ``3`` and the
   hyperedge ``Hyperedge(3)`` can coexist. Two hyperedges with the same label are the same
   hyperedge. Hyperedges without a label in input get their position, from 0.

   :param label: Any hashable value.
   :ivar label: The label.

   Example:

   .. code-block:: python

      import graphoskop as gsk

      net = gsk.load_hypergraph([["a", "b", "c"], ["b", "d"]])
      net.node_map[gsk.Hyperedge(1)]       # (component, index) of the second hyperedge
      gsk.Hyperedge(1).label               # 1
   """
   __slots__ = ("label",)

   def __init__(self, label):
      if isinstance(label, _HigherOrderId):
         raise ValueError(f"the label of a hyperedge cannot be a {type(label).__name__}")
      self.label = label

   def __eq__(self, other):
      return type(other) is Hyperedge and self.label == other.label

   def __hash__(self):
      return hash((Hyperedge, self.label))

   def __repr__(self):
      return f"Hyperedge({self.label!r})"

   def __reduce__(self):
      return Hyperedge, (self.label,)

   def _text(self):
      """
      The same id with its label as text, as read from files.
      """
      return Hyperedge(str(self.label))


class Simplex(_HigherOrderId):
   """
   Id of a simplex: the set of its nodes, so ``Simplex(["a", "b"]) == Simplex(("b", "a"))``. It
   never equals a node id. It names a facet (a maximal simplex, stored in the network) as well as
   any of its faces.

   :param members: Iterable of node ids (or a :class:`Simplex`), not empty.
   :ivar members: The node ids, as a :class:`frozenset`.
   :ivar dimension: Number of nodes minus one.
   :raises ValueError: If ``members`` is empty, or a string (give the nodes as a list).

   Example:

   .. code-block:: python

      import graphoskop as gsk

      net = gsk.load_simplicial_complex([["a", "b", "c"], ["c", "d"]])
      net.node_map[gsk.Simplex(["c", "d"])]   # (component, index) of the facet {c, d}
      gsk.Simplex(["a", "b", "c"]).dimension  # 2
   """
   __slots__ = ("members",)

   def __init__(self, members):
      if isinstance(members, str):
         raise ValueError(f"give the nodes of a simplex as a list, not as the string {members!r}")
      self.members = members.members if isinstance(members, Simplex) else frozenset(members)
      if not self.members:
         raise ValueError("a simplex needs at least one node")

   @property
   def dimension(self):
      return len(self.members) - 1

   def __eq__(self, other):
      return type(other) is Simplex and self.members == other.members

   def __hash__(self):
      return hash((Simplex, self.members))

   def __repr__(self):
      try:
         m = sorted(self.members)
      except TypeError:
         m = list(self.members)
      return f"Simplex({m!r})"

   def __reduce__(self):
      return Simplex, (tuple(self.members),)

   def _text(self):
      """
      The same id with its nodes as text, as read from files.
      """
      return Simplex(str(m) for m in self.members)

   @staticmethod
   def _of(members):
      """
      Simplex from a frozenset of node ids, without checks (for loaders: many simplices).
      """
      x = Simplex.__new__(Simplex)
      x.members = members
      return x


class Network:
   """
   A network split into its weakly connected components.

   Nodes are ordered network wide by component, then by index within the component: component
   ``c`` holds the positions ``node_offsets[c]`` to ``node_offsets[c + 1] - 1`` of this order. In
   bipartite networks, the nodes of type 0 come first in every component: node ``i`` of component
   ``c`` has type 0 if ``i < bipartite_split[c]``, type 1 otherwise. The biadjacency matrix of a
   component then has rows ``0`` to ``bipartite_split[c] - 1`` and columns
   ``bipartite_split[c]`` to ``n - 1``, and the attributes of each type are a slice of the node
   tables.

   :ivar components: One :class:`torch_geometric.data.Data` per weakly connected component,
      sorted by number of nodes in descending order (component 0 is the largest).
   :ivar node_map: Maps each input node id to its internal id ``(component, index)``.
   :ivar node_ids: For each component, the array of input node ids ordered by internal index.
   :ivar node_offsets: Position of the first node of each component in the network wide node
      order, followed by the number of nodes.
   :ivar node_attributes: Numeric node attribute names, in order of appearance in the node table;
      position ``j`` is column ``j`` of ``node_attr``.
   :ivar qualitative_node_attributes: Qualitative node attribute names, in order of appearance in
      the node table. A name is never in both lists.
   :ivar qualitative_node_attr: Qualitative node attributes, in CPU memory. In wide format, one
      categorical column per attribute and one row per node, in the network wide node order. In
      long format, columns ``node`` (position in the network wide node order), ``attribute`` and
      ``value`` (both categorical), one row per stored value.
   :ivar node_format: ``"wide"`` or ``"long"``, the format of the node table.
   :ivar edge_attributes: Numeric edge attribute names; position ``j`` is column ``j`` of ``edge_attr``.
   :ivar qualitative_edge_attributes: Qualitative edge attribute names, in order of appearance. A
      name is never in both lists.
   :ivar qualitative_edge_attr: Qualitative edge attributes, in CPU memory (``None`` if there are
      none): one categorical column per attribute and one row per input edge, in the network wide edge order: component by
      component, and within a component in the order of the input edges (the first columns of
      ``edge_index``; in undirected networks the reverse copies that follow them share the rows of
      their edges).
   :ivar directed: Whether the edges are directed.
   :ivar network_attributes: Values of the network as a whole (its network attributes), by name: a
      dictionary, empty at first, which the user fills (e.g.
      ``net.network_attributes["flow_hierarchy"] = gsk.flow_hierarchy(net)``). It belongs to this
      network object: networks made from it by other functions start with an empty one.
   :ivar bipartite_labels: In bipartite networks, the values of :data:`BIPARTITE` of type 0 and
      type 1, in this order (sorted); ``None`` otherwise.
   :ivar bipartite_split: In bipartite networks, the number of nodes of type 0 of each component;
      ``None`` otherwise.
   :ivar layer_labels: In multilayer networks, the layers in their order (sorted, or as given to
      :func:`load_network`); ``None`` otherwise. Each component then also has the int64 tensors
      ``layer`` (position of the layer of each node in ``layer_labels``) and ``entity`` (position
      of its entity in ``entity_ids``), on its device. Within each component, nodes are sorted by
      layer (by type first, then by layer, in bipartite networks).
   :ivar entity_ids: In multilayer networks, the input ids of the entities; ``None`` otherwise.
   :ivar entity_map: In multilayer networks, maps each entity to the list of the internal ids
      ``(component, index)`` of its copies, in layer order; ``None`` otherwise.
   :ivar higher_order: ``"hypergraph"`` or ``"simplicial"`` for hypergraphs and simplicial
      complexes, ``None`` otherwise (see :doc:`higher_order`). They are stored as bipartite
      networks of nodes (type 0, first in every component) and hyperedges or facets (type 1, ids
      :class:`Hyperedge` or :class:`Simplex`); :meth:`number_of_nodes` and
      :meth:`get_node_attribute` then cover the nodes only, and :meth:`edges` gives the
      memberships.

   Example, reading and setting attributes by name:

   .. code-block:: python

      age = net.get_node_attribute("age")             # vector over the nodes of component 0
      city = net.get_node_attribute("city")           # qualitative: NumPy array, on the CPU
      c, i = net.node_map["alice"]
      age_alice = net.get_node_attribute("age", c)[i]
      w = net.get_edge_attribute("weight")            # vector over the edges of component 0
      w_ab = net.get_edge_attribute("weight", edge = ("alice", "bob"))   # one edge, None if absent
      net.set_edge_attribute("log_weight", w.log())   # new attribute, NaN in other components
      kind = net.get_edge_attribute("kind")           # qualitative: NumPy array, on the CPU
      net.set_edge_attribute("tie", ["strong"] * len(kind))   # new qualitative attribute
      net.set_node_attribute("age", [a + 1 for a in net.get_node_attribute("age", None)], None)
      net.set_node_attribute("group", ["a"] * net.number_of_nodes(0))   # new qualitative attribute
      net.remove_node_attribute("group")              # gone from all nodes
      net.remove_edge_attribute("log_weight")         # gone from all edges
      net.number_of_nodes(), net.number_of_edges(), net.number_of_components()
   """

   qualitative_edge_attributes = ()   # defaults of networks pickled before 0.11.2
   qualitative_edge_attr = None
   higher_order = None   # before 0.12.0
   _simplex_attr = None   # before 0.12.6: no simplex attributes
   _is_network = True   # recognized by the guard of public functions (_policy)

   def __init__(self, components, node_map, node_ids, node_attributes, edge_attributes, directed, qualitative_node_attr, qualitative_node_attributes, node_format = "wide", bipartite_labels = None, bipartite_split = None, layer_labels = None, entity_ids = None, qualitative_edge_attributes = None, qualitative_edge_attr = None):
      self.components = components
      self.node_map = node_map
      self.node_ids = node_ids
      self.node_offsets = np.cumsum([0] + [d.num_nodes for d in components])
      self.node_attributes = node_attributes
      self.qualitative_node_attributes = qualitative_node_attributes
      self.qualitative_node_attr = qualitative_node_attr
      self.node_format = node_format
      self.edge_attributes = edge_attributes
      self.directed = directed
      self.qualitative_edge_attributes = list(qualitative_edge_attributes or [])
      self.qualitative_edge_attr = qualitative_edge_attr   # None: no qualitative edge attributes yet
      self.bipartite_labels = bipartite_labels
      self.bipartite_split = bipartite_split
      self.layer_labels = layer_labels
      self.entity_ids = entity_ids
      self.entity_map = None
      if layer_labels is not None:
         sizes = np.diff(self.node_offsets)
         ent = np.concatenate([d.entity.cpu().numpy() for d in components])
         comp = np.repeat(np.arange(len(components)), sizes)
         local = np.arange(len(ent)) - np.repeat(self.node_offsets[:-1], sizes)
         lay = np.concatenate([d.layer.cpu().numpy() for d in components])
         order = np.lexsort((lay, ent))
         cut = np.flatnonzero(ent[order][1:] != ent[order][:-1]) + 1
         self.entity_map = {entity_ids[ent[g[0]]]: list(zip(comp[g].tolist(), local[g].tolist())) for g in np.split(order, cut) if len(g)}

   def _nodes(self, node):
      """
      Internal ids of a node given by its input id, by an entity (multilayer networks: all its
      copies) or by its internal id ``(component, index)``. Ids read from files are strings, so if
      nothing matches, the id is tried again as a string (the entity part only, for
      ``(entity, layer)`` pairs).

      :param node: Input id, entity, or internal id.
      :return: List of internal ids ``(component, index)``.
      :raises KeyError: If there is no such node.
      :raises ValueError: If ``node`` is both an input id (or an entity) and a valid internal id.
      """
      pair = isinstance(node, tuple) and len(node) == 2
      found = None
      for key in (node, node._text() if isinstance(node, _HigherOrderId) else (str(node[0]), node[1]) if pair else str(node)):
         if key in self.node_map:
            found = [self.node_map[key]]
         elif self.entity_map is not None and key in self.entity_map:
            found = self.entity_map[key]
         if found is not None:
            break
      if pair and all(isinstance(x, (int, np.integer)) for x in node) and 0 <= node[0] < len(self.components) and 0 <= node[1] < self.components[node[0]].num_nodes:
         if found is not None:
            raise ValueError(f"{node!r} is both a node id and an internal id (component, index): give the node by its id, node_ids[c][i], or the internal id by the id of that node")
         found = [(int(node[0]), int(node[1]))]
      if found is None:
         raise KeyError(f"no node {node!r}")
      return found

   def interlayer_mask(self, component = 0):
      """
      Which stored edges of a component are interlayer edges (their endpoints are in different
      layers): couplings and the other interlayer edges, as opposed to intra-layer edges. Couplings
      are the interlayer edges with ``entity[s] == entity[t]``.

      :param component: Index of the component (0 is the largest).
      :return: Boolean vector aligned with the columns of ``edge_index``, on the device of the
         component; all ``False`` if the network is not multilayer.
      """
      data = self.components[component]
      s, t = data.edge_index
      if self.layer_labels is None:
         return torch.zeros(s.shape[0], dtype = torch.bool, device = s.device)
      return data.layer[s] != data.layer[t]

   @staticmethod
   def _column(names, key, kind):
      """
      Position of an attribute given by name or position.

      :param names: Attribute names.
      :param key: Name or position.
      :param kind: ``"node"`` or ``"edge"``, for error messages.
      :return: Position.
      :raises KeyError: If there is no attribute with that name.
      """
      if not isinstance(key, str):
         return int(key)
      if key not in names:
         raise KeyError(f"no {kind} attribute named {key!r}; {kind} attributes: {names}")
      return names.index(key)

   @staticmethod
   def _values(values, rows, X):
      """
      Values to store in a component, as a vector in the dtype and on the device of its table.

      :param values: Vector (:class:`torch.Tensor`, :class:`numpy.ndarray` or list).
      :param rows: Expected length.
      :param X: ``node_attr`` or ``edge_attr`` of the component.
      :return: Vector.
      :raises ValueError: If the length is not ``rows``.
      """
      v = torch.as_tensor(values, dtype = X.dtype, device = X.device)
      if v.shape != (rows,):
         raise ValueError(f"expected a vector of length {rows}, got shape {tuple(v.shape)}")
      return v

   def _input_edges(self, component):
      """
      Edges of a component as given in input: in undirected networks, the reverse copies added by
      :func:`load_network` (stored after the input edges) are left out.

      :param component: Component index.
      :return: Edge index and edge attributes (views).
      """
      data = self.components[component]
      ei, X = data.edge_index, data.edge_attr
      if self.directed:
         return ei, X
      m = self.number_of_edges(component)
      return ei[:, :m], X[:m]

   def get_node_attribute(self, key, component = 0):
      """
      Node attribute as a vector over the nodes of a component.

      Numeric attributes work for both wide (dense) and long (sparse) node tables; in the latter,
      nodes without a value for the attribute get 0. The vector is a copy, ordered by internal node
      index, on the device of the component. Qualitative attributes are returned as a NumPy object
      array, with NaN for missing values.

      In hypergraphs and simplicial complexes, the vector covers the nodes only (the first
      :meth:`number_of_nodes` of the component); hyperedge and facet values are read with
      :meth:`get_hyperedge_attribute` and :meth:`get_facet_attribute`. Nodes, hyperedges and
      facets share attribute names: an attribute has values on both sides, missing where not given.

      :param key: Attribute name, or position in :attr:`node_attributes`.
      :param component: Index of the component (0 is the largest), or ``None`` for all components.
      :return: Vector of length ``n``, or a list of them if ``component`` is ``None``.
      :raises KeyError: If there is no node attribute with that name.
      """
      if component is None:
         if isinstance(key, str) and key in self.qualitative_node_attributes and self.node_format == "wide":   # the whole column at once
            v = np.split(np.asarray(self.qualitative_node_attr[key], dtype = object), self.node_offsets[1:-1])
            return v if self.higher_order is None else [x[:k] for x, k in zip(v, self.bipartite_split)]
         return [self.get_node_attribute(key, c) for c in range(len(self.components))]
      v = self._node_vector(key, component)
      return v if self.higher_order is None else v[:self.bipartite_split[component]]

   def _side(self, kind):
      """
      Check that the network is a hypergraph or a simplicial complex.

      :param kind: ``"hypergraph"`` or ``"simplicial"``.
      :raises ValueError: If the network is not of that kind.
      """
      if self.higher_order != kind:
         raise ValueError(f"the network is not a {'hypergraph' if kind == 'hypergraph' else 'simplicial complex'}: it is {'a ' + ('hypergraph' if self.higher_order == 'hypergraph' else 'simplicial complex') if self.higher_order else 'a plain network'}")

   def get_hyperedge_attribute(self, key, component = 0):
      """
      Attribute of the hyperedges of a hypergraph, as a vector over the hyperedges of a component,
      in their internal order (hyperedge ``h`` of component ``c`` is node
      ``number_of_nodes(c) + h`` of the component), as :meth:`get_node_attribute`.

      :param key: Attribute name, or position in :attr:`node_attributes`.
      :param component: Index of the component (0 is the largest), or ``None`` for all components.
      :return: Vector of length :meth:`number_of_hyperedges` of the component, or a list of them.
      :raises KeyError: If there is no attribute with that name.
      :raises ValueError: If the network is not a hypergraph.
      """
      self._side("hypergraph")
      if component is None:
         return [self.get_hyperedge_attribute(key, c) for c in range(len(self.components))]
      return self._node_vector(key, component)[self.bipartite_split[component]:]

   def get_facet_attribute(self, key, component = 0):
      """
      Attribute of the facets of a simplicial complex, as a vector over the facets of a
      component, in their internal order (facet ``f`` of component ``c`` is node
      ``number_of_nodes(c) + f`` of the component), as :meth:`get_node_attribute`.

      :param key: Attribute name, or position in :attr:`node_attributes`.
      :param component: Index of the component (0 is the largest), or ``None`` for all components.
      :return: Vector of length :meth:`number_of_facets` of the component, or a list of them.
      :raises KeyError: If there is no attribute with that name.
      :raises ValueError: If the network is not a simplicial complex.
      """
      self._side("simplicial")
      if component is None:
         return [self.get_facet_attribute(key, c) for c in range(len(self.components))]
      return self._node_vector(key, component)[self.bipartite_split[component]:]

   def _node_vector(self, key, component):
      """
      Node attribute over all the stored nodes of a component (hyperedges and facets included).

      :param key: Attribute name, or position in :attr:`node_attributes`.
      :param component: Component index.
      :return: Vector of length ``num_nodes`` (see :meth:`get_node_attribute`).
      """
      if isinstance(key, str) and key in self.qualitative_node_attributes:
         return self._get_qualitative(key, component)
      j = self._column(self.node_attributes, key, "node")
      data = self.components[component]
      X = data.node_attr
      if X.layout != torch.sparse_csr:
         return X[:, j].clone()
      with _quiet_sparse():
         X = X.to_sparse_coo()
      m = X.indices()[1] == j
      return torch.zeros(data.num_nodes, dtype = X.dtype, device = X.device).index_put_((X.indices()[0][m],), X.values()[m])

   def _get_qualitative(self, key, component):
      """
      Qualitative node attribute over the nodes of a component.

      :param key: Attribute name.
      :param component: Component index.
      :return: NumPy object array, NaN for missing values.
      """
      a, b = self.node_offsets[component], self.node_offsets[component + 1]
      Q = self.qualitative_node_attr
      if self.node_format == "wide":
         return np.asarray(Q[key].iloc[a:b], dtype = object)
      v = np.full(b - a, np.nan, dtype = object)
      r = Q[((Q["attribute"] == key) & (Q["node"] >= a) & (Q["node"] < b)).to_numpy()]
      v[r["node"].to_numpy() - a] = np.asarray(r["value"], dtype = object)
      return v

   def set_node_attribute(self, key = None, values = None, component = 0, node_column = None, layer_column = None):
      """
      Set a node attribute on the nodes of a component, creating it if it does not exist; or, without
      ``key``, set several node attributes from a table.

      **One attribute** (``key`` given): ``values`` are its values, ordered by internal node index.

      A new attribute is numeric if its values are (a :class:`torch.Tensor`, or an array or list of
      numbers or booleans), qualitative otherwise. A new numeric attribute is appended to
      :attr:`node_attributes` and to ``node_attr`` of every component; components not set get NaN
      (wide, dense tables) or no value, read as 0 (long, sparse tables). In sparse tables, zero
      values are not stored. Values are cast to the dtype of ``node_attr``. A new qualitative
      attribute is appended to :attr:`qualitative_node_attributes`; components not set get NaN
      (missing).
      A node can have several values of a qualitative attribute, given as a list, tuple or set
      (see :ref:`overlapping-communities`).

      **Several attributes from a table** (no ``key``): ``values`` is a :class:`pandas.DataFrame`
      with one row per node and one column per attribute, plus the column ``node_column`` with the
      node ids (names or positions of columns, as in :func:`load_network`); the table can also be
      given in place of ``key``. Rows are matched to nodes by id, as in :func:`subgraph` (ids read
      from files are strings, and a number is tried again as a string), so ``component`` is not
      used. Nodes not in the table keep their values; for a new attribute, they get missing values,
      as above. Missing cells (NaN) make the value missing (in long, sparse tables, numeric values
      then read as 0). A new attribute is numeric if its column holds numbers or booleans,
      qualitative otherwise. In multilayer networks, ``layer_column`` gives the layer of each row,
      so that rows are copies ``(entity, layer)``; without it, the ids are entities and each row
      sets all their copies.

      :param key: Attribute name, or position in :attr:`node_attributes`; ``None`` for a table.
      :param values: Vector of length ``n``, ordered by internal node index, or a list of them
         (one per component) if ``component`` is ``None``; without ``key``, the table.
      :param component: Index of the component (0 is the largest), or ``None`` for all components.
      :param node_column: With a table, the column with the node ids (entities in multilayer
         networks).
      :param layer_column: With a table of a multilayer network, the column with the layers, or
         ``None``.
      :raises KeyError: If ``key`` is a position and there is no node attribute there, or if a node
         of the table is not in the network.
      :raises ValueError: If a vector does not have one value per node, if non-numeric values are
         given for a numeric attribute, if ``key`` is :data:`BIPARTITE` in a bipartite network
         (node types fix the node order and cannot change), if ``key`` is ``"layer"`` in a
         multilayer network (the layer is part of the node id), if a table has no
         ``node_column`` or a node in two rows, or if ``layer_column`` is given for a network that
         is not multilayer.

      Example:

      .. code-block:: python

         import graphoskop as gsk
         import pandas as pd
         import torch

         net = gsk.load_network("edges.tsv")
         net.set_node_attribute("score", torch.rand(net.number_of_nodes(0)))     # component 0
         table = pd.DataFrame({"name": ["alice", "bob"], "age": [34, 27], "city": ["Rome", "Oslo"]})
         net.set_node_attribute(table, node_column = "name")   # new attributes age (numeric) and city
      """
      if isinstance(key, pd.DataFrame) and values is None:
         key, values = None, key
      if key is None:
         if node_column is None:
            raise ValueError("a table of node attributes needs node_column, the column with the node ids")
         self._set_node_table(values, node_column, layer_column)
         return
      if self.bipartite_labels is not None and key == BIPARTITE:
         raise ValueError(f"{BIPARTITE!r} cannot be changed: node types fix the node order of a bipartite network")
      if self.layer_labels is not None and key == LAYER:
         raise ValueError(f"{LAYER!r} cannot be a node attribute of a multilayer network: the layer is part of the node id")
      self._set_vector(key, values if self.higher_order is None else self._padded(key, values, component, True), component)

   def _padded(self, key, values, component, nodes):
      """
      Vectors over all the stored nodes of components, from values given for one side of a
      hypergraph or simplicial complex: the nodes, or the hyperedges (facets). The other side
      keeps its values (missing for a new attribute).

      :param key: Attribute name, or position in :attr:`node_attributes`.
      :param values: Vector over the side, or a list of them if ``component`` is ``None``.
      :param component: Component index, or ``None`` for all components.
      :param nodes: Whether the values are for the nodes (else for the hyperedges or facets).
      :return: Vector, or list of vectors, over all the stored nodes.
      :raises ValueError: If a vector does not have one value per item of the side, or if
         non-numeric values are given for a numeric attribute.
      """
      if component is None:
         return [self._padded(key, v, c, nodes) for c, v in enumerate(values)]
      k, n = self.bipartite_split[component], self.components[component].num_nodes
      side = slice(0, k) if nodes else slice(k, n)
      if isinstance(values, torch.Tensor):
         values = values.cpu() if values.ndim else values   # placed on the device below
      if len(values) != side.stop - side.start:
         raise ValueError(f"expected a vector of length {side.stop - side.start}, got {len(values)}")
      X = self.components[component].node_attr
      numeric = not (isinstance(key, str) and key in self.qualitative_node_attributes) and (not isinstance(key, str) or key in self.node_attributes or _is_numeric(values))
      if numeric:
         if not _is_numeric(values):
            raise ValueError(f"node attribute {key!r} is numeric, got non-numeric values")
         old = self._node_vector(key, component) if not isinstance(key, str) or key in self.node_attributes else torch.full((n,), 0. if X.layout == torch.sparse_csr else float("nan"), dtype = X.dtype, device = X.device)
         old[side] = torch.as_tensor(values, dtype = old.dtype).to(old.device)
         return old
      old = self._node_vector(key, component) if key in self.qualitative_node_attributes else np.full(n, np.nan, dtype = object)
      for i, x in enumerate(values):   # element by element: cells can be lists
         old[side.start + i] = x
      return old

   def set_hyperedge_attribute(self, key = None, values = None, component = 0, hyperedge_column = None):
      """
      Set an attribute of the hyperedges of a hypergraph, as :meth:`set_node_attribute` does for
      the nodes: ``values`` ordered as in :meth:`get_hyperedge_attribute`, or a table with the
      hyperedge labels (not wrapped in :class:`Hyperedge`) in ``hyperedge_column``. The nodes keep
      their values of the attribute (missing for a new one).

      :param key: Attribute name, or position in :attr:`node_attributes`; ``None`` for a table.
      :param values: Vector over the hyperedges of the component, or a list of them if
         ``component`` is ``None``; without ``key``, the table.
      :param component: Index of the component (0 is the largest), or ``None`` for all components.
      :param hyperedge_column: With a table, the column with the hyperedge labels.
      :raises ValueError: If the network is not a hypergraph, and as :meth:`set_node_attribute`.
      :raises KeyError: As :meth:`set_node_attribute`.

      Example:

      .. code-block:: python

         import graphoskop as gsk
         import pandas as pd

         net = gsk.load_hypergraph({"m1": ["a", "b", "c"], "m2": ["b", "d"]})
         net.set_hyperedge_attribute("hours", [2., 1.])                     # component 0
         table = pd.DataFrame({"meeting": ["m1", "m2"], "room": ["A", "B"]})
         net.set_hyperedge_attribute(table, hyperedge_column = "meeting")
      """
      self._side("hypergraph")
      self._set_side(key, values, component, hyperedge_column, Hyperedge)

   def set_facet_attribute(self, key = None, values = None, component = 0, facet_column = None):
      """
      Set an attribute of the facets of a simplicial complex, as :meth:`set_node_attribute` does
      for the nodes: ``values`` ordered as in :meth:`get_facet_attribute`, or a table with the
      facets in ``facet_column``, each as the collection of its nodes (a list, tuple, set or
      :class:`Simplex`). The nodes keep their values of the attribute (missing for a new one).

      :param key: Attribute name, or position in :attr:`node_attributes`; ``None`` for a table.
      :param values: Vector over the facets of the component, or a list of them if
         ``component`` is ``None``; without ``key``, the table.
      :param component: Index of the component (0 is the largest), or ``None`` for all components.
      :param facet_column: With a table, the column with the facets.
      :raises ValueError: If the network is not a simplicial complex, and as
         :meth:`set_node_attribute`.
      :raises KeyError: If a simplex of the table is not a facet, and as
         :meth:`set_node_attribute`.

      Example:

      .. code-block:: python

         import graphoskop as gsk
         import pandas as pd

         net = gsk.load_simplicial_complex([["a", "b", "c"], ["c", "d"]])
         table = pd.DataFrame({"facet": [("a", "b", "c")], "weight": [0.5]})
         net.set_facet_attribute(table, facet_column = "facet")
      """
      self._side("simplicial")
      self._set_side(key, values, component, facet_column, Simplex)

   def _set_side(self, key, values, component, column, kind):
      """
      Body of :meth:`set_hyperedge_attribute` and :meth:`set_facet_attribute`.

      :param kind: :class:`Hyperedge` or :class:`Simplex`, the id of the hyperedges or facets.
      """
      if isinstance(key, pd.DataFrame) and values is None:
         key, values = None, key
      if key is None:
         if column is None:
            raise ValueError(f"a table of {'hyperedge' if kind is Hyperedge else 'facet'} attributes needs the column with their ids")
         c = values.columns[column] if isinstance(column, (int, np.integer)) and column not in values.columns else column
         self._set_node_table(values.assign(**{c: [x if isinstance(x, kind) else kind(x) for x in values[c]]}), c, None)
         return
      if key == BIPARTITE:
         raise ValueError(f"{BIPARTITE!r} cannot be changed: node types fix the node order of a bipartite network")
      self._set_vector(key, self._padded(key, values, component, False), component)

   def _set_vector(self, key, values, component):
      """
      Set one node attribute over all the stored nodes of components (see
      :meth:`set_node_attribute`).

      :param key: Attribute name, or position in :attr:`node_attributes`.
      :param values: Vector of length ``num_nodes``, or a list of them if ``component`` is ``None``.
      :param component: Component index, or ``None`` for all components.
      """
      first = values[0] if component is None and len(values) > 0 else values
      new = isinstance(key, str) and key not in self.node_attributes and key not in self.qualitative_node_attributes
      if new and key in (self._simplex_attr or {}):
         raise ValueError(f"{key!r} is a simplex attribute: node and facet attributes have names of their own")
      if new and not _is_numeric(first):
         self.qualitative_node_attributes.append(key)
         if self.node_format == "wide":
            self.qualitative_node_attr[key] = pd.Categorical(np.full(self.node_offsets[-1], np.nan, dtype = object))
      if isinstance(key, str) and key in self.qualitative_node_attributes:
         self._set_qualitative(key, values, component)
         return
      if not _is_numeric(first):
         raise ValueError(f"node attribute {key!r} is numeric, got non-numeric values")
      if new:
         self.node_attributes.append(key)
         for data in self.components:
            X = data.node_attr
            if X.layout != torch.sparse_csr:
               data.node_attr = torch.cat([X, X.new_full((X.shape[0], 1), float("nan"))], 1)
            else:
               with _quiet_sparse():
                  data.node_attr = torch.sparse_csr_tensor(X.crow_indices(), X.col_indices(), X.values(), size = (X.shape[0], X.shape[1] + 1))
      j = self._column(self.node_attributes, key, "node")
      if j >= len(self.node_attributes):
         raise KeyError(f"no node attribute at position {j}; node attributes: {self.node_attributes}")
      if component is None:
         for c, v in enumerate(values):
            self._set_vector(j, v, c)
         return
      data = self.components[component]
      X = data.node_attr
      v = self._values(values, data.num_nodes, X)
      if X.layout != torch.sparse_csr:
         X[:, j] = v
         return
      with _quiet_sparse():
         C = X.to_sparse_coo()
         keep = C.indices()[1] != j
         nz = v.nonzero().squeeze(1)
         i = torch.cat([C.indices()[:, keep], torch.stack([nz, torch.full_like(nz, j)])], 1)
         data.node_attr = torch.sparse_coo_tensor(i, torch.cat([C.values()[keep], v[nz]]), X.shape).coalesce().to_sparse_csr()

   def _drop_node_attribute(self, key):
      """
      Remove a node attribute (numeric or qualitative), if it exists.

      :param key: Attribute name.
      """
      if key in self.qualitative_node_attributes:
         self.qualitative_node_attributes = [a for a in self.qualitative_node_attributes if a != key]   # new lists and tables: never shared with another network
         Q = self.qualitative_node_attr
         if self.node_format == "wide":
            self.qualitative_node_attr = Q.drop(columns = [key])
         else:
            self.qualitative_node_attr = Q[(Q["attribute"] != key).to_numpy()].reset_index(drop = True)
      if key in self.node_attributes:
         j = self.node_attributes.index(key)
         self.node_attributes = [a for a in self.node_attributes if a != key]
         for data in self.components:
            X = data.node_attr
            if X.layout != torch.sparse_csr:
               data.node_attr = torch.cat([X[:, :j], X[:, j + 1:]], 1)
               continue
            with _quiet_sparse():
               C = X.to_sparse_coo()
               i, v = C.indices(), C.values()
               keep = i[1] != j
               i = torch.stack([i[0][keep], i[1][keep] - (i[1][keep] > j).long()])
               data.node_attr = torch.sparse_coo_tensor(i, v[keep], (X.shape[0], X.shape[1] - 1)).coalesce().to_sparse_csr()

   def remove_node_attribute(self, key):
      """
      Remove a node attribute, numeric or qualitative, from all the nodes (in place).

      :param key: Attribute name.
      :raises KeyError: If there is no node attribute with that name.
      :raises ValueError: If ``key`` is :data:`BIPARTITE` in a bipartite network (node types fix
         the node order).

      Example:

      .. code-block:: python

         net.remove_node_attribute("age")
         net.node_attributes                # "age" is gone
      """
      if key not in self.node_attributes and key not in self.qualitative_node_attributes:
         raise KeyError(f"no node attribute named {key!r}; node attributes: {list(self.node_attributes) + list(self.qualitative_node_attributes)}")
      if self.bipartite_labels is not None and key == BIPARTITE:
         raise ValueError(f"{BIPARTITE!r} cannot be removed: node types fix the node order of a bipartite network")
      self._drop_node_attribute(key)

   def _set_node_table(self, table, node_column, layer_column):
      """
      Set node attributes from a table matched by node id (see :meth:`set_node_attribute`).

      :param table: :class:`pandas.DataFrame`.
      :param node_column: Column with the node ids.
      :param layer_column: Column with the layers (multilayer networks), or ``None``.
      """
      if layer_column is not None and self.layer_labels is None:
         raise ValueError("layer_column is only for multilayer networks")
      col = lambda c: table.columns[c] if isinstance(c, (int, np.integer)) and c not in table.columns else c
      idc = [col(node_column)] + ([] if layer_column is None else [col(layer_column)])
      keys = table[idc[0]].tolist() if layer_column is None else list(zip(table[idc[0]].tolist(), table[idc[1]].tolist()))
      for a in table.columns:
         if a not in idc and ((self.bipartite_labels is not None and a == BIPARTITE) or (self.layer_labels is not None and a == LAYER)):
            raise ValueError(f"{a!r} cannot be set: it fixes the node order or is part of the node id")
      rows, comp, local = [], [], []
      for r, x in enumerate(keys):
         for c, i in self._nodes(x):
            rows.append(r)
            comp.append(c)
            local.append(i)
      rows, comp, local = np.array(rows, dtype = np.int64), np.array(comp, dtype = np.int64), np.array(local, dtype = np.int64)
      pos = self.node_offsets[comp] + local
      if len(np.unique(pos)) < len(pos):
         raise ValueError("a node appears in two rows of the table")
      for a in [c for c in table.columns if c not in idc]:
         v = table[a].to_numpy()[rows]
         qual = a in self.qualitative_node_attributes or (a not in self.node_attributes and not _is_numeric(table[a].dropna().to_numpy()))
         if qual:
            old = np.concatenate([self._node_vector(a, c) for c in range(len(self.components))]) if a in self.qualitative_node_attributes else np.full(self.node_offsets[-1], np.nan, dtype = object)
            for p, x in zip(pos, v):   # element by element: cells can be lists
               old[p] = x
         else:
            if not _is_numeric(table[a].dropna().to_numpy()):
               raise ValueError(f"node attribute {a!r} is numeric, got non-numeric values")
            fill = 0. if self.node_format == "long" else np.nan
            old = torch.cat([self._node_vector(a, c) for c in range(len(self.components))]).cpu().double().numpy() if a in self.node_attributes else np.full(self.node_offsets[-1], fill)
            old[pos] = np.nan_to_num(v.astype(np.float64), nan = fill)   # long tables: missing means no value
         self._set_vector(a, [old[self.node_offsets[c]:self.node_offsets[c + 1]] for c in range(len(self.components))], None)

   def _set_qualitative(self, key, values, component):
      """
      Set an existing qualitative node attribute on the nodes of a component.

      :param key: Attribute name.
      :param values: Vector of length ``n``, or a list of them if ``component`` is ``None``.
      :param component: Component index, or ``None`` for all components.
      :raises ValueError: If a vector does not have one value per node.
      """
      vectors = values if component is None else [values]
      comps = range(len(self.components)) if component is None else [component]
      if len(vectors) != len(comps):
         raise ValueError(f"expected one vector per component ({len(comps)}), got {len(vectors)}")
      parts = []
      for c, x in zip(comps, vectors):   # all components at once: one update of the table
         x = _memberships(x.cpu().numpy() if isinstance(x, torch.Tensor) else x)
         if x.shape != (self.components[c].num_nodes,):
            raise ValueError(f"expected a vector of length {self.components[c].num_nodes}, got shape {x.shape}")
         parts.append(x)
      a, b = self.node_offsets[comps[0]], self.node_offsets[comps[-1] + 1]
      v = np.concatenate(parts)
      Q = self.qualitative_node_attr
      if self.node_format == "wide":
         col = np.asarray(Q[key], dtype = object)
         col[a:b] = v
         Q[key] = pd.Categorical(col)
         return
      drop = ((Q["attribute"] == key) & (Q["node"] >= a) & (Q["node"] < b)).to_numpy()
      ok = ~pd.isna(v)
      new = pd.DataFrame({"node": np.arange(a, b)[ok], "attribute": key, "value": v[ok]})
      self.qualitative_node_attr = _categorize(pd.concat([Q[~drop], new], ignore_index = True))

   def get_edge_attribute(self, key, component = 0, edge = None):
      """
      Edge attribute as a vector over the edges of a component, or its value on one edge.

      The vector is a copy, aligned with the columns of ``edge_index``, on the device of the
      component. In undirected networks every edge is stored in both directions, so each value
      appears twice (self loops once), as in ``edge_attr``.

      Qualitative attributes are returned as a NumPy object array, on the CPU, with NaN for missing
      values.

      With ``edge = (u, v)``, given by input node ids, the value on the edge between ``u`` and
      ``v`` is returned instead, as a Python value, and ``component`` is ignored. In directed
      networks the edge goes from ``u`` to ``v``; in undirected networks the order does not matter.
      If the edge is not in the network (including when a node is not), ``None`` is returned. If
      there are parallel edges, the list of their values is returned, in input order.

      :param key: Attribute name, or position in :attr:`edge_attributes`.
      :param component: Index of the component (0 is the largest), or ``None`` for all components.
      :param edge: Pair of input node ids ``(u, v)``, or ``None``.
      :return: Vector with one entry per stored edge, or a list of them if ``component`` is
         ``None``; with ``edge``, a value, a list of values or ``None``.
      :raises KeyError: If there is no edge attribute with that name.
      """
      if isinstance(key, str) and key in self.qualitative_edge_attributes:
         return self._get_qualitative_edges(key, component, edge)
      j = self._edge_column(key)
      if edge is not None:
         u, v = (self.node_map.get(x) for x in edge)
         if u is None or v is None or u[0] != v[0]:
            return None
         ei, X = self._input_edges(u[0])
         m = (ei[0] == u[1]) & (ei[1] == v[1])
         if not self.directed:
            m |= (ei[0] == v[1]) & (ei[1] == u[1])
         w = X[m, j].tolist()
         return None if not w else w[0] if len(w) == 1 else w
      if component is None:
         return [self.get_edge_attribute(j, c) for c in range(len(self.components))]
      return self.components[component].edge_attr[:, j].clone()

   def _numeric_edge(self, key, component = 0):
      """
      Numeric edge attribute as a vector over the edges of a component (as
      :meth:`get_edge_attribute`), with a clear error for qualitative ones.

      :param key: Attribute name, or position in :attr:`edge_attributes`.
      :param component: Index of the component, or ``None`` for all components.
      :return: Vector, or a list of them.
      :raises KeyError: If there is no numeric edge attribute with that name.
      """
      j = self._edge_column(key)
      if component is None:
         return [d.edge_attr[:, j].clone() for d in self.components]
      return self.components[component].edge_attr[:, j].clone()

   def _edge_column(self, key):
      """
      Column of ``edge_attr`` of a numeric edge attribute.

      :param key: Name, or position in :attr:`edge_attributes`.
      :return: Column.
      :raises KeyError: If there is no numeric edge attribute with that name.
      """
      if isinstance(key, str) and key in self.qualitative_edge_attributes:
         raise KeyError(f"edge attribute {key!r} is qualitative, a number is needed here; numeric edge attributes: {self.edge_attributes}")
      if isinstance(key, str) and key not in self.edge_attributes:
         raise KeyError(f"no edge attribute named {key!r}; edge attributes: {self.edge_attributes + self.qualitative_edge_attributes}")
      return self._column(self.edge_attributes, key, "edge")

   def _edge_offsets(self):
      """
      Position of the first input edge of each component in the network wide edge order (the
      rows of :attr:`qualitative_edge_attr`), followed by the number of input edges.
      """
      if "_eoffsets" not in self.__dict__:   # edges never change in place
         self._eoffsets = np.cumsum([0] + [self.number_of_edges(c) for c in range(len(self.components))])
      return self._eoffsets

   def _edge_table(self):
      """
      :attr:`qualitative_edge_attr`, or an empty table (one row per input edge) if it is ``None``.
      """
      if self.qualitative_edge_attr is None:
         return pd.DataFrame(index = pd.RangeIndex(int(self._edge_offsets()[-1])))
      return self.qualitative_edge_attr

   def _arc_rows(self, component):
      """
      Row of :attr:`qualitative_edge_attr` of every stored edge of a component (column of
      ``edge_index``): undirected networks store the input edges, then the reverses of those that
      are not self loops.

      :param component: Component index.
      :return: Network wide row positions, a NumPy array.
      """
      m = self.number_of_edges(component)
      o = int(self._edge_offsets()[component])
      if self.directed:
         return np.arange(o, o + m)
      s, t = self.components[component].edge_index[:, :m].cpu().numpy()
      return o + np.r_[np.arange(m), np.flatnonzero(s != t)]

   def _get_qualitative_edges(self, key, component, edge):
      """
      Qualitative edge attribute over the edges of a component, or on one edge.

      :param key: Attribute name.
      :param component: Component index, or ``None``.
      :param edge: Pair of input node ids, or ``None``.
      :return: As :meth:`get_edge_attribute`.
      """
      col = self.qualitative_edge_attr[key]
      if edge is not None:
         u, v = (self.node_map.get(x) for x in edge)
         if u is None or v is None or u[0] != v[0]:
            return None
         ei = self._input_edges(u[0])[0]
         m = (ei[0] == u[1]) & (ei[1] == v[1])
         if not self.directed:
            m |= (ei[0] == v[1]) & (ei[1] == u[1])
         rows = int(self._edge_offsets()[u[0]]) + np.flatnonzero(m.cpu().numpy())
         w = np.asarray(col.iloc[rows], dtype = object).tolist()
         return None if not w else w[0] if len(w) == 1 else w
      if component is None:
         return [self._get_qualitative_edges(key, c, None) for c in range(len(self.components))]
      return np.asarray(col.iloc[self._arc_rows(component)], dtype = object)

   def set_edge_attribute(self, key = None, values = None, component = 0, source_column = None, target_column = None, layer_column = None):
      """
      Set an edge attribute on the edges of a component, creating it if it does not exist; or,
      without ``key``, set several edge attributes from a table.

      A new attribute is numeric if its values are numbers (or booleans), qualitative otherwise;
      it is appended to :attr:`edge_attributes` (a new column of ``edge_attr`` in every component)
      or to :attr:`qualitative_edge_attributes` (a new column of :attr:`qualitative_edge_attr`);
      components not set get NaN. Values are aligned with the columns of ``edge_index``, as
      returned by :meth:`get_edge_attribute`: in undirected networks both directions of an edge are
      stored, and the value of the first one (the input edge) is kept for a qualitative attribute.
      Numeric values are cast to the dtype of ``edge_attr``; the values of a qualitative attribute
      can be anything hashable (NaN or ``None`` for missing values).

      **Several attributes from a table** (no ``key``): ``values`` is a :class:`pandas.DataFrame`
      with one row per edge and one column per attribute, plus the columns ``source_column`` and
      ``target_column`` with the ids of the two nodes (names or positions of columns); the table
      can also be given in place of ``key``. A row sets the edges from its source to its target
      (in either direction in undirected networks); if the network has several edges between them
      (parallel edges), the row sets all of them, or, when the table has as many rows for the pair
      as the network has edges, the rows set the edges one by one, in input order (as
      :meth:`to_pandas_dataframes` lists them, so an edge table it gave comes back unchanged).
      Edges not in the table keep their values; for a new attribute, they get missing values. A new
      attribute is numeric if its column holds numbers or booleans, qualitative otherwise. Node ids
      are matched as in :meth:`set_node_attribute`. In multilayer networks, ``layer_column`` gives
      the layer of each row, which sets the edges between the copies of its two entities in that
      layer; without it, the ids are entities (or copies ``(entity, layer)``), and a row sets all
      the edges between their copies, interlayer edges included.

      :param key: Attribute name, or position in :attr:`edge_attributes`; ``None`` for a table.
      :param values: Vector with one entry per stored edge, or a list of them (one per component)
         if ``component`` is ``None``; without ``key``, the table.
      :param component: Index of the component (0 is the largest), or ``None`` for all components.
      :param source_column: With a table, the column with the source of every edge.
      :param target_column: With a table, the column with the target of every edge.
      :param layer_column: With a table of a multilayer network, the column with the layers, or
         ``None``.
      :raises KeyError: If ``key`` is a position and there is no edge attribute there, or if a node
         of the table is not in the network, or two nodes of a row are not joined by an edge.
      :raises ValueError: If a vector does not have one value per stored edge, if non-numeric
         values are given for a numeric attribute, if a table has no ``source_column`` or
         ``target_column``, if the rows of an edge are neither one nor as many as its parallel
         edges, if ``layer_column`` is given for a network that is not multilayer, or for a table
         of a hypergraph or simplicial complex (whose edges are memberships).

      Example:

      .. code-block:: python

         import graphoskop as gsk
         import pandas as pd

         net = gsk.load_network("edges.tsv")
         table = pd.DataFrame({"from": ["alice", "bob"], "to": ["bob", "carol"], "trust": [0.9, 0.4]})
         net.set_edge_attribute(table, source_column = "from", target_column = "to")
      """
      if isinstance(key, pd.DataFrame) and values is None:
         key, values = None, key
      if key is None:
         if source_column is None or target_column is None:
            raise ValueError("a table of edge attributes needs source_column and target_column, the columns with the node ids")
         self._set_edge_table(values, source_column, target_column, layer_column)
         return
      if isinstance(key, str) and key not in self.edge_attributes and key not in self.qualitative_edge_attributes:
         first = next((v for v in values if len(v)), values[0] if len(values) else []) if component is None else values
         if _is_numeric(first):
            self.edge_attributes.append(key)
            for data in self.components:
               X = data.edge_attr
               data.edge_attr = torch.cat([X, X.new_full((X.shape[0], 1), float("nan"))], 1)
         else:
            self.qualitative_edge_attributes = list(self.qualitative_edge_attributes) + [key]
            Q = self._edge_table().copy()
            Q[key] = pd.Categorical(np.full(len(Q), np.nan, dtype = object))
            self.qualitative_edge_attr = Q
      if isinstance(key, str) and key in self.qualitative_edge_attributes:
         if component is None:
            for c, v in enumerate(values):
               self.set_edge_attribute(key, v, c)
            return
         v = pd.Series(list(values.cpu().numpy() if isinstance(values, torch.Tensor) else values), dtype = object).to_numpy()
         rows = self._arc_rows(component)
         if len(v) != len(rows):
            raise ValueError(f"expected a vector of length {len(rows)}, got {len(v)} values")
         m = self.number_of_edges(component)
         col = np.asarray(self.qualitative_edge_attr[key], dtype = object)
         col[rows[:m]] = v[:m]
         Q = self.qualitative_edge_attr.copy()
         Q[key] = pd.Categorical(col)
         self.qualitative_edge_attr = Q
         return
      if not _is_numeric(values) and component is not None:
         raise ValueError(f"edge attribute {key!r} is numeric, got non-numeric values")
      j = self._column(self.edge_attributes, key, "edge")
      if j >= len(self.edge_attributes):
         raise KeyError(f"no edge attribute at position {j}; edge attributes: {self.edge_attributes}")
      if component is None:
         for c, v in enumerate(values):
            self.set_edge_attribute(j, v, c)
         return
      X = self.components[component].edge_attr
      X[:, j] = self._values(values, X.shape[0], X)

   def _set_edge_table(self, table, source_column, target_column, layer_column):
      """
      Set edge attributes from a table matched by the ids of the two nodes of every edge (see
      :meth:`set_edge_attribute`).

      :param table: :class:`pandas.DataFrame`.
      :param source_column: Column with the sources.
      :param target_column: Column with the targets.
      :param layer_column: Column with the layers (multilayer networks), or ``None``.
      """
      if self.higher_order is not None:
         raise ValueError("edge attributes from a table are not available for hypergraphs and simplicial complexes: their edges are memberships")
      if layer_column is not None and self.layer_labels is None:
         raise ValueError("layer_column is only for multilayer networks")
      col = lambda c: table.columns[c] if isinstance(c, (int, np.integer)) and c not in table.columns else c
      idc = [col(source_column), col(target_column)] + ([] if layer_column is None else [col(layer_column)])
      layers = table[idc[2]].tolist() if layer_column is not None else [None] * len(table)
      found = {}
      def nodes(x, layer):   # network wide positions of a node, an entity or a copy
         key = x if layer is None else (x, layer)
         if key not in found:
            found[key] = [int(self.node_offsets[c]) + i for c, i in self._nodes(key)]
         return found[key]
      rows = {}   # (source, target) positions to the network wide rows of their input edges, in order
      offsets = self._edge_offsets()
      for c in range(len(self.components)):
         m = self.number_of_edges(c)
         s, t = (self.components[c].edge_index[:, :m].cpu().numpy() + self.node_offsets[c]).tolist()
         for k, (u, v) in enumerate(zip(s, t)):
            rows.setdefault((u, v) if self.directed else (min(u, v), max(u, v)), []).append(int(offsets[c]) + k)
      matched = []
      for u, v, layer in zip(table[idc[0]].tolist(), table[idc[1]].tolist(), layers):
         e = sorted(r for a in nodes(u, layer) for b in nodes(v, layer) for r in rows.get((a, b) if self.directed else (min(a, b), max(a, b)), []))
         if not e:
            raise KeyError(f"no edge between {u!r} and {v!r}" + ("" if layer is None else f" in layer {layer!r}"))
         matched.append(tuple(e))
      count, seen, target, source = {}, {}, [], []
      for e in matched:
         count[e] = count.get(e, 0) + 1
      for r, e in enumerate(matched):
         if count[e] == 1:
            target.extend(e)
            source.extend([r] * len(e))
         elif count[e] == len(e):
            k = seen.get(e, 0)
            seen[e] = k + 1
            target.append(e[k])
            source.append(r)
         else:
            raise ValueError(f"{count[e]} rows of the table for {len(e)} edges: give one row, or one row per parallel edge")
      target, source = np.array(target, dtype = np.int64), np.array(source, dtype = np.int64)
      n = int(offsets[-1])
      for a in table.columns:
         if a in idc:
            continue
         v = table[a].to_numpy()[source]
         if a in self.qualitative_edge_attributes or (a not in self.edge_attributes and not _is_numeric(table[a].dropna().to_numpy())):
            old = np.asarray(self.qualitative_edge_attr[a], dtype = object) if a in self.qualitative_edge_attributes else np.full(n, np.nan, dtype = object)
            for p, x in zip(target, v):
               old[p] = x
         else:
            if not _is_numeric(table[a].dropna().to_numpy()):
               raise ValueError(f"edge attribute {a!r} is numeric, got non-numeric values")
            old = np.full(n, np.nan)
            if a in self.edge_attributes:
               for c in range(len(self.components)):
                  m = self.number_of_edges(c)
                  old[offsets[c]:offsets[c] + m] = self.get_edge_attribute(a, c)[:m].cpu().double().numpy()
            old[target] = v.astype(np.float64)
         self.set_edge_attribute(a, [old[self._arc_rows(c)] for c in range(len(self.components))], None)

   def remove_edge_attribute(self, key):
      """
      Remove an edge attribute, numeric or qualitative, from all the edges (in place).

      :param key: Attribute name.
      :raises KeyError: If there is no edge attribute with that name.

      Example:

      .. code-block:: python

         net.remove_edge_attribute("weight")
         net.edge_attributes                # "weight" is gone
      """
      if key in self.qualitative_edge_attributes:
         self.qualitative_edge_attributes = [a for a in self.qualitative_edge_attributes if a != key]
         Q = self.qualitative_edge_attr.drop(columns = [key])
         self.qualitative_edge_attr = Q if Q.shape[1] else None   # as a network that never had any
      elif key in self.edge_attributes:
         j = self.edge_attributes.index(key)
         self.edge_attributes = [a for a in self.edge_attributes if a != key]
         for data in self.components:
            data.edge_attr = torch.cat([data.edge_attr[:, :j], data.edge_attr[:, j + 1:]], 1)
      else:
         raise KeyError(f"no edge attribute named {key!r}; edge attributes: {list(self.edge_attributes) + list(self.qualitative_edge_attributes)}")

   def number_of_nodes(self, component = None):
      """
      Number of nodes, isolated nodes included. In hypergraphs and simplicial complexes, the
      hyperedges and facets are not counted (see :meth:`number_of_hyperedges` and
      :meth:`number_of_facets`).

      :param component: Index of the component (0 is the largest), or ``None`` for all components.
      :return: Number of nodes.
      """
      if component is None:
         return sum(self.number_of_nodes(c) for c in range(len(self.components)))
      return self.components[component].num_nodes if self.higher_order is None else int(self.bipartite_split[component])

   def number_of_hyperedges(self, component = None):
      """
      Number of hyperedges of a hypergraph, empty ones included.

      :param component: Index of the component (0 is the largest), or ``None`` for all components.
      :return: Number of hyperedges.
      :raises ValueError: If the network is not a hypergraph.
      """
      self._side("hypergraph")
      return self._other(component)

   def number_of_facets(self, component = None):
      """
      Number of facets (maximal simplices) of a simplicial complex. Isolated nodes, maximal
      simplices of dimension 0, are nodes and are not counted.

      :param component: Index of the component (0 is the largest), or ``None`` for all components.
      :return: Number of facets.
      :raises ValueError: If the network is not a simplicial complex.
      """
      self._side("simplicial")
      return self._other(component)

   def simplices(self, dimension, component = 0, labels = False):
      """
      The simplices of one dimension of a simplicial complex, faces of the facets included: for
      ``dimension = 1`` the edges of the complex, for 2 its triangles. They are enumerated from the
      facets the first time they are asked for and cached (only that dimension: the complex never
      stores all its faces); results over the simplices of a dimension, such as
      :func:`~graphoskop.generalized_degree`, are aligned with these rows.

      :param dimension: Dimension of the simplices (0 for the nodes).
      :param component: Index of the component (0 is the largest).
      :param labels: Whether to give the simplices as :class:`Simplex` ids instead of node indices.
      :return: int64 tensor ``[n, dimension + 1]`` of node indices of the component (each row
         increasing, rows in lexicographic order), on the device of the network; with ``labels``,
         a NumPy object array of :class:`Simplex` ids in the same order.
      :raises ValueError: If the network is not a simplicial complex, or ``dimension`` is negative.

      Example:

      .. code-block:: python

         import graphoskop as gsk

         net = gsk.load_simplicial_complex([["a", "b", "c"], ["c", "d"]])
         net.simplices(1)                        # tensor([[0, 1], [0, 2], [1, 2], [2, 3]])
         net.simplices(1, labels = True)         # the four edges as Simplex ids
         net.number_of_simplices(2)              # 1 triangle
      """
      from .higher_order import _simplices
      self._side("simplicial")
      if dimension < 0:
         raise ValueError(f"the dimension of a simplex is at least 0, got {dimension}")
      S = _simplices(self, component, dimension)
      if not labels:
         return S
      ids = self.node_ids[component]
      return _objects([Simplex._of(frozenset(ids[row].tolist())) for row in S.cpu().numpy()])

   def number_of_simplices(self, dimension, component = None):
      """
      Number of simplices of one dimension of a simplicial complex, faces of the facets included
      (see :meth:`simplices`).

      :param dimension: Dimension of the simplices (0 for the nodes).
      :param component: Index of the component (0 is the largest), or ``None`` for all components.
      :return: Number of simplices.
      :raises ValueError: If the network is not a simplicial complex.
      """
      comps = range(len(self.components)) if component is None else [component]
      return sum(len(self.simplices(dimension, c)) for c in comps)

   @property
   def simplex_attributes(self):
      """
      Attributes of the simplices of a simplicial complex (see :meth:`set_simplex_attribute`): a
      dictionary from name to the dimension of the simplices carrying it, empty for other
      networks.
      """
      return {k: e["dimension"] for k, e in (self._simplex_attr or {}).items()}

   def get_simplex_attribute(self, key, component = 0):
      """
      Attribute of the simplices of one dimension of a simplicial complex (an edge flow, the area
      of triangles), as a vector over the simplices of that dimension of a component, aligned with
      :meth:`simplices`. Values given with an orientation (``oriented`` in
      :meth:`set_simplex_attribute`) refer to the reference orientation of each simplex: its nodes
      in increasing internal index, as in a row of :meth:`simplices`.

      :param key: Attribute name (see :attr:`simplex_attributes`).
      :param component: Index of the component (0 is the largest), or ``None`` for all components.
      :return: Numeric attributes: float32 tensor on the device of the network, NaN where no value
         was set; qualitative attributes: NumPy object array, NaN where no value was set. A list
         of them if ``component`` is ``None``.
      :raises KeyError: If there is no simplex attribute with that name.
      :raises ValueError: If the network is not a simplicial complex.
      """
      self._side("simplicial")
      if component is None:
         return [self.get_simplex_attribute(key, c) for c in range(len(self.components))]
      e = self._simplex_entry(key)
      v = e["values"].get(component)
      if v is not None:
         return v.copy() if e["qualitative"] else v.clone()
      n = len(self.simplices(e["dimension"], component))
      return np.full(n, np.nan, dtype = object) if e["qualitative"] else torch.full((n,), float("nan"), device = self.components[component].edge_index.device)

   def _simplex_entry(self, key):
      """
      Stored simplex attribute: dictionary with ``dimension``, ``qualitative`` and ``values`` (one
      vector per component that has values).

      :raises KeyError: If there is no simplex attribute with that name.
      """
      if key not in (self._simplex_attr or {}):
         raise KeyError(f"no simplex attribute named {key!r}; simplex attributes: {self.simplex_attributes}")
      return self._simplex_attr[key]

   def set_simplex_attribute(self, key = None, values = None, dimension = None, component = 0, oriented = False):
      """
      Set an attribute of the simplices of one dimension of a simplicial complex: values on its
      edges (flows, weights), triangles, and so on, faces of the facets included. Node values are
      node attributes (:meth:`set_node_attribute`); a value of a facet as a whole (a meeting and
      its date) is a facet attribute (:meth:`set_facet_attribute`). A simplex attribute has one
      dimension and values on all its simplices (missing where not given); its name is not shared
      with node or facet attributes. Only the dimensions with attributes are enumerated (see
      :meth:`simplices`), never the whole complex.

      Values are given as a vector over the simplices of the dimension of a component, aligned with
      :meth:`simplices`, or as a table (:class:`pandas.DataFrame`, wide format): its first
      ``dimension + 1`` columns hold the nodes of a simplex, the other columns its attributes.
      With ``oriented``, numeric values of the table are those of the simplex oriented as its
      nodes are listed, and are stored for the reference orientation (nodes in increasing
      internal index, as in :meth:`simplices`): with a sign change if the two orders differ by an
      odd permutation, as for a flow from ``v`` to ``u`` given on the edge ``(v, u)``.

      Simplex attributes are kept by :func:`~graphoskop.save_network`, which writes those of
      dimension :math:`d` to ``prefix + "_simplices_d.tsv"`` as such a table, in reference
      orientation (``node_0``, ``node_1``, ... then the attributes).

      :param key: Attribute name; ``None`` for a table.
      :param values: Vector over the simplices (:class:`torch.Tensor`, :class:`numpy.ndarray` or
         list; numeric or not), or a list of them if ``component`` is ``None``; without ``key``,
         the table.
      :param dimension: Dimension of the simplices, at least 1; for an existing attribute, ``None``
         or its dimension.
      :param component: Index of the component (0 is the largest), or ``None`` for all
         components; ignored for a table.
      :param oriented: Whether the numeric values of a table change sign with the orientation of
         their simplices.
      :raises ValueError: If the network is not a simplicial complex, the dimension is missing or
         below 1, a vector has the wrong length, the name is a node attribute, a numeric attribute
         gets non-numeric values (or the reverse), or a table repeats a simplex or a node in a row.
      :raises KeyError: If a row of the table is not a simplex of the complex.

      Example:

      .. code-block:: python

         import graphoskop as gsk
         import pandas as pd

         net = gsk.load_simplicial_complex([["a", "b", "c"], ["c", "d"]])
         net.set_simplex_attribute("width", [1., 2., 1., 3.], dimension = 1)   # the 4 edges
         flows = pd.DataFrame({"from": ["b", "d"], "to": ["a", "c"], "flow": [2., 5.]})
         net.set_simplex_attribute(flows, dimension = 1, oriented = True)
         net.get_simplex_attribute("flow")       # [-2, nan, nan, -5]: a -> b and c -> d
      """
      from .isomorphism import _row_codes
      self._side("simplicial")
      if isinstance(key, pd.DataFrame) and values is None:
         key, values = None, key
      if key is not None and key in self._simplex_attr_names():
         dimension = self._simplex_attr[key]["dimension"] if dimension is None else dimension
         if dimension != self._simplex_attr[key]["dimension"]:
            raise ValueError(f"simplex attribute {key!r} is on dimension {self._simplex_attr[key]['dimension']}, not {dimension}")
      if dimension is None or int(dimension) != dimension or dimension < 1:
         raise ValueError(f"simplex attributes need a dimension of at least 1 (node values are node attributes), got {dimension}")
      d = int(dimension)
      if key is not None:
         if component is None:
            for c, v in enumerate(values):
               self.set_simplex_attribute(key, v, d, c)
            return
         self._store_simplex(key, d, component, None, values)
         return
      table = values
      if table.shape[1] < d + 1:
         raise ValueError(f"a table of {d}-simplices needs {d + 1} node columns, got {table.shape[1]} columns")
      pairs = [[self._nodes(x)[0] for x in row] for row in table.iloc[:, :d + 1].itertuples(index = False)]
      ids = np.array(pairs, dtype = np.int64).reshape(len(table), d + 1, 2)
      comp, idx = ids[:, 0, 0], ids[:, :, 1]
      bad = (ids[:, :, 0] != comp[:, None]).any(1) | (idx >= np.asarray(self.bipartite_split)[comp][:, None]).any(1)   # nodes of two components, or a facet id
      if bad.any():
         raise KeyError(f"row {int(np.argmax(bad))} of the table is not a simplex of the complex")
      sign = np.ones(len(table))
      for i in range(d + 1):
         for j in range(i + 1, d + 1):
            sign[idx[:, i] > idx[:, j]] *= -1
      idx = np.sort(idx, 1)
      if (idx[:, 1:] == idx[:, :-1]).any():
         raise ValueError(f"row {int(np.argmax((idx[:, 1:] == idx[:, :-1]).any(1)))} of the table repeats a node")
      for c in np.unique(comp).tolist():
         rows = np.flatnonzero(comp == c)
         S = self.simplices(d, c)
         R = torch.as_tensor(idx[rows], device = S.device)
         code = _row_codes([torch.cat([S[:, j], R[:, j]]) for j in range(d + 1)]).cpu().numpy()
         where = np.full(int(code.max()) + 1, -1)
         where[code[:len(S)]] = np.arange(len(S))
         code = where[code[len(S):]]   # position of each row in S
         if (code < 0).any():
            raise KeyError(f"row {int(rows[np.argmax(code < 0)])} of the table is not a simplex of the complex")
         if len(np.unique(code)) < len(code):
            raise ValueError("a simplex appears in two rows of the table")
         for a in table.columns[d + 1:]:
            v = table[a].to_numpy()[rows]
            numeric = _is_numeric(table[a].dropna().to_numpy()) and not (a in self._simplex_attr_names() and self._simplex_attr[a]["qualitative"])
            self._store_simplex(a, d, c, code, v.astype(np.float64) * (sign[rows] if oriented else 1.) if numeric else v)

   def _simplex_attr_names(self):
      """Names of the simplex attributes."""
      return self._simplex_attr or {}

   def _store_simplex(self, key, d, component, rows, values):
      """
      Store values of a simplex attribute in a component: all of them (``rows`` is ``None``) or
      those of some simplices (positions in :meth:`simplices`).

      :raises ValueError: As :meth:`set_simplex_attribute`.
      """
      if key in self.node_attributes or key in self.qualitative_node_attributes:
         raise ValueError(f"{key!r} is a node (or facet) attribute: simplex attributes have names of their own")
      qualitative = not _is_numeric(values)
      e = (self._simplex_attr or {}).get(key)
      if e is not None and e["qualitative"] != qualitative:
         raise ValueError(f"simplex attribute {key!r} is {'qualitative' if e['qualitative'] else 'numeric'}, got {'non-numeric' if qualitative else 'numeric'} values")
      n = len(self.simplices(d, component))
      if rows is None and len(values) != n:
         raise ValueError(f"expected a vector of length {n} (the {d}-simplices of component {component}), got {len(values)}")
      if self._simplex_attr is None:
         self._simplex_attr = {}
      e = self._simplex_attr.setdefault(key, {"dimension": d, "qualitative": qualitative, "values": {}})
      device = self.components[component].edge_index.device
      if rows is None:
         v = _objects(list(values)) if qualitative else torch.as_tensor(values, dtype = torch.float32).to(device).clone()
      else:
         v = self.get_simplex_attribute(key, component)
         if qualitative:
            for r, x in zip(rows, values):   # element by element: cells can be lists
               v[r] = x
         else:
            v[torch.as_tensor(rows, device = device)] = torch.as_tensor(values, dtype = torch.float32, device = device)
      e["values"][component] = v

   def remove_simplex_attribute(self, key):
      """
      Remove a simplex attribute (see :meth:`set_simplex_attribute`), in place.

      :param key: Attribute name.
      :raises KeyError: If there is no simplex attribute with that name.
      """
      self._simplex_entry(key)
      self._simplex_attr = {k: e for k, e in self._simplex_attr.items() if k != key}   # a new dictionary: never shared with another network

   def _simplex_table(self, d):
      """
      Table of the attributes of the d-simplices, in reference orientation, with the simplices
      that have a value (see :meth:`set_simplex_attribute`).
      """
      names = [k for k, e in self._simplex_attr_names().items() if e["dimension"] == d]
      parts = []
      for c in sorted({c for k in names for c in self._simplex_attr[k]["values"]}):
         S = self.simplices(d, c).cpu().numpy()
         part = pd.DataFrame({f"node_{j}": self.node_ids[c][S[:, j]] for j in range(d + 1)})
         for k in names:
            v = self.get_simplex_attribute(k, c)
            part[k] = v if isinstance(v, np.ndarray) else v.cpu().numpy()
         parts.append(part[part[names].notna().any(axis = 1).to_numpy()])
      return pd.concat(parts, ignore_index = True)

   def _other(self, component):
      """
      Number of hyperedges or facets (stored nodes of type 1).

      :param component: Component index, or ``None`` for all components.
      :return: Count.
      """
      if component is None:
         return sum(self._other(c) for c in range(len(self.components)))
      return self.components[component].num_nodes - int(self.bipartite_split[component])

   def number_of_edges(self, component = None, kind = "all"):
      """
      Number of edges, as given in input: in undirected networks each edge counts once, although it
      is stored in both directions. Parallel edges and self loops count. In hypergraphs and
      simplicial complexes, the edges are the memberships of nodes in hyperedges or facets.

      :param component: Index of the component (0 is the largest), or ``None`` for all components.
      :param kind: In multilayer networks, ``"all"`` edges, ``"intra"`` (intra-layer edges only)
         or ``"inter"`` (interlayer edges only: couplings and the others).
      :return: Number of edges.
      :raises ValueError: If ``kind`` is not valid.
      """
      if kind not in ("all", "intra", "inter"):
         raise ValueError(f"unknown kind of edges: {kind}")
      if component is None:
         return sum(self.number_of_edges(c, kind) for c in range(len(self.components)))
      ei = self.components[component].edge_index
      m = ei.shape[1] if self.directed else (ei.shape[1] + int((ei[0] == ei[1]).sum())) // 2
      if kind == "all":
         return m
      inter = int(self.interlayer_mask(component).sum()) // (1 if self.directed else 2)
      return inter if kind == "inter" else m - inter

   def edges(self, component = 0, labels = False, data = False):
      """
      Iterate over the edges, as given in input: in undirected networks each edge comes once
      (the reverse copies stored by :func:`load_network` are left out); parallel edges and self
      loops come as they are. In hypergraphs and simplicial complexes, the edges are the
      memberships: (node, hyperedge or facet), or (hyperedge, node) for the heads of directed
      hyperedges, with their attributes.

      * By default, an edge is a pair ``(i, j)`` of the indices of its endpoints in the component,
        the internal ids of the nodes, as in ``edge_index``; with ``component = None``, the edges
        of all the components, as pairs of internal ids ``((c, i), (c, j))``.
      * With ``labels = True``, the input ids of the endpoints instead (``(entity, layer)`` copies
        in multilayer networks).
      * With ``data = True``, a third element: a dictionary of the edge attributes of the edge
        (numeric and qualitative), by name; with ``data`` the name of an edge attribute, its value.

      The edges are read from the device once, so iterating is a plain Python loop.

      :param component: Index of the component (0 is the largest), or ``None`` for all components.
      :param labels: Whether to give the endpoints by their input ids.
      :param data: ``False``, ``True`` for all the edge attributes, or the name of one.
      :return: Iterator over the edges, as tuples ``(u, v)`` or ``(u, v, d)``.
      :raises KeyError: If there is no edge attribute named ``data``.
      :raises IndexError: If there is no such component.

      Example:

      .. code-block:: python

         for i, j in net.edges():                          # component 0, internal indices
            ...
         for (c, i), (c, j) in net.edges(None):            # all components, internal ids
            ...
         for u, v, w in net.edges(labels = True, data = "weight"):
            print(f"{u} -> {v}: {w}")
         for u, v, d in net.edges(None, labels = True, data = True):
            d["weight"], d["sign"]
         edges = list(net.edges(labels = True))
      """
      key = None if isinstance(data, bool) or data in self.qualitative_edge_attributes else self._edge_column(data)
      if component is not None and not -len(self.components) <= component < len(self.components):
         raise IndexError(f"no component {component}: the network has {len(self.components)}")
      comps = range(len(self.components)) if component is None else [component]
      return self._edges(comps, component is None, labels, data, key)

   def _edges(self, comps, ids, labels, data, key):
      """
      Generator behind :meth:`edges`.

      :param comps: Component indices.
      :param ids: Whether to give endpoints as internal ids ``(c, i)``.
      :param labels: Whether to give endpoints by input id.
      :param data: As in :meth:`edges`.
      :param key: Column of the edge attribute given by ``data``, or ``None``.
      :return: Iterator over the edges.
      """
      for c in comps:
         ei, X = self._input_edges(c)
         s, t = ei.cpu().numpy()
         if labels:
            names = self.node_ids[c]
            s, t = names[s].tolist(), names[t].tolist()
         elif ids:
            s, t = [(c, i) for i in s.tolist()], [(c, j) for j in t.tolist()]
         else:
            s, t = s.tolist(), t.tolist()
         o, m = int(self._edge_offsets()[c]), len(s)
         qual = {a: np.asarray(self.qualitative_edge_attr[a].iloc[o:o + m], dtype = object).tolist() for a in self.qualitative_edge_attributes}
         if data is False:
            yield from zip(s, t)
         elif key is not None:
            yield from zip(s, t, X[:, key].cpu().tolist())
         elif data is not True:
            yield from zip(s, t, qual[data])
         else:
            names = self.edge_attributes
            rows = (dict(zip(names, row)) for row in X.cpu().tolist())
            yield from zip(s, t, ({**r, **{a: q[e] for a, q in qual.items()}} for e, r in enumerate(rows)))

   @property
   def network_attributes(self):
      """
      Network attributes: values of the network as a whole, by name (a dictionary, made empty on
      first use, also for networks pickled before it existed).
      """
      found = self.__dict__.get("_network_attributes")
      if found is None:
         found = self.__dict__["_network_attributes"] = {}
      return found

   @network_attributes.setter
   def network_attributes(self, values):
      self.__dict__["_network_attributes"] = dict(values)

   def number_of_components(self):
      """
      Number of weakly connected components, isolated nodes included (each is a component).

      :return: Number of components.
      """
      return len(self.components)

   def is_planar(self, component = None):
      """
      Whether the network is planar: whether it can be drawn on the plane without edge crossings.

      Left-Right planarity test (de Fraysseix and Rosenstiehl, 1982; Brandes, 2009), linear in the
      size of each component, in plain Python on the CPU (about 10 seconds for 600,000 edges).
      Edge directions, self loops, parallel edges and weights do not matter. A network is planar
      if all its components are. In multilayer networks the test is on the supra-graph,
      interlayer edges included (a layer alone is tested on :func:`~graphoskop.layer_network`).

      :param component: Index of the component (0 is the largest), or ``None`` for the whole
         network.
      :return: ``True`` if planar.
      :raises ValueError: For hypergraphs and simplicial complexes (test their incidence graph,
         :func:`~graphoskop.incidence_network`, or their clique expansion).

      Example:

      .. code-block:: python

         import graphoskop as gsk

         net = gsk.load_network("edges.tsv")
         net.is_planar()
         net.is_planar(component = 0)   # largest component only
      """
      from .planarity import _planar_edges
      if self.higher_order is not None:
         raise ValueError("planarity is not defined for hypergraphs and simplicial complexes: test gsk.incidence_network(net) or gsk.clique_expansion(net)")
      for c in range(len(self.components)) if component is None else [component]:
         s, t = self.components[c].edge_index.cpu().numpy()
         if not _planar_edges(s, t):
            return False
      return True

   def to_pandas_dataframes(self):
      """
      Edges and nodes of all components, with their attributes, as :class:`pandas.DataFrame`.

      The edge table has columns ``source`` and ``target`` (input node ids), then one column per
      numeric edge attribute, then one per qualitative edge attribute (with its values). Edges are
      grouped by component, in input order within each component. In undirected networks each
      edge appears once, as in the input (the reverse copies stored by :func:`load_network` are
      dropped).

      The node table is returned only if there are node attributes (always in bipartite networks,
      which have :data:`BIPARTITE`). Nodes are in the network wide node order. Wide node tables
      give a ``node`` column, then one column per numeric attribute, then one (categorical) column
      per qualitative attribute, with a row for every node and NaN for missing values. Long node
      tables give columns ``node``, ``attribute`` and ``value``, with a row for every stored value
      (numeric values first). Both tables can be passed back to :func:`load_network`, with the same
      ``node_format`` and ``bipartite``. Nodes without edges are kept only in the node table, so
      they are lost if there are no node attributes.

      Multilayer networks always give three tables, ``(edges, interlayer, nodes)``, which load back
      with ``multilayer = True`` and ``interlayer_edges = interlayer`` (and no ``coupling``: the
      couplings are in ``interlayer``):

      * ``edges``: intra-layer edges, with columns ``source``, ``target`` (entities), ``layer``,
        then the edge attributes;
      * ``interlayer``: interlayer edges (couplings included), with columns ``source``,
        ``source_layer``, ``target``, ``target_layer``, then the edge attributes;
      * ``nodes``: one node per copy, with columns ``node`` (entity) and ``layer``, then the
        attributes as above. In long format, a copy without any value gets a row with a missing
        attribute and value, so that copies without edges are not lost.

      Hypergraphs and simplicial complexes (see :doc:`higher_order`) always give three tables,
      ``(memberships, nodes, hyperedges)`` or ``(memberships, nodes, simplices)``, which load back
      with :func:`~graphoskop.load_hypergraph` (directed hypergraphs with ``directed = True``) or
      :func:`~graphoskop.load_simplicial_complex`, in the same ``node_format``:

      * ``memberships``: columns ``node`` and ``hyperedge`` (the label) or ``simplex`` (the position
        of the facet, from 0, in the network wide order), then ``direction`` (``"tail"`` or
        ``"head"``) in directed hypergraphs, then the membership attributes;
      * ``nodes``: the node table, without :data:`BIPARTITE`, with the attributes that have values
        on some node;
      * ``hyperedges`` (``simplices``): the same for the hyperedges (facets), with their label
        (position) in a first column ``hyperedge`` (``simplex``).

      In long format, a node, hyperedge or facet without any value gets a row with a missing
      attribute and value, so that isolated nodes and empty hyperedges are not lost.

      :return: The edge table, or ``(edges, nodes)`` if there are node attributes, or
         ``(edges, interlayer, nodes)`` for multilayer networks, or three tables for hypergraphs
         and simplicial complexes.
      :raises ValueError: If an attribute is named like one of the id columns.

      Example:

      .. code-block:: python

         import graphoskop as gsk

         net = gsk.load_network("edges.tsv", "nodes.tsv")
         gsk.noise_corrected(net)
         edges, nodes = net.to_pandas_dataframes()
         edges.to_csv("scored_edges.tsv", sep = "\\t", index = False)
      """
      return self._dataframes()

   def _dataframes(self, categorical = False):
      """
      Body of :meth:`to_pandas_dataframes`; with ``categorical``, the qualitative node attributes of
      wide tables stay categorical columns (for tables loaded back into a network: no new
      factorization of their values).
      """
      if self.higher_order is not None:
         return self._higher_order_tables()
      ml = self.layer_labels is not None
      if not self.components and not ml:   # an empty network: empty tables
         edges = pd.DataFrame({k: pd.Series(dtype = np.int64 if k in ("source", "target") else object if k in self.qualitative_edge_attributes else float) for k in ["source", "target", *self.edge_attributes, *self.qualitative_edge_attributes]})
         if not self.node_attributes and not self.qualitative_node_attributes:
            return edges
         columns = [*self.node_attributes, *self.qualitative_node_attributes] if self.node_format == "wide" else ["attribute", "value"]
         return edges, pd.DataFrame({k: pd.Series(dtype = np.int64 if k == "node" else float if k in self.node_attributes or k == "value" else object) for k in ["node", *columns]})
      src, tgt, attr, ls, lt = [], [], [], [], []
      for c, data in enumerate(self.components):
         ei, X = self._input_edges(c)
         ei = ei.cpu().numpy()
         ids = self.entity_ids[data.entity.cpu().numpy()] if ml else self.node_ids[c]
         src.append(ids[ei[0]])
         tgt.append(ids[ei[1]])
         attr.append(X.cpu().numpy())
         if ml:
            lay = data.layer.cpu().numpy()
            ls.append(lay[ei[0]])
            lt.append(lay[ei[1]])
      edges = pd.DataFrame(np.concatenate(attr), columns = self.edge_attributes)
      for a in self.qualitative_edge_attributes:   # same rows: the input edges, in order
         edges[a] = np.asarray(self.qualitative_edge_attr[a], dtype = object)
      edges.insert(0, "target", np.concatenate(tgt))
      edges.insert(0, "source", np.concatenate(src))
      if ml:
         ls, lt = np.concatenate(ls), np.concatenate(lt)
         labels = _label_array(self.layer_labels)
         inter = ls != lt
         interlayer = edges[inter].reset_index(drop = True)
         interlayer.insert(1, "source_layer", labels[ls[inter]])
         interlayer.insert(3, "target_layer", labels[lt[inter]])
         edges = edges[~inter].reset_index(drop = True)
         edges.insert(2, LAYER, labels[ls[~inter]])
      elif not self.node_attributes and not self.qualitative_node_attributes:
         return edges
      idc = _id_columns(self)
      Q = self.qualitative_node_attr
      if self.node_format == "wide":
         nodes = pd.DataFrame(np.concatenate([d.node_attr.cpu().numpy() for d in self.components]), columns = self.node_attributes)
         nodes = pd.concat([nodes, pd.DataFrame({a: Q[a].array if categorical else Q[a].to_numpy() for a in self.qualitative_node_attributes}, index = nodes.index)], axis = 1)   # all the columns at once
         for k in reversed(list(idc)):
            nodes.insert(0, k, idc[k])
         return (edges, interlayer, nodes) if ml else (edges, nodes)
      names = np.array(self.node_attributes, dtype = object)
      pos, attribute, value = [], [], []
      for data, off in zip(self.components, self.node_offsets):
         with _quiet_sparse():
            X = data.node_attr.to_sparse_coo()
         r, c = X.indices().cpu().numpy()
         pos.append(r + off)
         attribute.append(names[c])
         value.append(X.values().cpu().numpy().astype(object))
      cols, vals = _explode({"node": Q["node"].to_numpy(), "attribute": np.asarray(Q["attribute"], dtype = object)}, np.asarray(Q["value"], dtype = object))   # one row per community of a node
      pos.append(cols["node"])
      attribute.append(cols["attribute"])
      value.append(vals)
      if ml:   # copies without values, so that they are not lost
         bare = np.ones(int(self.node_offsets[-1]), dtype = bool)
         for p in pos:
            bare[p] = False
         bare = np.flatnonzero(bare)
         pos.append(bare)
         attribute.append(np.full(len(bare), np.nan, dtype = object))
         value.append(np.full(len(bare), np.nan, dtype = object))
      pos = np.concatenate(pos)
      nodes = pd.DataFrame({**{k: v[pos] for k, v in idc.items()}, "attribute": np.concatenate(attribute), "value": np.concatenate(value)})
      if not self.qualitative_node_attributes:
         nodes["value"] = nodes["value"].astype(np.float32)
      return (edges, interlayer, nodes) if ml else (edges, nodes)

   def _higher_order_tables(self):
      """
      Tables of a hypergraph or simplicial complex (see :meth:`to_pandas_dataframes`).

      :return: ``(memberships, nodes, hyperedges)`` or ``(memberships, nodes, simplices)``.
      """
      from .higher_order import incidence_network
      edges, nodes = incidence_network(self).to_pandas_dataframes()
      name, labels = _side_label(self)
      node, other, tail = [], [], []
      ho = np.cumsum([0] + [d.num_nodes - k for d, k in zip(self.components, self.bipartite_split)])
      for c, k in enumerate(self.bipartite_split):
         s, t = self._input_edges(c)[0].cpu().numpy()
         first = s < k   # the node is the source: undirected memberships, and tails
         node.append(self.node_ids[c][np.where(first, s, t)])
         other.append(np.where(first, t, s) - k + ho[c])
         tail.append(first)
      edges = edges.drop(columns = ["source", "target"])
      edges.insert(0, name, labels[np.concatenate(other)] if len(labels) else np.zeros(0, dtype = object))
      edges.insert(0, "node", np.concatenate(node))
      if self.directed:
         edges.insert(2, "direction", np.where(np.concatenate(tail), "tail", "head"))
      if self.node_format == "wide":
         kind = _node_types(self).astype(bool)
         nodes = nodes.drop(columns = [BIPARTITE])
         sides = [nodes[~kind].reset_index(drop = True), nodes[kind].reset_index(drop = True)]
         sides = [x[[x.columns[0]] + [a for a in x.columns[1:] if x[a].notna().any()]] for x in sides]   # attributes with values on that side
      else:
         sides = list(_long_sides(self, nodes))
      if len(sides[1]):
         pos = dict(zip(np.concatenate([x[k:] for x, k in zip(self.node_ids, self.bipartite_split)]).tolist(), range(len(labels))))
         sides[1]["node"] = labels[[pos[x] for x in sides[1]["node"].tolist()]]
      sides[1] = sides[1].rename(columns = {"node": name})
      return edges, sides[0], sides[1]


def _side_label(net):
   """
   Name of the type 1 items of a hypergraph or simplicial complex, and their label in tables.

   :param net: Hypergraph or simplicial complex.
   :return: ``"hyperedge"`` or ``"simplex"``, and the label of each type 1 node in the network
      wide order of the type 1 nodes (hyperedge labels, or facet positions).
   """
   other = np.concatenate([x[k:] for x, k in zip(net.node_ids, net.bipartite_split)])
   if net.higher_order == "hypergraph":
      return "hyperedge", _objects([h.label for h in other])
   return "simplex", np.arange(len(other))


def _long_sides(net, nodes):
   """
   Long node table of the incidence graph split into nodes and hyperedges (facets), without
   :data:`BIPARTITE`, with a declaration row (missing attribute and value) for every item without
   values.

   :param net: Hypergraph or simplicial complex.
   :param nodes: Long node table of the incidence graph (column ``node`` with the ids).
   :return: The two tables, with the ids as in the network (``Hyperedge``, ``Simplex``).
   """
   kind = nodes["attribute"].to_numpy(object) == BIPARTITE
   ids = nodes["node"]
   bare = kind & ~ids.isin(set(ids[~kind].tolist())).to_numpy()
   nodes = nodes[~kind | bare].copy()
   nodes.loc[bare[~kind | bare], ["attribute", "value"]] = np.nan
   other = np.fromiter((isinstance(x, _HigherOrderId) for x in nodes["node"]), bool, len(nodes))
   return nodes[~other].reset_index(drop = True), nodes[other].reset_index(drop = True)


@contextlib.contextmanager
def _quiet_sparse():
   """
   Context for creating sparse CSR tensors without warnings.

   Explicitly disables sparse invariant checks (the library only builds valid tensors, from
   canonical scipy CSR matrices or coalesced COO tensors) and silences the beta state warning.
   The global setting is used because some torch versions warn even when
   ``check_invariants = False`` is passed.
   """
   with warnings.catch_warnings(), torch.sparse.check_sparse_tensor_invariants(enable = False):
      warnings.filterwarnings("ignore", message = "Sparse CSR tensor support is in beta state")
      yield


def _is_numeric(values):
   """
   Whether values can be stored as a numeric attribute.

   :param values: Vector (:class:`torch.Tensor`, :class:`numpy.ndarray` or list).
   :return: ``True`` for tensors and for arrays of numbers or booleans.
   """
   if isinstance(values, torch.Tensor):
      return True
   try:
      a = np.asarray(values)
   except ValueError:   # ragged nested values, e.g. lists of communities
      return False
   return a.ndim == 1 and a.dtype.kind in "biuf"


def _objects(values):
   """
   Values as a 1-dimensional NumPy object array (tuples stay single values).
   """
   if isinstance(values, torch.Tensor):
      values = values.cpu().numpy()
   return pd.Series(list(values), dtype = object).to_numpy()


def _encode_tables(*tables):
   """
   Qualitative edge attributes of tables of edge attributes (columns that are not numbers or
   booleans), replaced by category codes shared by all the tables, columns matched by name, so
   that they follow the rows of the numeric attributes until :func:`_load` turns them into a
   qualitative edge table.

   :param tables: Tables (or ``None``); they are not modified.
   :return: ``(tables, categories)``: the tables with codes, and a dictionary from qualitative
      attribute name to its categories, in order of first appearance.
   """
   tables = [None if t is None else t.copy() for t in tables]
   names = []
   for t in tables:
      if t is not None:
         names += [a for a in t.columns if a not in _numeric(t).columns and a not in names]
   cats = {}
   for a in names:
      parts = [t[a] for t in tables if t is not None and a in t.columns]
      c, uniques = pd.factorize(pd.Series(pd.concat(parts, ignore_index = True).tolist(), dtype = object))
      c = np.where(c < 0, np.nan, c).astype(np.float32)
      cats[a] = _objects(uniques)
      start = 0
      for t in tables:
         if t is not None and a in t.columns:
            t[a] = c[start:start + len(t)]
            start += len(t)
   return tables, cats


def _codes_values(codes, cats):
   """
   Values from float category codes (NaN for missing values).

   :return: NumPy object array, NaN for missing values.
   """
   out = np.full(len(codes), np.nan, dtype = object)
   ok = ~np.isnan(codes)
   out[ok] = cats[codes[ok].astype(np.int64)]
   return out


def _distinct(values):
   """
   Distinct values of a qualitative attribute over merged nodes or edges, several values of an
   item (tuples, lists, sets) included.

   :param values: Iterable of values.
   :return: NaN if there are none, the value if there is one, otherwise a tuple of them, in order
      of first appearance.
   """
   out = []
   for x in values:
      if isinstance(x, (tuple, list, set, frozenset)):
         out.extend(x)
      elif not pd.isna(x):
         out.append(x)
   out = list(dict.fromkeys(out))
   return np.nan if not out else out[0] if len(out) == 1 else tuple(out)


def _take_edges(Q, rows):
   """
   Rows of a qualitative edge table (see :attr:`Network.qualitative_edge_attr`).

   :param Q: Table.
   :param rows: Row positions; -1 gives missing values.
   :return: New table, same categories.
   """
   rows = np.asarray(rows, dtype = np.int64)
   out = {}
   for a in Q.columns:
      c = Q[a].cat.codes.to_numpy()[rows.clip(min = 0)]
      out[a] = pd.Categorical.from_codes(np.where(rows >= 0, c, -1), dtype = Q[a].dtype)
   return pd.DataFrame(out, index = pd.RangeIndex(len(rows)))


def _edge_frame(columns, m):
   """
   Qualitative edge table from value arrays.

   :param columns: Dictionary from attribute name to an object array of ``m`` values.
   :param m: Number of edges.
   :return: Table of categorical columns.
   """
   return pd.DataFrame({a: pd.Categorical(v) for a, v in columns.items()}, index = pd.RangeIndex(m))


def _membership(v):
   """
   A qualitative value, with a collection of values (list, tuple, set, array: e.g. the
   communities of a node in several) as a tuple of its distinct values, in order (sorted for
   sets), and a collection of one value as that value. Strings are single values.

   :param v: Value.
   :return: The value, a tuple of two or more values, or NaN for an empty collection.
   """
   if isinstance(v, (str, bytes)) or not isinstance(v, (list, tuple, set, frozenset, np.ndarray, pd.Series)):
      return v
   items = list(v)
   if isinstance(v, (set, frozenset)):
      try:
         items = sorted(items)
      except TypeError:
         pass
   items = list(dict.fromkeys(x.item() if isinstance(x, np.generic) else x for x in items if not (x is None or (isinstance(x, float) and np.isnan(x)))))
   return np.nan if not items else items[0] if len(items) == 1 else tuple(items)


def _memberships(values):
   """
   Qualitative values as a one dimensional object array, collections normalized by
   :func:`_membership` (only scanned when the values are not all strings or numbers).

   :param values: Sequence of values.
   :return: :class:`numpy.ndarray` of objects.
   """
   x = np.asarray(values, dtype = object) if hasattr(values, "__array__") else None   # arrays (also categorical) at once
   v = pd.Series(x if x is not None and x.ndim == 1 else list(values), dtype = object)
   if pd.api.types.infer_dtype(v, skipna = True) in ("string", "integer", "floating", "mixed-integer-float", "boolean", "empty"):
      return v.to_numpy()
   try:   # each distinct value once
      code, uniq = pd.factorize(v)
   except TypeError:   # lists, sets: not hashable
      return v.map(_membership).to_numpy()
   out = np.empty(len(uniq) + 1, dtype = object)
   out[:-1] = [_membership(x) for x in uniq]
   out[-1] = np.nan
   return out[code]


def _explode(columns, value):
   """
   Rows of a long table with one row per value of every collection (tuple) of values.

   :param columns: Dictionary of the other columns, arrays aligned with ``value``.
   :param value: Object array of values, some of them tuples.
   :return: The columns and the values, repeated and flattened.
   """
   size = np.fromiter((len(x) if isinstance(x, tuple) else 1 for x in value), dtype = np.int64, count = len(value))
   if (size == 1).all():
      return columns, value
   flat = np.empty(int(size.sum()), dtype = object)
   flat[:] = [y for x in value for y in (x if isinstance(x, tuple) else (x,))]
   return {k: np.repeat(np.asarray(c), size) for k, c in columns.items()}, flat


def _merge_values(Q):
   """
   Long qualitative rows with the several values of a node and attribute merged into a tuple
   (a node in several communities).

   :param Q: Table with columns ``node``, ``attribute`` and ``value``.
   :return: Table with one row per node and attribute.
   """
   dup = Q.duplicated(["node", "attribute"], keep = False).to_numpy()
   if not dup.any():
      return Q
   merged = Q[dup].groupby(["node", "attribute"], sort = False)["value"].agg(lambda x: _membership(tuple(x))).reset_index()
   return pd.concat([Q[~dup], merged], ignore_index = True)


def _categorize(Q):
   """
   Long qualitative table with categorical ``attribute`` and ``value`` columns, sorted by node.

   :param Q: Table with columns ``node``, ``attribute`` and ``value``.
   :return: The table.
   """
   Q = Q.sort_values("node", kind = "stable", ignore_index = True)
   Q["attribute"] = pd.Categorical(np.asarray(Q["attribute"], dtype = object))
   Q["value"] = pd.Categorical(np.asarray(Q["value"], dtype = object))
   return Q


def _empty_qualitative(n, node_format):
   """
   Qualitative node table without attributes.

   :param n: Number of nodes.
   :param node_format: ``"wide"`` or ``"long"``.
   :return: The table.
   """
   if node_format == "wide":
      return pd.DataFrame(index = pd.RangeIndex(n))
   return _categorize(pd.DataFrame({"node": np.empty(0, dtype = np.int64), "attribute": [], "value": []}))


def _label_array(labels):
   """
   Layer labels as an array that can be indexed by layer positions.

   :param labels: Layer labels.
   :return: :class:`numpy.ndarray` (numeric if all labels are numbers, object otherwise).
   """
   return pd.Index(list(labels)).to_numpy()


def _node_codes(net):
   """
   Layer and entity of every node of a multilayer network.

   :param net: Network.
   :return: Two int64 :class:`numpy.ndarray` in the network wide node order (positions in
      ``net.layer_labels`` and ``net.entity_ids``), or ``None`` if the network is not multilayer.
   """
   if net.layer_labels is None:
      return None
   return tuple(np.concatenate([getattr(d, a).cpu().numpy() for d in net.components]) for a in ("layer", "entity"))


def _id_columns(net, rows = None):
   """
   Id columns of the node table: ``node`` and, in multilayer networks, ``layer`` (with ``node``
   the entity).

   :param net: Network.
   :param rows: Positions of the nodes in the network wide node order, or ``None`` for all.
   :return: Dictionary from column name to :class:`numpy.ndarray`.
   """
   if net.layer_labels is None:
      ids = np.concatenate(net.node_ids)
      return {"node": ids if rows is None else ids[rows]}
   lay, ent = _node_codes(net)
   if rows is not None:
      lay, ent = lay[rows], ent[rows]
   return {"node": net.entity_ids[ent], LAYER: _label_array(net.layer_labels)[lay]}


def _column(columns, col):
   """
   Resolve a column given either by name or by position.

   :param columns: Column names.
   :param col: Column name or numeric position.
   :return: Column name.
   """
   return col if col in columns else columns[col]


def _uncommented(table, comment):
   """
   A table file without its comment lines (lines starting with ``comment``, after any leading
   white space), as a text stream; a DataFrame, or a file when ``comment`` is empty, as it is.
   """
   if isinstance(table, pd.DataFrame) or not comment:
      return table
   with open(table, encoding = "utf-8", errors = "replace") as f:
      return io.StringIO("".join(line for line in f if not line.lstrip().startswith(comment)))


def _read(table, sep, header, text, comment = "#"):
   """
   Read a table, parsing some columns as strings and the others as numbers where possible.

   Columns whose non-missing values are all numeric are parsed directly as numbers, which needs a
   few bytes per value instead of a Python string object per value. The type of a column is
   decided on the whole file (``low_memory = False``), not chunk by chunk: otherwise a column with
   numbers and text gets numbers in some chunks and strings in others (``3`` and ``"3"``, two
   values of a qualitative attribute), with a :class:`pandas.errors.DtypeWarning`. A
   :class:`pandas.DataFrame` is used as it is, without copying it.

   :param table: File path or :class:`pandas.DataFrame`.
   :param sep: Column separator.
   :param header: Header row (0) or ``None``.
   :param text: Names or positions of the columns to read as strings.
   :param comment: Lines starting with it are skipped (see :func:`_uncommented`).
   :return: Table, and the names of the ``text`` columns.
   """
   if isinstance(table, pd.DataFrame):
      return table, [_column(table.columns, c) for c in text]
   table = _uncommented(table, comment)
   columns = pd.read_csv(table, sep = sep, header = header, nrows = 0).columns
   if hasattr(table, "seek"):
      table.seek(0)
   names = [_column(columns, c) for c in text]
   return pd.read_csv(table, sep = sep, header = header, dtype = {c: str for c in names}, low_memory = False), names


def _read_nodes(nodes, sep, header, columns, node_format, multilayer, comment = "#"):
   """
   Read the node table, with its key columns first, in the order the loader expects: node id (or
   entity, then layer, if multilayer), then the attributes (wide), or the attribute name and the
   value (long).

   :param nodes: File path or :class:`pandas.DataFrame`.
   :param sep: Column separator.
   :param header: Header row (0) or ``None``.
   :param columns: Names or positions of the key columns (see :func:`load_network`), or ``None``
      for the first ones.
   :param node_format: ``"wide"`` or ``"long"``.
   :param multilayer: Whether the network is multilayer.
   :param comment: Lines starting with it are skipped.
   :return: Table (a DataFrame given in that order is used as it is, without copying it).
   :raises ValueError: If ``columns`` does not have one name or position per key column.
   """
   k = (2 if multilayer else 1) + (2 if node_format == "long" else 0)
   cols = list(range(k)) if columns is None else [columns] if isinstance(columns, (str, int)) else list(columns)
   if len(cols) != k:
      what = ("entity, layer" if multilayer else "node id") + (", attribute name, value" if node_format == "long" else "")
      raise ValueError(f"node_columns must give {k} column(s) ({what}), got {columns!r}")
   if not isinstance(nodes, pd.DataFrame):
      nodes = _uncommented(nodes, comment)
      names = pd.read_csv(nodes, sep = sep, header = header, nrows = 0).columns
      if hasattr(nodes, "seek"):
         nodes.seek(0)
   else:
      names = nodes.columns
   cols = [_column(names, c) for c in cols]
   nodes = _read(nodes, sep, header, cols[:1] + cols[k - 2:k - 1] if node_format == "long" else cols[:1], None)[0]
   if cols == list(nodes.columns[:k]):
      return nodes
   return nodes[cols] if node_format == "long" else nodes[cols + [c for c in nodes.columns if c not in cols]]


def _same_ids(tables):
   """
   Tables whose node id columns mix integers and strings (e.g. an edge list read from a file,
   whose ids are strings, and a node table given as a DataFrame with integer ids, or a column with
   both), with the integer ids as strings, so that the same id matches in all of them.

   :param tables: List of ``(table or None, id column names)``.
   :return: The tables, those with integer ids converted as copies (the given ones are not
      modified).
   """
   ids = [t[c] for t, cs in tables if t is not None for c in cs]
   ints = lambda x: pd.api.types.is_integer_dtype(x) or (x.dtype == object and x.map(lambda v: isinstance(v, (int, np.integer))).any())
   if all(pd.api.types.is_numeric_dtype(x) for x in ids) or not any(ints(x) for x in ids):
      return [t for t, _ in tables]
   cast = lambda t, cs: {c: t[c].map(lambda v: str(v) if isinstance(v, (int, np.integer)) else v) for c in cs if ints(t[c])}
   return [t.assign(**cast(t, cs)) if t is not None and cast(t, cs) else t for t, cs in tables]


def _numeric(df):
   """
   Keep the columns of a table whose non-missing values are all numeric or boolean.

   :param df: Table.
   :return: Table of the numeric columns.
   """
   return df.select_dtypes(["number", "bool"])


def _positions(perm):
   """
   Inverse of a permutation.

   :param perm: Node order (integer ids in component order).
   :return: Position of each integer id in that order.
   """
   row = np.empty(len(perm), dtype = np.int64)
   row[perm] = np.arange(len(perm))
   return row


def _block(x, start, size, device):
   """
   Extract the rows of a component from a node attribute matrix.

   :param x: Dense :class:`numpy.ndarray` or canonical :class:`scipy.sparse.csr_matrix`.
   :param start: First row of the component.
   :param size: Number of rows of the component.
   :param device: Device of the returned tensor.
   :return: Dense tensor, or sparse CSR tensor if ``x`` is sparse.
   """
   b = x[start:start + size]
   if not sp.issparse(b):
      return torch.tensor(b, device = device)
   with _quiet_sparse():
      return torch.sparse_csr_tensor(torch.tensor(b.indptr, dtype = torch.long), torch.tensor(b.indices, dtype = torch.long), torch.tensor(b.data), size = b.shape, device = device)


def _release_memory():
   """
   Return memory freed after loading to the operating system (glibc only).

   Parsing large tables leaves freed memory in the allocator's heap, where later large allocations
   (such as a dense result matrix) cannot use it; trimming the heap makes it available again.
   """
   try:
      ctypes.CDLL("libc.so.6").malloc_trim(0)
   except (OSError, AttributeError):
      pass


def _node_order(s, t, n, types = None, layer = None):
   """
   Node order of :func:`_build`: weakly connected components sorted by size (ties in order of
   their first node), then, within each component, nodes by type (bipartite networks), by layer
   (multilayer networks) and by integer id. It does not depend on the order of the edges.

   :param s: Source of each edge, integer ids from 0 to ``n - 1``.
   :param t: Target of each edge.
   :param n: Number of nodes.
   :param types: Node type of each integer id, or ``None``.
   :param layer: Layer of each integer id, or ``None``.
   :return: Component of each integer id, and the node order (integer ids in network wide order).
   """
   adj = sp.coo_matrix((np.ones(len(s)), (s, t)), shape = (n, n))
   labels_cc = connected_components(adj, directed = True, connection = "weak")[1]
   del adj
   sizes = np.bincount(labels_cc)
   rank = np.empty_like(sizes)
   rank[np.argsort(-sizes, kind = "stable")] = np.arange(len(sizes))
   comp = rank[labels_cc]
   return comp, np.lexsort(tuple(k for k in (layer, types, comp) if k is not None))


def _build(s, t, names, ea, edge_attributes, node_table, node_attributes, directed, device, qualitative_table = None, qualitative_attributes = (), node_format = "wide", types = None, labels = None, ml = None, qualitative_edges = None):
   """
   Network from edges between integer node ids: split into weakly connected components, sorted
   by size, with nodes ordered by component (then by type in bipartite networks, then by layer in
   multilayer networks) and edges grouped by component in input order.

   :param s: Source of each edge, integer ids from 0 to ``len(names) - 1``.
   :param t: Target of each edge.
   :param names: Node ids, by integer id (:class:`numpy.ndarray`).
   :param ea: Numeric edge attributes, ``m`` by ``k`` float32 :class:`numpy.ndarray`.
   :param edge_attributes: Numeric edge attribute names.
   :param node_table: Function taking the node order (integer ids in network wide order) and
      returning the numeric node attribute matrix with rows in that order (dense
      :class:`numpy.ndarray` or canonical :class:`scipy.sparse.csr_matrix`), or ``None`` if there
      are no node attributes.
   :param node_attributes: Numeric node attribute names.
   :param directed: Whether the edges are directed; if not, reverse copies are added.
   :param device: Device of the tensors.
   :param qualitative_table: Function taking the node order and returning the qualitative node
      table (see :attr:`Network.qualitative_node_attr`) in that order, or ``None``.
   :param qualitative_attributes: Qualitative node attribute names.
   :param node_format: ``"wide"`` or ``"long"``.
   :param types: Node type (0 or 1) of each integer id in bipartite networks, ``None`` otherwise.
   :param labels: Values of :data:`BIPARTITE` of type 0 and type 1, in bipartite networks.
   :param ml: In multilayer networks, ``(layer, entity, layer_labels, entity_ids)``: layer and
      entity (positions in ``layer_labels`` and ``entity_ids``) of each integer id; ``None``
      otherwise.
   :param qualitative_edges: Qualitative edge table (see :attr:`Network.qualitative_edge_attr`)
      with one row per edge, in the order of ``s`` and ``t``, or ``None``.
   :return: The :class:`Network`.
   """
   n = len(names)
   comp, perm = _node_order(s, t, n, types, None if ml is None else ml[0])
   counts = np.bincount(comp)
   starts = np.cumsum(counts) - counts
   local = np.empty(n, dtype = np.int64)
   local[perm] = np.arange(n) - starts[comp[perm]]
   x = np.empty((n, 0), dtype = np.float32) if node_table is None else node_table(perm)
   q = _empty_qualitative(n, node_format) if qualitative_table is None else qualitative_table(perm)

   # edges grouped by component, input order kept
   ecomp = comp[s]
   eperm = np.argsort(ecomp, kind = "stable")
   ecounts = np.bincount(ecomp, minlength = len(counts))
   del ecomp
   estarts = np.cumsum(ecounts) - ecounts

   components = []
   for c in range(len(counts)):
      e = eperm[estarts[c]:estarts[c] + ecounts[c]]
      src, dst = local[s[e]], local[t[e]]
      keep = np.zeros(0, dtype = np.int64) if directed else np.flatnonzero(src != dst)
      n = len(e)
      ei = np.empty((2, n + len(keep)), dtype = np.int64)   # input edges, then reverses (no self loops)
      ei[0, :n], ei[1, :n] = src, dst
      np.take(dst, keep, out = ei[0, n:])
      np.take(src, keep, out = ei[1, n:])
      del src, dst
      w = ea[e] if directed else np.concatenate([ea[e], ea[e[keep]]])
      data = Data(edge_index = torch.from_numpy(ei).to(device), edge_attr = torch.from_numpy(w).to(device), node_attr = _block(x, starts[c], counts[c], device), num_nodes = int(counts[c]))
      if ml is not None:
         block = perm[starts[c]:starts[c] + counts[c]]
         data.layer = torch.as_tensor(ml[0][block], dtype = torch.long, device = device)
         data.entity = torch.as_tensor(ml[1][block], dtype = torch.long, device = device)
      components.append(data)

   node_map = dict(zip(names.tolist(), zip(comp.tolist(), local.tolist())))
   node_ids = np.split(names[perm], np.cumsum(counts)[:-1])
   split = None if types is None else np.bincount(comp[types == 0], minlength = len(counts)).tolist()
   qe = None if qualitative_edges is None or not len(qualitative_edges.columns) else _take_edges(qualitative_edges, eperm)   # edges grouped by component
   return Network(components, node_map, node_ids, list(node_attributes), list(edge_attributes), directed, q, list(qualitative_attributes), node_format, labels, split, *((None, None) if ml is None else ml[2:]), [] if qe is None else list(qe.columns), qe)


def _node_table(net, rows):
   """
   Numeric node attribute matrix of all components, restricted to some nodes.

   :param net: Network.
   :param rows: Positions of the nodes to keep, in the network wide node order.
   :return: Dense :class:`numpy.ndarray`, or canonical :class:`scipy.sparse.csr_matrix` if the node
      table is sparse.
   """
   X = [d.node_attr for d in net.components]
   if X[0].layout != torch.sparse_csr:
      return np.concatenate([x.cpu().numpy() for x in X])[rows]
   with _quiet_sparse():
      blocks = [sp.csr_matrix((x.values().cpu().numpy(), x.col_indices().cpu().numpy(), x.crow_indices().cpu().numpy()), shape = x.shape) for x in X]
   x = sp.vstack(blocks, format = "csr")[rows]
   x.sum_duplicates()
   return x


def _qualitative_rows(net, rows):
   """
   Qualitative node table, restricted to some nodes and reordered.

   :param net: Network.
   :param rows: Positions of the nodes to keep, in the network wide node order, in their new order.
   :return: Table in the format of :attr:`Network.qualitative_node_attr`.
   """
   Q = net.qualitative_node_attr
   if net.node_format == "wide":
      return Q.iloc[rows].reset_index(drop = True)
   inv = np.full(net.node_offsets[-1], -1, dtype = np.int64)
   inv[rows] = np.arange(len(rows))
   new = inv[Q["node"].to_numpy()]
   Q = Q[new >= 0].copy()
   Q["node"] = new[new >= 0]
   return _categorize(Q)


def _node_types(net):
   """
   Node type of every node in bipartite networks.

   :param net: Network.
   :return: int8 :class:`numpy.ndarray` (0 or 1) in the network wide node order, or ``None`` if
      the network is not bipartite.
   """
   if net.bipartite_labels is None:
      return None
   sizes = np.diff(net.node_offsets)
   local = np.arange(net.node_offsets[-1]) - np.repeat(net.node_offsets[:-1], sizes)
   return (local >= np.repeat(net.bipartite_split, sizes)).astype(np.int8)


def _subset(net, s, t, ea, rows, qe = None):
   """
   New network with some of the nodes of a network and edges between them, all node attributes,
   node types and layers kept, components recomputed.

   :param net: Network.
   :param s: Source of each edge, as a position in ``rows``.
   :param t: Target of each edge, as a position in ``rows``.
   :param ea: Edge attributes, ``m`` by ``k`` float32 :class:`numpy.ndarray`.
   :param rows: Positions of the nodes to keep, in the network wide node order.
   :param qe: Qualitative edge table with one row per edge (see :func:`_take_edges`), or ``None``
      for none.
   :return: The new :class:`Network`.
   """
   names = np.concatenate(net.node_ids)[rows]
   types = _node_types(net)
   codes = _node_codes(net)
   ml = None if codes is None else (codes[0][rows], codes[1][rows], net.layer_labels, net.entity_ids)
   device = net.components[0].edge_index.device
   return _build(s, t, names, ea, net.edge_attributes, lambda perm: _node_table(net, rows[perm]), net.node_attributes, net.directed, device, lambda perm: _qualitative_rows(net, rows[perm]), net.qualitative_node_attributes, net.node_format, None if types is None else types[rows], net.bipartite_labels, ml, qe)


def _bipartite_types(key, val, names, s, t, inter = None, entity = None, order = None):
   """
   Node types of a bipartite network, checked against its edges.

   :param key: Integer id of each node table entry of :data:`BIPARTITE`.
   :param val: Value of each entry.
   :param names: Node ids, by integer id.
   :param s: Source of each edge, integer ids.
   :param t: Target of each edge, integer ids.
   :param inter: In multilayer networks, mask of the interlayer edges, which must join nodes of
      the same type (the other edges must join nodes of different types); ``None`` otherwise.
   :param entity: In multilayer networks, entity of each integer id: all the copies of an entity
      must have the same type.
   :param order: Values of type 0 and type 1, or ``None`` for their sort order.
   :return: Type (0 or 1) of each integer id, as int8 :class:`numpy.ndarray`, and the values of
      type 0 and type 1.
   :raises ValueError: If there are more than two values, if a node has no type or more than one,
      if an edge joins two nodes of the same type, or, in multilayer networks, if an interlayer
      edge joins nodes of different types or the copies of an entity have different types.
   """
   val = np.asarray(val, dtype = object)
   ok = ~pd.isna(val)
   key, val = key[ok], val[ok]
   try:
      labels = list(order) if order is not None else sorted(pd.unique(val))
   except TypeError:
      raise ValueError(f"the values of {BIPARTITE!r} cannot be ordered: {list(pd.unique(val))[:5]}") from None
   if len(labels) > 2:
      raise ValueError(f"{BIPARTITE!r} has {len(labels)} distinct values, at most 2 allowed: {labels[:5]}")
   code = pd.Index(labels).get_indexer(val).astype(np.int8)
   types = np.full(len(names), -1, dtype = np.int8)
   types[key] = code
   if (types[key] != code).any():
      raise ValueError(f"node {names[key[types[key] != code][0]]!r} has two different values of {BIPARTITE!r}: ids must be unique across node types")
   if (types < 0).any():
      raise ValueError(f"node {names[np.argmax(types < 0)]!r} has no value of {BIPARTITE!r}")
   same = types[s] == types[t]
   if inter is not None:
      if (inter & ~same).any():
         e = np.argmax(inter & ~same)
         raise ValueError(f"interlayer edge {names[s[e]]!r} - {names[t[e]]!r} joins two nodes with different {BIPARTITE!r}: interlayer edges of bipartite networks must join nodes of the same type")
      same &= ~inter
      lo = np.full(entity.max() + 1, 2, dtype = np.int8)
      hi = np.full(entity.max() + 1, -1, dtype = np.int8)
      np.minimum.at(lo, entity, types)
      np.maximum.at(hi, entity, types)
      if (lo[entity] != hi[entity]).any():
         raise ValueError(f"node {names[np.argmax(lo[entity] != hi[entity])]!r} has a different {BIPARTITE!r} than other copies of its entity: an entity has the same type in all layers")
   if same.any():
      e = np.argmax(same)
      raise ValueError(f"edge {names[s[e]]!r} - {names[t[e]]!r} joins two nodes with the same {BIPARTITE!r}: the network is not bipartite")
   return types, tuple(pd.Index(labels).tolist())


def _couplings(ent, lay, mode, directed):
   """
   Couplings between the copies of each entity.

   :param ent: Entity of each copy.
   :param lay: Layer (position in the layer order) of each copy.
   :param mode: ``"all"`` (every pair of copies), ``"ordinal"`` (copies in adjacent layers) or
      ``"temporal"`` (from each copy to the copy in the next layer, if any).
   :param directed: Whether the network is directed: then ``"all"`` and ``"ordinal"`` couplings
      are stored in both directions.
   :return: Source and target copies of each coupling.
   """
   order = np.lexsort((lay, ent))
   e, l = ent[order], lay[order]
   if mode == "all":
      start = np.flatnonzero(np.r_[True, e[1:] != e[:-1]]) if len(e) else np.zeros(0, dtype = np.int64)
      size = np.diff(np.r_[start, len(e)])
      later = np.repeat(size, size) - (np.arange(len(e)) - np.repeat(start, size)) - 1   # copies after each one
      a = np.repeat(np.arange(len(e)), later)
      b = a + 1 + np.arange(len(a)) - np.repeat(np.cumsum(later) - later, later)
   else:
      a = np.flatnonzero((e[1:] == e[:-1]) & (l[1:] == l[:-1] + 1))
      b = a + 1
   a, b = order[a], order[b]
   if directed and mode != "temporal":
      a, b = np.concatenate([a, b]), np.concatenate([b, a])
   return a, b


def _present(x):
   """
   Non-missing values of a layer column, with integral floats (from columns with missing values)
   turned back into integers.

   :param x: :class:`pandas.Series`.
   :return: :class:`pandas.Series`.
   """
   x = x[x.notna()]
   if x.dtype.kind == "f" and bool((x == np.floor(x)).all()):
      x = x.astype(np.int64)
   return x


def _layered(edges, src, tgt, lcol, eattr, inter, iattr, nodes, node_format, directed, coupling, coupling_weight, layers):
   """
   Copies of the entities of a multilayer network, with their edges and node table rows.

   :return: ``(names, s, t, ea, edge_attributes, key, table, ml, inter)``: ids ``(entity, layer)``
      of the copies by integer id; source and target of every edge (intra-layer edges, then
      interlayer edges, then generated couplings) and their attributes; integer id of every node
      table row, after expanding rows without a layer to all the copies of their entity and
      merging rows of the same copy (``None`` without node table); attribute columns of these
      rows (wide) or their attribute names and values (long); ``(layer, entity, layer_labels,
      entity_ids)`` as taken by :func:`_build`; mask of the interlayer edges.
   :raises ValueError: See :func:`load_network`.
   """
   m, mi = len(edges), 0 if inter is None else len(inter)
   ic = None if inter is None else list(inter.columns)
   ent = [edges[src], edges[tgt]] + ([] if inter is None else [inter[ic[0]], inter[ic[2]]]) + ([] if nodes is None else [nodes.iloc[:, 0]])
   lay = [edges[lcol], edges[lcol]] + ([] if inter is None else [inter[ic[1]], inter[ic[3]]]) + ([] if nodes is None else [nodes.iloc[:, 1]])
   ecode, entity_ids = pd.factorize(pd.concat(ent, ignore_index = True))
   entity_ids = entity_ids.to_numpy()
   if layers is None:
      try:
         labels = sorted(pd.unique(pd.concat([_present(x) for x in lay], ignore_index = True)))
      except TypeError:
         raise ValueError("the layers cannot be ordered: give their order with layers") from None
   else:
      labels = list(layers)
   labels = [x.item() if isinstance(x, np.generic) else x for x in labels]
   L = len(labels)
   index = pd.Index(labels)
   lcode = np.concatenate([index.get_indexer(x) for x in lay])
   missing = np.concatenate([x.isna().to_numpy() for x in lay])
   if ((lcode < 0) & ~missing).any():
      raise ValueError(f"layer {pd.concat(lay, ignore_index = True)[np.argmax((lcode < 0) & ~missing)]!r} is not in layers")
   if missing[:2 * (m + mi)].any():
      raise ValueError("every edge needs a layer")

   # copies: integer ids of the (entity, layer) pairs
   copy = np.full(len(lcode), -1, dtype = np.int64)
   valid = lcode >= 0
   copy[valid], keys = pd.factorize(ecode[valid] * L + lcode[valid])
   keys = np.asarray(keys)
   c_lay, c_ent = keys % L, keys // L
   names = np.fromiter(zip(entity_ids[c_ent].tolist(), _label_array(labels)[c_lay].tolist()), dtype = object, count = len(keys))
   s, t = copy[:m], copy[m:2 * m]
   si, ti = copy[2 * m:2 * m + mi], copy[2 * m + mi:2 * (m + mi)]
   if (c_lay[si] == c_lay[ti]).any():
      e = np.argmax(c_lay[si] == c_lay[ti])
      raise ValueError(f"interlayer edge {names[si[e]]!r} - {names[ti[e]]!r} joins two nodes of the same layer: give it in the edge table")

   # couplings, except those already given as interlayer edges
   cs, ct = _couplings(c_ent, c_lay, coupling, directed) if coupling else (np.zeros(0, dtype = np.int64),) * 2
   if mi and len(cs):
      given = si * len(keys) + ti if directed else np.concatenate([si * len(keys) + ti, ti * len(keys) + si])
      new = ~np.isin(cs * len(keys) + ct, given)
      cs, ct = cs[new], ct[new]
   if coupling == "all" and len(cs) > m:
      warnings.warn(f"coupling = 'all' adds {len(cs):,} couplings, more than the {m:,} intra-layer edges: consider coupling = 'ordinal'")
   w = np.asarray(coupling_weight, dtype = np.float64)
   if w.ndim and w.shape != (L, L):
      raise ValueError(f"coupling_weight must be a number or a {L} by {L} matrix (layers in order), got shape {w.shape}")
   cw = w if w.ndim == 0 else w[c_lay[cs], c_lay[ct]]
   if not np.all(np.isfinite(cw) & (cw > 0)):
      raise ValueError("coupling weights must be positive and finite (use aggregate_network for infinite couplings)")

   # edge attributes: intra-layer ones, then those only in the interlayer table
   cols = list(eattr.columns) + ([] if inter is None else [c for c in iattr.columns if c not in eattr.columns])
   ea = np.full((m + mi + len(cs), len(cols)), np.nan, dtype = np.float32)
   ea[:m, :eattr.shape[1]] = eattr.to_numpy(np.float32)
   for j, c in enumerate(cols):
      if inter is not None and c in iattr.columns:
         ea[m:m + mi, j] = iattr[c].to_numpy(np.float32)
   ea[m + mi:] = cw if w.ndim == 0 else cw[:, None]
   ml = (c_lay, c_ent, tuple(labels), entity_ids)
   inter_mask = np.r_[np.zeros(m, dtype = bool), np.ones(mi + len(cs), dtype = bool)]
   s, t = np.concatenate([s, si, cs]), np.concatenate([t, ti, ct])
   if nodes is None:
      return names, s, t, ea, cols, None, None, ml, inter_mask

   # node rows: rows without a layer apply to every copy of their entity, rows of a copy override
   off = 2 * (m + mi)
   ncopy, nent = copy[off:], ecode[off:]
   bc = np.flatnonzero(ncopy < 0)
   order = np.argsort(c_ent, kind = "stable")
   start = np.searchsorted(c_ent[order], nent[bc], "left")
   cnt = np.searchsorted(c_ent[order], nent[bc], "right") - start
   pos = np.repeat(start, cnt) + np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
   own = np.flatnonzero(ncopy >= 0)
   rows = np.concatenate([np.repeat(bc, cnt), own])
   key = np.concatenate([order[pos], ncopy[own]])
   table = nodes.iloc[rows].reset_index(drop = True)
   if node_format == "wide":
      feats = table.iloc[:, 2:]
      if LAYER in feats.columns:
         raise ValueError(f"{LAYER!r} cannot be a node attribute of a multilayer network: the layer is the second column of the node table")
      if len(np.unique(key)) < len(key):   # last non-missing value of each attribute
         feats = feats.groupby(key, sort = False).last()
         key = feats.index.to_numpy()
         feats = feats.reset_index(drop = True)
      return names, s, t, ea, cols, key, feats, ml, inter_mask
   rows = pd.DataFrame({"key": key, "attribute": table.iloc[:, 2].to_numpy(), "value": table.iloc[:, 3].to_numpy(), "own": np.r_[np.zeros(len(key) - len(own), dtype = bool), np.ones(len(own), dtype = bool)]})
   top = rows.groupby(["key", "attribute"], sort = False, dropna = False)["own"].transform("max")
   rows = rows[(rows["own"] == top).to_numpy()].drop(columns = "own").reset_index(drop = True)   # several rows of a level: several values
   if (rows["attribute"] == LAYER).any():
      raise ValueError(f"{LAYER!r} cannot be a node attribute of a multilayer network: the layer is the second column of the node table")
   return names, s, t, ea, cols, rows["key"].to_numpy(), (rows["attribute"], rows["value"]), ml, inter_mask


def _load(edges, nodes = None, sep = "\t", header = True, source = 0, target = 1, edge_attributes = True, directed = False, node_format = "wide", bipartite = False, device = "cpu", multilayer = False, layer = LAYER, interlayer_edges = None, coupling = None, coupling_weight = 1, layers = None, node_columns = None, order = None, comment = "#"):
   """
   Body of :func:`load_network`, so that its temporary tables are freed when it returns.

   ``order`` gives the values of :data:`BIPARTITE` of type 0 and type 1 (instead of their sort
   order) for tables built by the loaders of :doc:`higher_order`, whose ids are already
   consistent (integers).
   """
   if bipartite and nodes is None:
      raise ValueError(f"a bipartite network needs a node table with a {BIPARTITE!r} attribute")
   if not multilayer and (interlayer_edges is not None or coupling is not None or layers is not None):
      raise ValueError("interlayer_edges, coupling and layers are for multilayer networks: load with multilayer = True")
   if coupling not in (None, "all", "ordinal", "temporal"):
      raise ValueError(f"unknown coupling: {coupling}")
   if coupling == "temporal" and not directed:
      raise ValueError("temporal couplings go forward in time, so they need directed = True (give undirected contacts in both directions)")
   hdr = 0 if header else None
   edges, (src, tgt) = _read(edges, sep, hdr, [source, target], comment)
   drop = [src, tgt]
   if multilayer:
      if isinstance(layer, str) and layer not in edges.columns:
         raise ValueError(f"a multilayer network needs a {layer!r} column in the edge table")
      lcol = _column(edges.columns, layer)
      drop.append(lcol)
   eattr = edges.drop(columns = drop) if edge_attributes else edges[[]]
   inter, iattr = None, None
   if multilayer and interlayer_edges is not None:
      inter = _read(interlayer_edges, sep, hdr, [0, 2], comment)[0]
      iattr = inter.drop(columns = inter.columns[:4]) if edge_attributes else inter[[]]
   (eattr, iattr), qcats = _encode_tables(eattr, iattr)   # qualitative edge attributes as codes
   if nodes is not None:
      nodes = _read_nodes(nodes, sep, hdr, node_columns, node_format, multilayer, comment)
   edges, inter, nodes = (edges, inter, nodes) if order is not None else _same_ids([(edges, [src, tgt]), (inter, [] if inter is None else list(inter.columns[[0, 2]])), (nodes, [] if nodes is None else [nodes.columns[0]])])
   m = len(edges)

   # integer ids of the nodes (copies, in multilayer networks), edges and node table rows
   ml, inter_mask, key, feats, name, v = None, None, None, None, None, None
   if multilayer:
      names, s, t, ea, enames, key, rows, ml, inter_mask = _layered(edges, src, tgt, lcol, eattr, inter, iattr, nodes, node_format, directed, coupling, coupling_weight, layers)
      if nodes is not None:
         feats, (name, v) = (rows, (None, None)) if node_format == "wide" else (None, rows)
   else:
      ids = [edges[src], edges[tgt]] + ([] if nodes is None else [nodes.iloc[:, 0]])
      codes, names = pd.factorize(pd.concat(ids, ignore_index = True))
      names = names.to_numpy()
      s, t = codes[:m], codes[m:2 * m]
      ea, enames = eattr.to_numpy(np.float32), eattr.columns
      if nodes is not None:
         key = codes[2 * m:]
         if m and len(key) and key.min() > max(s.max(), t.max()):
            warnings.warn("no node of the node table appears in the edge table: check that both use the same ids (e.g. not 8593 and \"8593.0\")")
         feats, name, v = (nodes.iloc[:, 1:], None, None) if node_format == "wide" else (None, nodes.iloc[:, 1], nodes.iloc[:, 2])
   del edges, eattr, inter, iattr
   n = len(names)
   enames = list(enames)
   num = [j for j, a in enumerate(enames) if a not in qcats]
   qe = _edge_frame({a: _codes_values(ea[:, j], qcats[a]) for j, a in enumerate(enames) if a in qcats}, ea.shape[0])
   ea, enames = np.ascontiguousarray(ea[:, num]), [enames[j] for j in num]

   # node attributes, rows in the order given by _build
   attrs, quals, table, qtable, tkey, tval = [], [], None, None, None, None
   if nodes is not None:
      if node_format == "wide":
         if bipartite and BIPARTITE not in feats.columns:
            raise ValueError(f"a bipartite network needs a {BIPARTITE!r} column in the node table")
         num = _numeric(feats.drop(columns = [BIPARTITE]) if bipartite else feats)
         attrs = list(num.columns)
         quals = [a for a in feats.columns if a not in attrs]
         if bipartite:
            tkey, tval = key, feats[BIPARTITE].to_numpy()

         def table(perm):
            row = _positions(perm)[key]
            x = np.full((n, len(attrs)), np.nan, dtype = np.float32)
            for j, a in enumerate(attrs):   # column by column: no extra copy of the whole table
               x[row, j] = num[a].to_numpy(np.float32)
            return x

         def qtable(perm):
            row = _positions(perm)[key]
            Q = {}
            for a in quals:   # as category codes: no Python object per value
               col = feats[a]
               cat = col.array.remove_unused_categories() if isinstance(col.dtype, pd.CategoricalDtype) else pd.Categorical(_memberships(col))   # already categorical: no new factorization
               c = np.full(n, -1, dtype = cat.codes.dtype)
               c[row] = cat.codes
               Q[a] = pd.Categorical.from_codes(c, cat.categories)
            return pd.DataFrame(Q, index = pd.RangeIndex(n))
      else:
         val = pd.to_numeric(v, errors = "coerce")
         has = v.notna().to_numpy()
         text = name.isin(set(name[has & val.isna().to_numpy()])).to_numpy()   # attributes with a non-numeric value
         repeated = pd.DataFrame({"k": key, "a": name.to_numpy()})[has].duplicated(keep = False).to_numpy()
         multi = name.isin(set(name[has][repeated])).to_numpy()   # attributes with several values for a node
         isq = text | multi | (bipartite & (name == BIPARTITE).to_numpy())
         ok = has & ~isq
         attrs = list(name[ok].unique())
         col = pd.Index(attrs).get_indexer(name[ok])
         qrow = has & isq
         qval = np.where(text, np.asarray(v, dtype = object), val.to_numpy())[qrow]
         quals = list(name[qrow].unique())
         for a in set(name[multi & ~text]):   # numeric labels of several values: integers stay integers
            m = (name[qrow] == a).to_numpy()
            x = qval[m].astype(float)
            if (x == np.round(x)).all():
               qval[m] = [int(y) for y in x]
         if bipartite:
            if BIPARTITE not in quals:
               raise ValueError(f"a bipartite network needs {BIPARTITE!r} values in the node table")
            b = (name[qrow] == BIPARTITE).to_numpy()
            tkey, tval = key[qrow][b], qval[b]

         def table(perm):
            x = sp.csr_matrix((val[ok].to_numpy(np.float32), (key[ok], col)), shape = (n, len(attrs)))[perm]
            x.sum_duplicates()
            return x

         def qtable(perm):
            Q = pd.DataFrame({"node": _positions(perm)[key[qrow]], "attribute": name[qrow].to_numpy(), "value": qval})
            return _categorize(_merge_values(Q.drop_duplicates()))

   types, labels = _bipartite_types(tkey, tval, names, s, t, inter_mask, None if ml is None else ml[1], order) if bipartite else (None, None)
   return _build(s, t, names, ea, enames, table, attrs, directed, device, qtable, quals, node_format, types, labels, ml, qe)


@_higher_order()
def load_network(edges, nodes = None, sep = "\t", header = True, source = 0, target = 1, edge_attributes = True, directed = False, node_format = "wide", bipartite = False, device = "cpu", multilayer = False, layer = LAYER, interlayer_edges = None, coupling = None, coupling_weight = 1, layers = None, node_columns = None, comment = "#"):
   """
   Load a network from an edge list and a node attribute table, given as files or as
   :class:`pandas.DataFrame`.

   Node ids can be arbitrary strings. Ids read from files are strings; ids in a DataFrame are kept
   as they are. If some tables have integer ids and others text ids (e.g. an edge file and a node
   DataFrame with integer ids), the integer ids are converted to text, so that ``8593`` and
   ``"8593"`` are the same node; other mismatches (e.g. ``"8593.0"``) are not fixed, and a
   warning says so when no node of the node table appears in the edge table. DataFrames
   are not modified, and their column names play the role of the header row. Nodes are split by
   weakly connected component and remapped to ``(component, index)``, with ``index`` from 0 to
   n - 1. Nodes appearing only in the node table become isolated components. In undirected
   networks every edge is stored in both directions (input edges first, then their reverses, self
   loops once), following the torch_geometric convention. Every component has an ``edge_attr``
   and a ``node_attr`` tensor, with zero columns when there are no such attributes.

   Edge attributes whose column is numeric (or boolean) are numeric; the others (text, any value
   that is not a number) are qualitative. In files, the type of a column is decided on the whole
   column: a column with both numbers and text is qualitative, and all its values are text (``3``
   and ``"3"`` are the same value). Numeric ones are stored in ``edge_attr`` on ``device``,
   qualitative ones in :attr:`Network.qualitative_edge_attr`, always in CPU memory, as for node
   attributes.

   Node attributes whose values are all numbers (or booleans) are numeric, and are stored in
   ``node_attr`` on ``device``. The others are qualitative, and are stored in
   :attr:`Network.qualitative_node_attr`, always in CPU memory. In long format, this is decided
   for each attribute name: one non-numeric value makes the attribute qualitative.

   A node can have several values of a qualitative attribute, e.g. overlapping communities (see
   :ref:`overlapping-communities`): in long format, as several rows with the same node and
   attribute (which makes the attribute qualitative, even with numeric values; integer values stay
   integers); in a wide DataFrame, as a list, tuple or set in the cell. They are stored as a tuple
   of the distinct values.

   With ``bipartite = True``, the node table must give every node, isolated ones included, a value
   of the :data:`BIPARTITE` attribute (``"bipartite_type"``), with at most two distinct values
   overall. The smaller value (in sort order) is type 0, the other type 1, as recorded in
   :attr:`Network.bipartite_labels`. :data:`BIPARTITE` is always stored as a qualitative
   attribute, whatever its values. In every component, nodes of type 0 come first (see
   :class:`Network`). Edges can join nodes in any column order and, if directed, go from either
   type to the other.

   With ``multilayer = True`` (see :doc:`multilayer`), every node is a copy of an entity in one
   layer, with input id ``(entity, layer)``:

   * the edge table needs a ``layer`` column (name or position given by ``layer``): each edge joins
     the copies of its two entities in that layer;
   * ``interlayer_edges`` (file or DataFrame, same ``sep`` and ``header``) gives interlayer edges
     by position: source, source layer, target, target layer, then edge attributes (matched by
     name with those of the edge table; missing ones are NaN). An interlayer edge between the two
     layers of the same entity is a coupling;
   * ``coupling`` generates couplings between the copies of every entity: ``"all"`` (every pair of
     copies; a warning is issued if they outnumber the intra-layer edges), ``"ordinal"`` (copies in
     adjacent layers only, undirected) or ``"temporal"`` (from each copy to the copy in the next
     layer, if any: forward in time only, so it needs ``directed = True``). Layers are adjacent in
     the layer order: an entity without a copy in a layer is not coupled across it, but a layer
     with no node at all exists only if declared in ``layers`` (e.g. time steps 1, 2, 4 without
     ``layers`` make 2 and 4 adjacent). In directed networks
     ``"all"`` and ``"ordinal"`` couplings are stored in both directions. Couplings already given in
     ``interlayer_edges`` are not added again. Generated couplings get ``coupling_weight`` (a
     positive number, or a matrix with one value per pair of layers, in layer order) in every edge
     attribute;
   * the node table (if any) has the entity in the first column and the layer in the second, then
     the attributes (wide), or the attribute name and the value (long). Each row is a copy; copies
     appearing only there have no edges. A row with a missing layer applies to all the copies of
     its entity (those with edges or with their own rows), and the rows of a copy override it, so
     entity-wide attributes (e.g. :data:`BIPARTITE`) are given once. A long row with a missing
     attribute only declares the copy;
   * layers are ordered by their values (parsed as numbers when possible), or as given in
     ``layers``, which also lets layers without nodes exist. The order matters for ordinal and
     temporal couplings and is recorded in :attr:`Network.layer_labels`.

   A bipartite multilayer network must be bipartite in every layer; all the copies of an entity
   have the same type, and interlayer edges must join nodes of the same type.

   :param edges: Edge list, as a file path or a :class:`pandas.DataFrame`.
   :param nodes: Node attribute table, as a file path or a :class:`pandas.DataFrame`, or ``None``.
   :param sep: Column separator of both files (ignored for DataFrames).
   :param header: Whether both files have a header row (ignored for DataFrames).
   :param source: Name or position of the source node column.
   :param target: Name or position of the target node column.
   :param edge_attributes: Whether to load the remaining edge columns as edge attributes.
   :param directed: Whether the edges are directed.
   :param node_format: ``"wide"`` (node id, then one column per attribute; numeric attributes
      stored as a dense ``node_attr``) or ``"long"`` (node id, attribute name, value; numeric
      attributes stored as a sparse CSR ``node_attr``).
   :param bipartite: Whether the network is bipartite, with node types given by :data:`BIPARTITE`.
   :param device: Device where all tensors are created, e.g. ``"cuda"``. Qualitative attributes
      stay in CPU memory.
   :param multilayer: Whether the network is multilayer.
   :param layer: Name or position of the layer column of the edge table, in multilayer networks.
   :param interlayer_edges: Interlayer edges, as a file path or a :class:`pandas.DataFrame`, or
      ``None``.
   :param coupling: ``"all"``, ``"ordinal"``, ``"temporal"`` or ``None`` (no generated couplings).
   :param coupling_weight: Value of every edge attribute of the generated couplings: a positive
      number, or an ``L`` by ``L`` matrix indexed by layer positions.
   :param layers: Order of the layers, or ``None`` for their sort order.
   :param node_columns: Names or positions of the key columns of the node table, in this order:
      node id (wide), or node id, attribute name and value (long); in multilayer networks, entity
      and layer first. Other columns are attributes (wide) or ignored (long). ``None`` for the
      first columns of the table, in that order.
   :param comment: Lines of the files (edges, nodes, interlayer edges) starting with it, after any
      leading white space, are comments and skipped; ``None`` or ``""`` for none. Only whole
      lines: a ``#`` inside a value (e.g. the color ``#ff0000``) is kept.
   :return: The loaded :class:`Network`.
   :raises ValueError: In bipartite networks, if there is no node table or no :data:`BIPARTITE`
      attribute, if it has more than two distinct values, if a node has no type or two different
      ones (ids must be unique across node types), or if an edge joins two nodes of the same type.
      In multilayer networks, if there is no layer column, if an edge has no layer, if a layer is
      not in ``layers`` or layers cannot be sorted, if an interlayer edge joins two nodes of the
      same layer, if the coupling or its weight is not valid, if ``"temporal"`` coupling is asked
      for an undirected network, if a node attribute is named ``"layer"``, or, in bipartite
      multilayer networks, if an interlayer edge joins nodes of different types or the copies of an
      entity have different types. If ``interlayer_edges``, ``coupling`` or ``layers`` are given
      without ``multilayer = True``.

   Examples:

   .. code-block:: python

      import graphoskop as gsk

      # tab separated, headers, first two columns are source and target
      net = gsk.load_network("edges.tsv", "nodes.tsv")

      # comma separated, named endpoint columns, directed
      net = gsk.load_network("edges.csv", "nodes.csv", sep = ",", source = "from", target = "to", directed = True)

      # no headers, no edge attributes, node table in long format
      net = gsk.load_network("edges.tsv", "nodes.tsv", header = False, edge_attributes = False, node_format = "long")

      # everything on the GPU (except qualitative node attributes)
      net = gsk.load_network("edges.tsv", "nodes.tsv", device = "cuda")

      # from DataFrames, node table in long format (id, attribute name, value)
      import pandas as pd
      edges = pd.DataFrame({"from": ["alice", "bob"], "to": ["bob", "carol"], "weight": [1.5, 2.0]})
      nodes = pd.DataFrame({"id": ["alice", "carol"], "attribute": ["age", "city"], "value": [34, "Rome"]})
      net = gsk.load_network(edges, nodes, source = "from", target = "to", node_format = "long")

      # long table with its columns in another order, named
      nodes = pd.read_csv("nodes.tsv", sep = "\t")             # columns: band, value, attribute
      net = gsk.load_network("edges.tsv", nodes, node_format = "long", node_columns = ["band", "attribute", "value"])

      # bipartite: users and the items they bought
      edges = pd.DataFrame({"user": ["u1", "u1", "u2"], "item": ["i1", "i2", "i1"]})
      nodes = pd.DataFrame({"id": ["u1", "u2", "i1", "i2", "i3"], "bipartite_type": ["user", "user", "item", "item", "item"]})
      net = gsk.load_network(edges, nodes, bipartite = True)
      net.bipartite_labels                 # ("item", "user"): items are type 0
      n0 = net.bipartite_split[0]          # items of component 0 are nodes 0 to n0 - 1

      # multiplex: friendship and work layers, all copies of each person coupled
      edges = pd.DataFrame({"source": ["a", "b", "a"], "target": ["b", "c", "c"], "layer": ["friends", "friends", "work"]})
      nodes = pd.DataFrame({"id": ["a", "d"], "layer": [None, "work"], "age": [30, 41]})
      net = gsk.load_network(edges, nodes, multilayer = True, coupling = "all", coupling_weight = 0.5)
      net.node_map[("a", "work")]          # (component, index) of the copy of "a" in layer "work"

      # temporal network: snapshots 1, 2, 3, couplings forward in time
      net = gsk.load_network("contacts.tsv", multilayer = True, layer = "time", coupling = "temporal", directed = True)
   """
   net = _load(edges, nodes, sep, header, source, target, edge_attributes, directed, node_format, bipartite, device, multilayer, layer, interlayer_edges, coupling, coupling_weight, layers, node_columns, comment = comment)
   _release_memory()
   return net


def _wide_rows(net, rows):
   """
   Wide node table of some nodes, as written by :func:`save_network`.

   Numeric values absent from a long (sparse) table are 0, qualitative ones are NaN.

   :param net: Network.
   :param rows: Positions of the nodes, in the network wide node order.
   :return: :class:`pandas.DataFrame` with a ``node`` column (and a ``layer`` column in multilayer
      networks), then one column per numeric and per qualitative attribute.
   """
   x = _node_table(net, rows)
   nodes = pd.DataFrame(x.toarray() if sp.issparse(x) else x, columns = net.node_attributes)
   Q = _qualitative_rows(net, rows)
   for a in net.qualitative_node_attributes:
      if net.node_format == "wide":
         nodes[a] = Q[a].to_numpy()
      else:
         col = np.full(len(rows), np.nan, dtype = object)
         m = (Q["attribute"] == a).to_numpy()
         col[Q["node"].to_numpy()[m]] = np.asarray(Q["value"], dtype = object)[m]
         nodes[a] = col
   idc = _id_columns(net, rows)
   for k in reversed(list(idc)):
      nodes.insert(0, k, idc[k])
   return nodes


def _multivalued(net):
   """
   Qualitative node attributes with several values for some node (e.g. overlapping communities).

   :param net: Network.
   :return: List of attribute names.
   """
   Q = net.qualitative_node_attr
   if net.node_format == "wide":
      return [a for a in net.qualitative_node_attributes if any(isinstance(c, tuple) for c in Q[a].cat.categories)]
   multi = Q["value"].map(lambda x: isinstance(x, tuple)).to_numpy(bool)
   return list(pd.unique(np.asarray(Q["attribute"], dtype = object)[multi]))


def _to_long(nodes, ids = 1, bare = False):
   """
   Long node table from a wide one, node by node; missing values are left out. With two id
   columns (multilayer networks), or with ``bare``, a node without any value gets a row with a
   missing attribute and value, so that it is not lost.

   :param nodes: Wide node table, with ``ids`` id columns first (``node``, and ``layer``).
   :param ids: Number of id columns.
   :param bare: Whether to keep nodes without values with a single id column.
   :return: :class:`pandas.DataFrame` with the id columns, ``attribute`` and ``value``.
   """
   nodes = nodes.reset_index(drop = True)
   idc = list(nodes.columns[:ids])
   long = nodes.drop(columns = idc).melt(var_name = "attribute", value_name = "value", ignore_index = False)
   long = long[long["value"].notna().to_numpy()]
   if ids > 1 or bare:
      bare = np.setdiff1d(np.arange(len(nodes)), long.index.to_numpy())
      long = pd.concat([long, pd.DataFrame({"attribute": np.nan, "value": np.nan}, index = bare)])
   long = long.sort_index(kind = "stable").explode("value")   # one row per community of a node
   for k in reversed(idc):
      long.insert(0, k, nodes[k].to_numpy()[long.index])
   return long.reset_index(drop = True)


def _table_sizes(net, nodes, sep, sample = 1000):
   """
   Expected size in bytes of the node table file in wide and in long format, from random samples.

   :param net: Network.
   :param nodes: Node table of the network, in its own format (from
      :meth:`Network.to_pandas_dataframes`).
   :param sep: Column separator.
   :param sample: Number of sampled rows.
   :return: Dictionary with the sizes of ``"wide"`` and ``"long"``.
   """
   rng = np.random.default_rng(0)
   pick = lambda n: np.sort(rng.choice(n, min(n, sample), replace = False))
   size = lambda df, rows: len(df.to_csv(sep = sep, index = False, header = False)) / max(len(df), 1) * rows
   n = int(net.node_offsets[-1])
   ids = 1 if net.layer_labels is None else 2
   if net.node_format == "wide":
      cells = int(nodes.iloc[:, ids:].notna().to_numpy().sum())
      wide = nodes.iloc[pick(n)]
      return {"wide": size(wide, n), "long": size(_to_long(wide, ids), cells)}
   return {"wide": size(_wide_rows(net, pick(n)), n), "long": size(nodes.iloc[pick(len(nodes))], len(nodes))}


@_higher_order(hypergraph = True, simplicial = True)
def save_network(net, prefix, sep = "\t", node_format = None, pickle = False, warn_size = 1e8, max_size = 1e9):
   """
   Write a network to disk, as an edge table and a node table, or as a Python object.

   The edge table goes to ``prefix + "_edges.tsv"`` and, if there are node attributes, the node
   table to ``prefix + "_nodes.tsv"`` (``.csv`` instead of ``.tsv`` if ``sep`` is not a tab).
   Both have a header row, and are written as by :meth:`Network.to_pandas_dataframes`: edges with
   columns ``source``, ``target`` and their attributes, nodes in the network wide node order. Values
   containing the separator, a quote or a line break are quoted, following the CSV standard. All
   numeric and qualitative attributes are written, so the files load back with
   :func:`load_network`, passing the same ``sep``, ``node_format``, ``directed`` and ``bipartite``
   (a bipartite network writes :data:`BIPARTITE` for every node, and loads back as bipartite).
   Ids and qualitative values that look like numbers are read back as numbers.

   The node table can be written in either format, whatever the format of ``net``. In long format,
   a numeric value that is missing (NaN) in a wide table is left out, and so reads back as 0. In
   wide format, numeric values absent from a long table are written as 0.

   A node with several values of an attribute (see :ref:`overlapping-communities`) gets one row per
   value in a long table, which loads back as several values. A wide table cannot hold them: the
   long format is then the default, and asking for the wide one raises :class:`ValueError`.

   A hypergraph or simplicial complex (see :doc:`higher_order`) writes the three tables of
   :meth:`Network.to_pandas_dataframes` to ``prefix + "_memberships.tsv"``,
   ``prefix + "_nodes.tsv"`` and ``prefix + "_hyperedges.tsv"`` (or ``"_simplices.tsv"``), which
   load back with :func:`~graphoskop.load_hypergraph` or
   :func:`~graphoskop.load_simplicial_complex` (same ``sep``, ``node_format`` and ``directed``);
   the size estimates below are not made for them. Hyperedge labels read back as text, as node
   ids. The attributes of the :math:`d`-simplices of a complex
   (:meth:`Network.set_simplex_attribute`) go to ``prefix + "_simplices_d.tsv"``, one row per
   simplex with a value, its nodes first: after loading the complex, set them back with
   ``net.set_simplex_attribute(pd.read_csv(prefix + "_simplices_1.tsv", sep = "\\t"), dimension = 1)``.

   A multilayer network also writes its interlayer edges (couplings included) to
   ``prefix + "_interlayer.tsv"``, and always writes the node table (one row per copy, with the
   entity and the layer). The files load back with ``multilayer = True``,
   ``interlayer_edges = prefix + "_interlayer.tsv"`` and the same ``directed``, ``node_format``
   and ``bipartite``, without ``coupling``.

   The size of the node table file is estimated in both formats from a sample of nodes, before
   writing anything. If it is expected above ``warn_size`` bytes in the chosen format, a warning is
   issued. If moreover the chosen format is not the smaller one (wide with many attributes and few
   values per node, or long with dense attributes) and the file is expected above ``max_size``
   bytes, :class:`ValueError` is raised and nothing is written. A node table that is large in both
   formats is always written in the smaller one, with a warning.

   With ``pickle = True``, the :class:`Network` object is written as it is to ``prefix + ".pt"``
   with :func:`torch.save`, tensors on their current device, and is read back with
   :func:`load_pickled_network`.

   :param net: A :class:`Network`.
   :param prefix: Path and file name prefix, e.g. ``"data/flights"``.
   :param sep: Column separator, e.g. ``"\\t"``, ``","``, ``";"`` or ``" "``.
   :param node_format: ``"wide"`` or ``"long"`` node table, or ``None`` for the format of ``net``
      (long if some node has several values of an attribute).
   :param pickle: Write the Python object instead of tables.
   :param warn_size: Expected size in bytes of the node table above which a warning is issued.
   :param max_size: Expected size in bytes of the node table, in the larger of the two formats,
      above which nothing is written.
   :raises ValueError: If ``node_format`` is not valid, if it is ``"wide"`` and some node has
      several values of an attribute, or if the node table would be larger than ``max_size`` in the
      chosen format and smaller in the other one.

   Example:

   .. code-block:: python

      import graphoskop as gsk

      net = gsk.load_network("purchases.tsv", "nodes.tsv", bipartite = True)
      gsk.save_network(net, "out/purchases")                  # out/purchases_edges.tsv, out/purchases_nodes.tsv
      net = gsk.load_network("out/purchases_edges.tsv", "out/purchases_nodes.tsv", bipartite = True)

      gsk.save_network(net, "out/purchases", sep = ",", node_format = "long")   # .csv files
      net = gsk.load_network("out/purchases_edges.csv", "out/purchases_nodes.csv", sep = ",", node_format = "long", bipartite = True)

      gsk.save_network(net, "out/purchases", pickle = True)   # out/purchases.pt
      net = gsk.load_pickled_network("out/purchases.pt")

      net = gsk.load_network("multiplex.tsv", multilayer = True, coupling = "all")
      gsk.save_network(net, "out/multiplex")                  # _edges.tsv, _interlayer.tsv, _nodes.tsv
      net = gsk.load_network("out/multiplex_edges.tsv", "out/multiplex_nodes.tsv", multilayer = True, interlayer_edges = "out/multiplex_interlayer.tsv")
   """
   if pickle:
      torch.save(net, prefix + ".pt")
      return
   if net.higher_order is not None:
      _save_higher_order(net, prefix, sep, node_format)
      return
   multi = _multivalued(net)
   node_format = ("long" if multi else net.node_format) if node_format is None else node_format
   if node_format not in ("wide", "long"):
      raise ValueError(f"unknown node format: {node_format}")
   ext = ".tsv" if sep == "\t" else ".csv"
   if node_format == "wide" and multi:
      raise ValueError(f"node attributes {multi} have several values for some nodes, which a wide table cannot hold: use node_format = 'long' (one row per value) or pickle = True")
   ml = net.layer_labels is not None
   has_nodes = bool(net.node_attributes or net.qualitative_node_attributes) or ml
   out = net.to_pandas_dataframes()
   if ml:
      edges, inter, nodes = out
   else:
      edges, nodes = out if has_nodes else (out, None)
   if has_nodes:
      size = _table_sizes(net, nodes, sep)
      other = "long" if node_format == "wide" else "wide"
      if size[node_format] > warn_size:
         msg = f"the {node_format} node table is expected to take about {size[node_format] / 1e6:,.1f} MB, against {size[other] / 1e6:,.1f} MB in {other} format"
         if size[node_format] > size[other] and size[node_format] > max_size:
            raise ValueError(msg + f": use node_format = {other!r} or pickle = True, or raise max_size")
         warnings.warn(msg + (f": consider node_format = {other!r}" if size[node_format] > size[other] else ""))
   edges.to_csv(prefix + "_edges" + ext, sep = sep, index = False)
   if ml:
      inter.to_csv(prefix + "_interlayer" + ext, sep = sep, index = False)
   if not has_nodes:
      return
   if node_format != net.node_format:
      nodes = _to_long(nodes, 2 if ml else 1) if node_format == "long" else _wide_rows(net, np.arange(int(net.node_offsets[-1])))
   nodes.to_csv(prefix + "_nodes" + ext, sep = sep, index = False)


def _save_higher_order(net, prefix, sep, node_format):
   """
   Body of :func:`save_network` for hypergraphs and simplicial complexes.

   :param net: Hypergraph or simplicial complex.
   :param prefix: Path and file name prefix.
   :param sep: Column separator.
   :param node_format: ``"wide"``, ``"long"`` or ``None`` (see :func:`save_network`).
   :raises ValueError: As :func:`save_network`.
   """
   multi = _multivalued(net)
   node_format = ("long" if multi else net.node_format) if node_format is None else node_format
   if node_format not in ("wide", "long"):
      raise ValueError(f"unknown node format: {node_format}")
   if node_format == "wide" and multi:
      raise ValueError(f"node attributes {multi} have several values for some nodes, which a wide table cannot hold: use node_format = 'long' (one row per value) or pickle = True")
   ext = ".tsv" if sep == "\t" else ".csv"
   memberships, nodes, other = net.to_pandas_dataframes()
   name = other.columns[0]
   if node_format != net.node_format:
      if node_format == "long":
         nodes, other = _to_long(nodes, bare = True), _to_long(other, bare = True).rename(columns = {"node": name})
      else:
         kind = _node_types(net).astype(bool)
         wide = [_wide_rows(net, np.flatnonzero(k)).drop(columns = [BIPARTITE]) for k in (~kind, kind)]
         wide = [x[[x.columns[0]] + [a for a in x.columns[1:] if x[a].notna().any()]] for x in wide]
         nodes, other = wide[0], wide[1].rename(columns = {"node": name})
         other[name] = _side_label(net)[1]
   memberships.to_csv(prefix + "_memberships" + ext, sep = sep, index = False)
   nodes.to_csv(prefix + "_nodes" + ext, sep = sep, index = False)
   other.to_csv(prefix + ("_hyperedges" if name == "hyperedge" else "_simplices") + ext, sep = sep, index = False)
   for d in sorted(set(net.simplex_attributes.values())):
      net._simplex_table(d).to_csv(prefix + f"_simplices_{d}" + ext, sep = sep, index = False)


@_higher_order(hypergraph = True, simplicial = True)
def load_pickled_network(path, device = None):
   """
   Read a network written by :func:`save_network` with ``pickle = True``.

   Unpickling can run arbitrary code: only read files from trusted sources.

   :param path: File path.
   :param device: Device where all tensors are moved, e.g. ``"cuda"`` or ``"cpu"``, or ``None``
      to keep the device they were saved from. Qualitative attributes stay in CPU memory.
   :return: The :class:`Network`.
   """
   return torch.load(path, map_location = device, weights_only = False)


@_higher_order()
def load_matrix(matrix, nodes = None, ids = None, directed = None, bipartite = None, weight = "weight", sep = None, node_sep = "\t", device = "cpu", header = False):
   """
   Load a network from its adjacency matrix, or the biadjacency matrix of a bipartite network: a
   dense text file of numbers, a NumPy array (or anything :func:`numpy.asarray` reads, such as a
   list of lists or a CPU tensor), or a SciPy sparse matrix.

   Every non-zero entry :math:`(i, j)` is an edge from node :math:`i` to node :math:`j`, with the
   entry as its edge attribute ``weight``, unless all the non-zero entries are 1 (or ``weight`` is
   ``None``), when the network is unweighted. Diagonal entries of a square matrix are self loops.
   An undirected network is read from the upper triangle (diagonal included) of its symmetric
   matrix. Nodes without edges (empty rows and columns) are kept, as isolated nodes.

   A rectangular matrix is a bipartite network: rows are the nodes of type 0 and columns the nodes
   of type 1, joined by the non-zero entries. The node attribute :data:`BIPARTITE` is set
   automatically (0 for rows, 1 for columns), so no node table is needed. A square matrix is read
   as bipartite only with ``bipartite = True``.

   Nodes are numbered by their position: ``0`` to ``n - 1``, or, if bipartite, ``0`` to ``R - 1``
   for the rows and ``R`` to ``R + C - 1`` for the columns, unless ``ids`` are given. Node
   attributes can come from a wide node table (first column the node id, then one column per
   attribute), matched to these ids; then the network is built by :func:`load_network`. A matrix
   file with ``header = True`` has the ids of the columns in its first row and those of the rows in
   its first column (the top left cell is ignored); they are the ids unless ``ids`` are given (the
   rows and the columns of a square matrix not read as bipartite must have the same ids, in the
   same order); they are read as texts.

   :param matrix: File path, array-like, or :class:`scipy.sparse` matrix.
   :param nodes: Wide node attribute table, as a file path (read with ``node_sep``, with a header
      row) or a :class:`pandas.DataFrame`, or ``None``.
   :param ids: Node ids in matrix order: a sequence of ``n`` ids, or, if bipartite, a pair
      ``(row_ids, column_ids)``; ``None`` for positions.
   :param directed: Whether edges are directed; ``None`` for directed if the (square, not
      bipartite) matrix is not symmetric, undirected otherwise.
   :param bipartite: Whether the matrix is a biadjacency matrix; ``None`` for rectangular
      matrices only.
   :param weight: Name of the edge attribute holding the entries, or ``None`` for unweighted.
   :param sep: Separator of the columns of a matrix file; ``None`` for any whitespace.
   :param node_sep: Separator of the columns of a node table file.
   :param device: Device where all tensors are created, e.g. ``"cuda"``.
   :param header: Whether a matrix file has the ids in its first row and first column.
   :return: The loaded :class:`Network`.
   :raises ValueError: If a rectangular matrix is not read as bipartite, an undirected network has
      a matrix that is not symmetric, ``ids`` do not match the matrix or repeat, the rows and the
      columns of a square matrix file with a header have different ids, or the node table has a
      :data:`BIPARTITE` column for a matrix read as bipartite.

   Examples:

   .. code-block:: python

      import numpy as np
      import graphoskop as gsk

      net = gsk.load_matrix("adjacency.txt")                     # whitespace separated numbers
      net = gsk.load_matrix(np.array([[0, 1], [1, 0]]))          # undirected: symmetric
      net = gsk.load_matrix(A, ids = ["alice", "bob", "carol"], nodes = "nodes.tsv")
      net = gsk.load_matrix("labeled.csv", sep = ",", header = True)   # ids in the first row and column

      # bipartite: 3 plants (rows, type 0) and 4 pollinators (columns, type 1)
      M = np.array([[1, 1, 1, 1], [1, 1, 0, 0], [1, 0, 0, 0]])
      net = gsk.load_matrix(M)
      gsk.nestedness(net)

      import scipy.sparse as sp
      net = gsk.load_matrix(sp.random(1000, 1000, density = 0.01), directed = True, device = "cuda")
   """
   labels = None
   if isinstance(matrix, (str, bytes)) or hasattr(matrix, "__fspath__"):
      if header:   # ids of the columns in the first row, of the rows in the first column
         df = pd.read_csv(matrix, sep = r"\s+" if sep is None else sep, header = 0, index_col = 0)
         labels = (np.asarray(df.index.astype(str), dtype = object), np.asarray(df.columns.astype(str), dtype = object))
         matrix = df.to_numpy(dtype = float)
      else:
         matrix = pd.read_csv(matrix, sep = r"\s+" if sep is None else sep, header = None).to_numpy(dtype = float)
   M = sp.coo_matrix(matrix if sp.issparse(matrix) else np.asarray(matrix))
   M.sum_duplicates()
   M.eliminate_zeros()
   R, C = M.shape
   bipartite = R != C if bipartite is None else bipartite
   if R != C and not bipartite:
      raise ValueError(f"a {R} by {C} matrix can only be read as bipartite")
   if not bipartite:
      sym = (M != M.T).nnz == 0
      directed = not sym if directed is None else directed
      if not directed and not sym:
         raise ValueError("an undirected network needs a symmetric matrix")
   if ids is None and labels is not None:
      if not bipartite and list(labels[0]) != list(labels[1]):
         raise ValueError("the rows and the columns of a square matrix must have the same ids, in the same order (or read it as bipartite)")
      ids = labels if bipartite else labels[0]
   if ids is None:
      rid, cid = np.arange(R), (np.arange(R, R + C) if bipartite else np.arange(C))
   elif bipartite:
      rid, cid = np.asarray(ids[0], dtype = object), np.asarray(ids[1], dtype = object)
   else:
      rid = cid = np.asarray(ids, dtype = object)
   allid = np.concatenate([rid, cid]) if bipartite else rid
   if len(rid) != R or len(cid) != C or len(pd.unique(pd.Series(allid))) != len(allid):
      raise ValueError("ids must give one distinct id per row and column of the matrix")
   r, c, v = M.row, M.col, M.data
   if not bipartite and not directed:
      keep = r <= c
      r, c, v = r[keep], c[keep], v[keep]
   edges = pd.DataFrame({"source": rid[r], "target": cid[c]})
   if weight is not None and not (v == 1).all():
      edges[weight] = v
   table = pd.DataFrame({"id": allid})
   if bipartite:
      table[BIPARTITE] = np.r_[np.zeros(R, dtype = int), np.ones(C, dtype = int)]
   if nodes is not None:
      extra = pd.read_csv(nodes, sep = node_sep, low_memory = False) if not isinstance(nodes, pd.DataFrame) else nodes
      if bipartite and BIPARTITE in extra.columns:
         raise ValueError(f"the node types of a bipartite matrix come from it: drop the {BIPARTITE} column")
      extra = extra.rename(columns = {extra.columns[0]: "id"})
      table = table.merge(extra, on = "id", how = "left")
   return load_network(edges, table, directed = bool(directed), bipartite = bool(bipartite), device = device)


@_higher_order(hypergraph = True, simplicial = True)
def correlation_network(table, method = "pearson", sep = "\t", header = True, comment = "#", columns = None, weight = "weight", device = "cpu"):
   """
   Correlation network of the columns of a table: one node per column, a vector of values (one
   per row, e.g. the expression of a gene in each sample, the price of a stock each day), and an
   undirected edge between every two columns with their correlation as its weight, so a complete
   network (minus the pairs without a correlation) to be thresholded, e.g. with
   :func:`~graphoskop.threshold_filter` (``absolute = True`` keeps strong negative correlations
   too).

   Pearson correlations are those of the values, Spearman ones those of their ranks (ties
   averaged). With missing values, each pair is correlated over the rows where both columns have
   one (pairwise); otherwise the correlations are one product of standardized matrices, computed
   with PyTorch on ``device``. Columns that are not numeric are left out; pairs with a constant
   column (no correlation) have no edge. Each node gets the number of values of its column
   (node attribute ``n_values``).

   :param table: Path of a text table (rows of values, one column per node), or a
      :class:`pandas.DataFrame`.
   :param method: ``"pearson"`` or ``"spearman"``.
   :param sep: Separator of the columns of a text table.
   :param header: Whether the first row of a text table holds the names of the columns (the node
      ids); otherwise the nodes are numbered from 0.
   :param comment: Lines of a text table starting with it, after any leading white space, are
      skipped; ``None`` or ``""`` for none.
   :param columns: Names (or positions) of the columns to correlate, ``None`` for every numeric
      column.
   :param weight: Name of the edge attribute holding the correlations.
   :param device: Device of the tensors, e.g. ``"cuda"``.
   :return: The undirected :class:`Network`.
   :raises ValueError: If ``method`` is unknown or there are fewer than two numeric columns.

   Example:

   .. code-block:: python

      import graphoskop as gsk

      net = gsk.correlation_network("expression.tsv", method = "spearman")
      strong = gsk.threshold_filter(net, 0.7, absolute = True)
   """
   import torch
   if method not in ("pearson", "spearman"):
      raise ValueError(f"unknown correlation method: {method} (pearson or spearman)")
   if isinstance(table, pd.DataFrame):
      T = table
   else:
      T = pd.read_csv(_uncommented(table, comment), sep = sep, header = 0 if header else None)
   if columns is not None:
      T = T[[T.columns[c] if isinstance(c, (int, np.integer)) and c not in T.columns else c for c in columns]]
   T = T.select_dtypes(include = "number")
   if T.shape[1] < 2:
      raise ValueError("a correlation network needs two numeric columns or more")
   names = list(T.columns)
   if T.isna().to_numpy().any():   # pairwise complete observations
      C = T.corr(method = method).to_numpy()
   else:
      X = T.rank().to_numpy(dtype = np.float64) if method == "spearman" else T.to_numpy(dtype = np.float64)
      X = torch.as_tensor(X, dtype = torch.float64, device = device)
      X = X - X.mean(0)
      norm = X.norm(dim = 0)
      C = ((X.T @ X) / torch.outer(norm, norm)).clamp(-1., 1.).cpu().numpy()
      C[:, norm.cpu().numpy() == 0] = np.nan
   i, j = np.triu_indices(len(names), 1)
   w = C[i, j]
   ok = np.isfinite(w)
   edges = pd.DataFrame({"source": [names[k] for k in i[ok]], "target": [names[k] for k in j[ok]], weight: w[ok]})
   nodes = pd.DataFrame({"node": names, "n_values": T.notna().sum().to_numpy(dtype = np.float64)})
   return load_network(edges, nodes, directed = False, device = device)


def save_matrix(net, path = None, weight = "weight", sparse = False, sep = "\t"):
   """
   The adjacency matrix of a network, or the biadjacency matrix of a bipartite network, optionally
   written to a dense text file, which :func:`load_matrix` reads back.

   Rows and columns follow the network wide node order (component by component); in bipartite
   networks rows are the nodes of type 0 and columns the nodes of type 1, each in that order. Entry
   :math:`(i, j)` is the sum of the attribute ``weight`` of the edges from :math:`i` to :math:`j`,
   or their number if ``weight`` is ``None`` or not an edge attribute. Undirected networks give
   symmetric matrices, with self loops once on the diagonal. Node attributes are not written: use
   :func:`save_network` to keep them, or pass them back to :func:`load_matrix` with the ids.

   :param net: A :class:`Network`, not multilayer.
   :param path: File to write the dense matrix to (no header, ``sep`` between columns), or
      ``None`` not to write it.
   :param weight: Name of the edge attribute summed in the entries, or ``None`` to count edges.
   :param sparse: Whether to return a :class:`scipy.sparse.csr_matrix` instead of a dense
      :class:`numpy.ndarray` (the file, if any, is dense either way).
   :param sep: Column separator of the file.
   :return: ``(matrix, ids)``: the float64 matrix and the node ids in its order, or, if bipartite,
      a pair ``(row_ids, column_ids)``.
   :raises ValueError: If the network is multilayer.

   Example:

   .. code-block:: python

      A, ids = gsk.save_matrix(net)                              # dense NumPy array
      A, ids = gsk.save_matrix(net, "adjacency.txt")             # also written to disk
      back = gsk.load_matrix("adjacency.txt", ids = ids, directed = net.directed)
      M, (rows, columns) = gsk.save_matrix(bipartite_net, sparse = True)
   """
   if net.layer_labels is not None:
      raise ValueError("save_matrix does not support multilayer networks")
   s, t, w = [], [], []
   use = weight is not None and weight in net.edge_attributes
   for c in range(len(net.components)):
      ei, X = net._input_edges(c)
      off = int(net.node_offsets[c])
      s.append(ei[0].cpu().numpy() + off)
      t.append(ei[1].cpu().numpy() + off)
      w.append(X[:, net.edge_attributes.index(weight)].double().cpu().numpy() if use else np.ones(ei.shape[1]))
   s, t, w = np.concatenate(s), np.concatenate(t), np.concatenate(w)
   n = int(net.node_offsets[-1])
   ids = np.concatenate(net.node_ids)
   types = _node_types(net)
   if types is not None:
      pos = np.zeros(n, dtype = np.int64)
      for k in (0, 1):
         pos[types == k] = np.arange((types == k).sum())
      a, b = np.where(types[s] == 0, s, t), np.where(types[s] == 0, t, s)   # rows: type 0
      M = sp.csr_matrix((w, (pos[a], pos[b])), shape = ((types == 0).sum(), (types == 1).sum()))
      ids = (ids[types == 0], ids[types == 1])
   else:
      loop = s == t
      both = ~loop & ~np.bool_(net.directed)
      M = sp.csr_matrix((np.r_[w, w[both]], (np.r_[s, t[both]], np.r_[t, s[both]])), shape = (n, n))
   M.sum_duplicates()
   if path is not None:
      pd.DataFrame(M.toarray()).to_csv(path, sep = sep, header = False, index = False)
   return (M if sparse else M.toarray()), ids
