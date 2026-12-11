"""
Laplacians of network components, their pseudoinverses, and Laplacian solvers; random walks
(stationary distribution, fundamental matrix, hitting times, effective resistances), documented
with the other random walk functions (see :ref:`random-walks`).

All functions take a :class:`~graphoskop.Network` and a component index (default 0,
the largest component; ``None`` applies the function to every component and returns a list).

For undirected networks the Laplacian is :math:`D - A`. For directed networks ``kind`` selects
(the default is ``"chung"``, which is real, symmetric and positive semidefinite, so that
pseudoinverses use a Cholesky factorization and distances are metrics):

* ``"out"``: out-degree Laplacian :math:`D_{out} - A`.
* ``"magnetic"``: magnetic Laplacian :math:`D_s - A_s \\odot e^{i \\Theta}`, with
  :math:`A_s = (A + A^T) / 2`, :math:`D_s` its degree matrix and
  :math:`\\Theta = 2 \\pi q (A - A^T)`. Hermitian and complex valued.
* ``"chung"``: Chung's combinatorial Laplacian :math:`\\Phi - (\\Phi P + P^T \\Phi) / 2`, with
  :math:`P` the random walk transition matrix with teleportation probability ``alpha`` (dangling
  nodes teleport uniformly) and :math:`\\Phi` the diagonal matrix of its stationary distribution.
  Symmetric and real valued; dense if ``alpha > 0`` or there are dangling nodes. The stationary
  distribution is available on its own as :func:`~graphoskop.stationary_distribution`.

:math:`A` is the (weighted) adjacency matrix; parallel edges are summed and self loops do not
affect the Laplacian. Rows and columns are ordered by internal node index. Weights must be
non-negative: signs go in a separate edge attribute (below).

**Signed networks** (see :doc:`signed`): with ``sign`` naming the edge attribute of the signs
(+1 / -1; 0 and NaN mean no edge), :math:`A` is the signed adjacency matrix, each entry the sign
times the weight, parallel edges summed with their signs. ``kind`` then selects, for undirected
networks:

* ``"opposing"`` (default): the signed Laplacian :math:`\\bar D - A`, :math:`\\bar D_{ii} = \\sum_j
  |A_{ij}|` (Hou, 2005; Kunegis et al., 2010, "Spectral analysis of signed graphs for clustering,
  prediction and visualization"): a negative edge pulls its two nodes to opposite values. Positive
  semidefinite, and singular exactly when the component is structurally balanced, its null vector
  then the +1 / -1 vector of the two factions. Its effective resistances are the signed resistance
  distances of Kunegis et al.
* ``"repelling"``: :math:`D - A`, :math:`D_{ii} = \\sum_j A_{ij}` (net degrees): a negative edge
  pushes its nodes apart (Shi et al., 2019, "Dynamics over signed networks"). Symmetric but
  indefinite: pseudoinverses use a singular value decomposition, solvers least squares, and
  effective resistances can be negative.

and for directed networks:

* ``"magnetic"`` (default): the magnetic signed Laplacian of He et al. (2022, "MSGNN: a spectral
  graph neural network based on a novel magnetic signed Laplacian"),
  :math:`\\tilde D - \\tilde A \\odot e^{i \\Theta}`, with :math:`\\tilde A = (A + A^T) / 2` (signed),
  :math:`\\tilde D_{ii} = \\sum_j (|A_{ij}| + |A_{ji}|) / 2` and :math:`\\Theta = 2 \\pi q (A - A^T)`.
  Hermitian positive semidefinite for every charge ``q``; without signs it is the magnetic
  Laplacian above, without directions (``q = 0`` or symmetric :math:`A`) the opposing one. Two
  reciprocal edges of opposite signs and equal weights cancel in :math:`\\tilde A` but keep their
  degree.
* ``"sign_magnetic"``: the sign-magnetic Laplacian of Fiorini et al. (2023, "SigMaNet: one
  Laplacian to rule them all"), :math:`\\bar D_s - A_s \\odot (1 1^T - \\mathrm{sgn}|A - A^T| + i\\,
  \\mathrm{sgn}(|A| - |A^T|))`, with :math:`A_s = (A + A^T) / 2` and :math:`\\bar D_s` the row sums of
  :math:`|A_s|`: without parameters, positive semidefinite, equal to the magnetic Laplacian with
  ``q = 0.25`` on unweighted unsigned networks (also available without signs). Two reciprocal
  edges of opposite signs and equal weights vanish from it altogether, which can split a component
  into blocks.
* ``"out"``: :math:`\\bar D_{out} - A`, :math:`\\bar D_{out}` the row sums of :math:`|A|`.

``"chung"`` is a random walk Laplacian and needs non-negative weights: it is refused with signs.
Null spaces (balanced signs and phases, block by block) are found exactly, so pseudoinverses and
solvers of the positive semidefinite kinds work as for unsigned networks. Signed multilayer
networks, hypergraphs and simplicial complexes are not supported.

In multilayer networks :math:`A` is the supra-adjacency matrix: rows and columns are the copies
``(entity, layer)`` of the component, and couplings and other interlayer edges are entries like
intra-layer edges, so :math:`L` is the supra-Laplacian (as in Coscia, 2022, "Generalized Euclidean
measure to estimate distances on multilayer networks"). Coupling weights must be positive, so that
a component is connected through them; infinitely strong couplings give the Laplacian of
:func:`~graphoskop.aggregate_network`. Dense matrices have one row per copy, so they take about
:math:`L^2` times the memory of a single layer with :math:`L` layers: on large networks, prefer
:func:`~graphoskop.laplacian_solver`. The random walks of :func:`stationary_distribution` and of
the Chung Laplacian move along couplings like along any edge, with probability proportional to
their weight.

Hypergraphs (see :doc:`higher_order`) use the random walk of Zhou, Huang and Schölkopf (2006):
from a node, a hyperedge containing it with probability proportional to its weight :math:`w(e)`
(``weight`` names a hyperedge attribute; 1 without it), then a node of that hyperedge uniformly,
itself included. Every function here works on the network of that walk
(:func:`~graphoskop.hypergraph_walk_network`), with weights
:math:`A_{uv} = \\sum_{e \\ni u, v} w(e) / |e|`: the Laplacian :math:`D - A` is the hypergraph
Laplacian of Zhou et al., effective resistances are those of the incidence graph between nodes,
and the stationary distribution (without teleportation) is proportional to
:math:`\\sum_{e \\ni u} w(e)`. Building that network takes memory and time growing with the
squares of the hyperedge sizes. Other walk models (Carletti et al., 2020; edge-dependent vertex
weights, Chitra and Raphael, 2019) are networks of :func:`~graphoskop.hypergraph_walk_network`
to pass to these functions. Directed hypergraphs are not supported yet. Simplicial complexes use
their 1-skeleton, unweighted: its Laplacian is the Hodge Laplacian :math:`L_0 = B_1 B_1^T` (see
:func:`~graphoskop.hodge_laplacian` for the Laplacians of edges and higher simplices).
"""

import math
import warnings

import numpy as np
import scipy.sparse as sp
import torch
from scipy.sparse.csgraph import breadth_first_order, connected_components

from ._policy import _higher_order
from ._views import _incidence, _walk_view
from .network import _quiet_sparse


def _weights(net, component, weight):
   """
   Edge weights of a component.

   :param net: Network.
   :param component: Component index.
   :param weight: Edge attribute name used as weight, or ``None`` for unit weights.
   :return: Weights, in the dtype of the edge attributes.
   """
   data = net.components[component]
   if weight is None:
      return torch.ones(data.edge_index.shape[1], dtype = data.edge_attr.dtype, device = data.edge_index.device)
   return net._numeric_edge(weight, component)


def _walk(ei, w, n, alpha, tol, max_iter, v = None):
   """
   Random walk with teleportation and its stationary distribution, by power iteration.

   :param ei: Edge index.
   :param w: Edge weights.
   :param n: Number of nodes.
   :param alpha: Teleportation probability.
   :param tol: Convergence threshold (L1).
   :param max_iter: Maximum number of iterations.
   :param v: Teleportation distribution (float64, summing to 1; also used from dangling nodes), or
      ``None`` for uniform.
   :return: Stationary distribution, transition probability of each edge (without
      teleportation) and mask of dangling nodes, in float64.
   """
   s, t = ei
   d = torch.zeros(n, dtype = torch.float64, device = w.device).index_add_(0, s, w.double())
   p = w.double() / d[s]
   dangling = d == 0
   phi = torch.full((n,), 1 / n, dtype = torch.float64, device = w.device)
   for _ in range(max_iter):
      jump = alpha + (1 - alpha) * phi[dangling].sum()
      new = (1 - alpha) * torch.zeros_like(phi).index_add_(0, t, phi[s] * p) + (jump / n if v is None else jump * v)
      done = (new - phi).abs().sum() < tol
      phi = new
      if done:
         return phi, p, dangling
   warnings.warn("stationary distribution: power iteration did not converge")
   return phi, p, dangling


@_higher_order(hypergraph = True, simplicial = True)
def stationary_distribution(net, component = 0, weight = None, alpha = 0.15, tol = 1e-12, max_iter = 10000):
   """
   Stationary distribution of the random walk with teleportation on network components.

   At each step the walker follows an out edge with probability proportional to its weight, or,
   with probability ``alpha``, jumps to a uniformly random node. Dangling nodes (without out edges)
   always jump. With ``alpha = 0`` this is the plain random walk, whose stationary distribution is
   unique only on strongly connected aperiodic components. On undirected networks with
   ``alpha = 0`` it is proportional to the (weighted) degree.

   :param net: A :class:`~graphoskop.Network`.
   :param component: Index of the component (0 is the largest), or ``None`` for all components.
   :param weight: Name of the edge attribute used as edge weight, or ``None`` for unit weights.
   :param alpha: Teleportation probability.
   :param tol: Convergence threshold of the power iteration (L1 change between iterations).
   :param max_iter: Maximum number of power iterations.
   :return: Float64 vector of length ``n`` summing to 1, on the device of the component, or a list
      of them if ``component`` is ``None``.

   Example:

   .. code-block:: python

      import graphoskop as gsk

      net = gsk.load_network("edges.tsv", directed = True)
      phi = gsk.stationary_distribution(net)                 # PageRank, damping 0.85
      phi = gsk.stationary_distribution(net, alpha = 0)      # plain random walk
   """
   if not _incidence(net, weight):
      net, weight = _walk_view(net, weight)
   if component is None:
      return [stationary_distribution(net, c, weight, alpha, tol, max_iter) for c in range(len(net.components))]
   if net.higher_order == "hypergraph":   # large hyperedges: the walk through the incidence matrix (see set_hypergraph_route)
      from .higher_order import _incidence_operator
      n, _, _, step, d = _incidence_operator(net, component, weight)
      dangling = d == 0
      phi = torch.full((n,), 1 / n, dtype = torch.float64, device = d.device)
      for _ in range(max_iter):
         new = (1 - alpha) * step(phi) + (alpha + (1 - alpha) * phi[dangling].sum()) / n
         done = (new - phi).abs().sum() < tol
         phi = new
         if done:
            return phi
      warnings.warn("stationary distribution: power iteration did not converge")
      return phi
   data = net.components[component]
   return _walk(data.edge_index, _weights(net, component, weight), data.num_nodes, alpha, tol, max_iter)[0]


def _transition(net, component, weight, alpha):
   """
   Column stochastic transition matrix of the random walk with teleportation (mass moves from
   column to row): :math:`W = W_0 + \\frac{1}{n} 1 j^T`, with :math:`W_0` the moves along the edges
   (probability proportional to the weight, times :math:`1 - \\alpha`) and :math:`j_s` the probability
   of jumping from node :math:`s` to a uniformly random node (:math:`\\alpha`, or 1 from dangling
   nodes). Self loops are moves that stay.

   :return: ``(W0, j, d)``: sparse float64 COO tensor, jump vector and out strength of every node.
   :raises ValueError: If some weights are negative or NaN.
   """
   data = net.components[component]
   (s, t), n = data.edge_index, data.num_nodes
   w = _weights(net, component, weight).double()
   if bool(torch.isnan(w).any()) or bool((w < 0).any()):
      raise ValueError("random walk: edge weights must be non negative numbers")
   d = torch.zeros(n, dtype = torch.float64, device = w.device).index_add_(0, s, w)
   with _quiet_sparse():
      W0 = torch.sparse_coo_tensor(torch.stack([t, s]), (1 - alpha) * w / d[s], (n, n)).coalesce()
   return W0, alpha + (1 - alpha) * (d == 0).double(), d


def _single_class(net, component, d, alpha):
   """
   Checks that the random walk has a unique stationary distribution: on directed components
   without teleportation, a single closed class (a strongly connected component that the walk
   cannot leave; dangling nodes jump, so they leave).

   :raises ValueError: If there are several closed classes.
   """
   if not net.directed or alpha > 0:
      return
   data = net.components[component]
   s, t = data.edge_index.cpu().numpy()
   n = data.num_nodes
   _, lab = connected_components(sp.csr_matrix((np.ones(len(s)), (s, t)), shape = (n, n)), directed = True, connection = "strong")
   leaves = np.zeros(lab.max() + 1, dtype = bool)
   leaves[lab[s[lab[s] != lab[t]]]] = True
   leaves[lab[(d == 0).cpu().numpy()]] = True
   if (~leaves).sum() > 1:
      raise ValueError(f"random walk: {(~leaves).sum()} groups of nodes the walk cannot leave, so no unique stationary distribution (use alpha > 0)")


def _stationary(net, W, d, alpha):
   """
   Stationary distribution of a dense column stochastic matrix ``W``: proportional to the strength
   on undirected networks without teleportation, otherwise from :math:`(I - W + 1 1^T / n) \\pi = 1 / n`
   (exact also on periodic chains).
   """
   if not net.directed and alpha == 0:
      return d / d.sum()
   n = W.shape[0]
   return torch.linalg.solve(torch.eye(n, dtype = W.dtype, device = W.device) - W + 1 / n, torch.full((n,), 1 / n, dtype = W.dtype, device = W.device))


@_higher_order(hypergraph = True, simplicial = True)
def fundamental_matrix(net, component = 0, weight = None, alpha = 0.):
   """
   Fundamental matrix of the random walk on network components (Kemeny and Snell, 1960):

   .. math::

      F = (I - W + W^\\infty)^{-1} = \\sum_{k \\geq 0} (W - W^\\infty)^k,

   with :math:`W` the column stochastic transition matrix (:math:`W_{ji}` the probability of a step
   from :math:`i` to :math:`j`, so that :math:`W^k a` is where the mass :math:`a` is after
   :math:`k` steps) and :math:`W^\\infty = \\pi 1^T` its limit, every column being the stationary
   distribution :math:`\\pi`. For a vector :math:`\\delta` summing to zero,
   :math:`F \\delta = \\sum_k W^k \\delta`. Used by :func:`~graphoskop.annihilation_distance`.

   At each step the walker follows an out edge with probability proportional to its weight (self
   loops make it stay), or, with probability ``alpha``, jumps to a uniformly random node; dangling
   nodes always jump. The walk must have a unique stationary distribution: always on undirected
   components and with ``alpha > 0``; on directed components without teleportation, there must be
   a single group of nodes that the walk cannot leave (nodes outside it are left forever, and get
   no stationary mass). On periodic walks (e.g. bipartite networks without teleportation) :math:`F`
   exists, and the series converges in the Cesaro sense (averages of its partial sums).

   Dense: :math:`O(n^3)` time and a few :math:`n^2` matrices, on the device of the component.

   :param net: A :class:`~graphoskop.Network`.
   :param component: Index of the component (0 is the largest), or ``None`` for all components.
   :param weight: Name of the edge attribute used as edge weight, or ``None`` for unit weights.
   :param alpha: Teleportation probability.
   :return: Float64 ``n`` by ``n`` tensor, or a list of them if ``component`` is ``None``.
   :raises ValueError: If the walk has no unique stationary distribution, or some weights are
      negative.

   Example:

   .. code-block:: python

      import graphoskop as gsk

      net = gsk.load_network("edges.tsv", "nodes.tsv")
      F = gsk.fundamental_matrix(net)
      d = gsk.annihilation_distance(net, "y2000", "y2010", F = F)
   """
   net, weight = _walk_view(net, weight)
   if component is None:
      return [fundamental_matrix(net, c, weight, alpha) for c in range(len(net.components))]
   W0, j, d = _transition(net, component, weight, alpha)
   _single_class(net, component, d, alpha)
   n = W0.shape[0]
   W = W0.to_dense() + j[None] / n
   pi = _stationary(net, W, d, alpha)
   W.neg_().diagonal().add_(1)
   W += pi[:, None]
   return torch.linalg.inv(W)


def _gauge(u, v, th, n, slack = None):
   """
   Null space of a Hermitian Laplacian :math:`L = D - H` with :math:`D_{uu} \\geq \\sum_v |H_{uv}|`
   (magnetic, signed and sign-magnetic Laplacians), if any.

   The nonzero entries :math:`H_{uv}` split the nodes into blocks (connected pieces). A block is
   singular when no node of it is ``slack`` (a diagonal larger than the sum of the moduli of its
   row) and its phases are balanced: the phases are propagated along a breadth first spanning
   forest (by pointer jumping, from a virtual root joined to the first node of every block) and
   checked on every entry. The null space vector of a singular block is :math:`e^{i \\theta}` on
   it, 0 elsewhere.

   :param u: Row of each nonzero entry :math:`H_{uv}`, ``u != v`` (both directions).
   :param v: Column of each nonzero entry.
   :param th: Phase :math:`\\arg H_{uv}` of each entry.
   :param n: Number of nodes.
   :param slack: Boolean array of the slack nodes, or ``None``.
   :return: ``None`` if :math:`L` is nonsingular, the null space vector if one block covering all
      nodes is singular, otherwise an ``n`` by ``k`` array, one column per singular block.
   """
   u, v, th = (x.cpu().numpy() if torch.is_tensor(x) else np.asarray(x) for x in (u, v, th))
   labels = connected_components(sp.csr_matrix((np.ones(len(u)), (u, v)), shape = (n, n)), directed = False)[1]
   roots = np.unique(labels, return_index = True)[1]
   k = len(roots)
   U, V = np.concatenate([u, np.full(k, n), roots]), np.concatenate([v, roots, np.full(k, n)])
   T = np.concatenate([th, np.zeros(2 * k)])
   par = breadth_first_order(sp.csr_matrix((np.ones(len(U)), (U, V)), shape = (n + 1, n + 1)), n, directed = False, return_predecessors = True)[1]
   par[n] = n
   ph = -np.asarray(sp.csr_matrix((T, (U, V)), shape = (n + 1, n + 1))[par, np.arange(n + 1)]).ravel()
   while (par != n).any():
      ph, par = ph + ph[par], par[par]
   ph = ph[:n]
   ok = np.ones(k, dtype = bool)
   ok[labels[u[np.abs(np.exp(1j * (th - ph[u] + ph[v])) - 1) > 1e-6]]] = False
   if slack is not None:
      ok[labels[np.asarray(slack, dtype = bool)]] = False
   if not ok.any():
      return None
   g = np.exp(1j * ph)
   if k == 1:
      return g
   G = np.zeros((n, int(ok.sum())), dtype = complex)
   for col, b in enumerate(np.nonzero(ok)[0]):
      G[labels == b, col] = g[labels == b]
   return G


def _kind(net, kind, signed):
   """
   Laplacian kind of ``net``: ``kind`` checked, or the default for the network (``None``).

   :param net: Network.
   :param kind: Requested kind, or ``None``.
   :param signed: Whether a sign attribute is given.
   :return: Kind: for undirected networks ``"opposing"`` or ``"repelling"`` if signed, ``kind``
      unchanged (it does not matter) if not.
   :raises ValueError: For unknown kinds, ``"chung"`` with signs (a random walk needs non-negative
      weights), or ``"opposing"`` / ``"repelling"`` on directed networks.
   """
   kinds = ("chung", "magnetic", "sign_magnetic", "out", "opposing", "repelling")
   if kind is not None and kind not in kinds:
      raise ValueError(f"unknown Laplacian kind: {kind!r}; kinds: {', '.join(kinds)}")
   if signed and kind == "chung":
      raise ValueError("the Chung Laplacian is a random walk Laplacian, which needs non-negative weights: for signed networks use 'opposing' or 'repelling' (undirected), 'magnetic', 'sign_magnetic' or 'out' (directed)")
   if not net.directed:
      return ("repelling" if kind == "repelling" else "opposing") if signed else kind
   if kind in ("opposing", "repelling"):
      raise ValueError(f"kind {kind!r} is for undirected signed networks: for directed ones use 'magnetic', 'sign_magnetic' or 'out'")
   return kind if kind is not None else ("magnetic" if signed else "chung")


def _null(G, dtype, dev):
   """Null space from :func:`_gauge` as a tensor (real if ``dtype`` is real: signs only), or ``None``."""
   if G is None:
      return None
   if not dtype.is_complex:
      G = np.round(G.real)
   return torch.tensor(G, dtype = dtype, device = dev)


def _operator(net, component, weight, kind, q, alpha, dtype, sign = None):
   """
   Laplacian of a component as a sparse part plus a low rank part, with its null space.

   The Laplacian is :math:`L = S - (g 1^T + 1 g^T) / 2`.

   :param net: Network.
   :param component: Component index.
   :param weight: Edge attribute name used as weight, or ``None``.
   :param kind: Laplacian kind (see :func:`_kind`), or ``None`` for the default.
   :param q: Magnetic charge.
   :param alpha: Chung teleportation probability.
   :param dtype: Real floating point type (complex counterpart for complex Laplacians).
   :param sign: Edge attribute holding the sign of every edge, or ``None`` (unsigned).
   :return: ``(S, g, null, psd, hermitian)``: coalesced sparse COO tensor, low rank vector or
      ``None``, null space (vector, or matrix with one column per singular block, entries of modulus
      1 on their block) or ``None`` if unknown or trivial, whether :math:`L` is Hermitian positive
      semidefinite with that null space, and whether it is Hermitian.
   :raises ValueError: For negative weights (signs go in ``sign``), signed multilayer networks,
      and the kinds :func:`_kind` refuses.
   """
   data = net.components[component]
   n, ei = data.num_nodes, data.edge_index
   dev = ei.device
   w = _weights(net, component, weight).to(dtype)
   if bool((w < 0).any()):
      raise ValueError("negative edge weights: for a signed Laplacian give non-negative weights and the signs in an edge attribute (sign = ...)")
   signed = sign is not None
   if signed:
      if net.layer_labels is not None:
         raise ValueError("signed Laplacians of multilayer networks are not supported: build a signed network first (signed_network)")
      w = w * torch.sign(net._numeric_edge(sign, component).to(dtype)).nan_to_num(0)
      w[ei[0] == ei[1]] = 0   # self loops do not affect the Laplacian
   kind = _kind(net, kind, signed)
   ones = torch.ones(n, dtype = dtype, device = dev)
   cdtype = torch.complex64 if dtype == torch.float32 else torch.complex128

   def coo(i, x):
      with _quiet_sparse():
         return torch.sparse_coo_tensor(i, x, (n, n)).coalesce()

   def hermitian(u, v, h, c):   # L = diag(sum of c by row) - H, H_uv = h, with its null space
      S = coo(torch.cat([torch.stack([u, v]), torch.stack([u, u])], 1), torch.cat([-h, c.to(h.dtype)]))
      off = (u != v) & (h.abs() > 0)
      slack = torch.zeros(n, dtype = torch.bool, device = dev)
      tight = coo(torch.stack([u, v]), (c - h.abs()).to(dtype)).values()   # per pair: degree beyond |H_uv|
      pair = coo(torch.stack([u, v]), torch.ones_like(c)).indices()
      loose = tight > 1e-12 * (1 + c.abs().max())
      slack[pair[0][loose]] = True
      slack[pair[1][loose]] = True
      th = torch.angle(h[off]) if h.is_complex() else torch.where(h[off] < 0, math.pi, 0.)
      return S, None, _null(_gauge(u[off], v[off], th.double(), n, slack.cpu().numpy()), h.dtype, dev), True, True

   if not net.directed and signed:
      A = coo(ei, w)   # parallel edges summed, with their signs
      (s, t), x = A.indices(), A.values()
      if kind == "repelling":
         S = coo(torch.cat([torch.stack([s, t]), torch.stack([s, s])], 1), torch.cat([-x, x]))
         return S, None, None, False, True
      return hermitian(s, t, x, x.abs())
   if not net.directed or kind == "out":
      S = coo(torch.cat([ei, ei[0].repeat(2, 1)], 1), torch.cat([-w, w.abs()]))
      return S, None, None if net.directed else ones, not net.directed, not net.directed
   if kind == "chung":
      s, t = ei
      phi, p, dangling = _walk(ei, w, n, alpha, 1e-12, 10000)
      x = ((1 - alpha) * phi[s] * p / 2).to(dtype)
      r = torch.arange(n, device = dev)
      S = coo(torch.cat([ei, ei.flip(0), torch.stack([r, r])], 1), torch.cat([-x, -x, phi.to(dtype)]))
      return S, (phi * (alpha + (1 - alpha) * dangling) / n).to(dtype), ones, True, True
   cw = w.to(cdtype)
   z = coo(torch.cat([ei, ei.flip(0)], 1), torch.cat([cw, 1j * cw]))
   (u, v), a, b = z.indices(), z.values().real, z.values().imag   # a = A_uv, b = A_vu
   if kind == "magnetic":   # He et al. (2022); Fanuel et al. (2018) without signs
      th = 2 * math.pi * q * (a - b)
      if not signed:   # as before signs: the gauge of the phases Theta
         S = coo(torch.cat([z.indices(), torch.stack([u, u])], 1), torch.cat([-(a + b) / 2 * torch.exp(1j * th), ((a + b) / 2).to(cw.dtype)]))
         g = _gauge(u, v, th.double(), n)
         return S, None, None if g is None else torch.tensor(g, dtype = cw.dtype, device = dev), True, True
      return hermitian(u, v, (a + b) / 2 * torch.exp(1j * th), (a.abs() + b.abs()) / 2)
   if kind == "sign_magnetic":   # Fiorini et al. (2023)
      As = (a + b) / 2
      h = torch.where(a == b, As.to(cdtype), 1j * torch.sign(a.abs() - b.abs()) * As)
      return hermitian(u, v, h, As.abs())
   raise ValueError(f"unknown Laplacian kind: {kind}")


def _signed_view(net, weight, sign):
   """``_walk_view``, refusing signs on hypergraphs and simplicial complexes."""
   if sign is not None and getattr(net, "higher_order", None) is not None:
      raise ValueError("signed Laplacians of hypergraphs and simplicial complexes are not supported")
   return _walk_view(net, weight)


def _dense(S, g):
   """
   Dense Laplacian from its sparse and low rank parts, with a single ``n`` by ``n`` allocation.

   :param S: Sparse part.
   :param g: Low rank vector, or ``None``.
   :return: Dense Laplacian.
   """
   L = S.to_dense()
   if g is not None:
      ones = torch.ones_like(g)
      L.addr_(g, ones, alpha = -0.5).addr_(ones, g, alpha = -0.5)
   return L


def _pinv_null(L, g):
   """
   Pseudoinverse of a Hermitian positive semidefinite matrix whose null space is spanned by ``g``
   (with :math:`|g_i| = 1`), or which is positive definite if ``g`` is ``None``.

   Uses :math:`L^+ = (L + g g^H / n)^{-1} - g g^H / n` (with several null vectors, one per block
   of a block diagonal :math:`L`, the projector :math:`Q Q^H` onto their span), computed in place on ``L`` with a
   Cholesky factorization. The factorization runs on the transposed view, which is column major
   as LAPACK expects, so no copy of ``L`` is made. The view holds :math:`\\overline{L}`, whose
   inverse is the conjugate of the inverse, and the transpose of that conjugate is again the
   inverse of the Hermitian matrix :math:`L`.

   :param L: Matrix, overwritten with the result.
   :param g: Null space vector, matrix of null space vectors with disjoint supports (one column per
      block), or ``None``.
   :return: ``L``, now holding the pseudoinverse.
   """
   n = L.shape[0]
   Q = None if g is None or g.dim() == 1 else g / g.abs().pow(2).sum(0).sqrt()   # several blocks: orthonormal columns
   if g is not None:
      L.addr_(g, g.conj(), alpha = 1 / n) if Q is None else L.addmm_(Q, Q.mH)
   M = L.mT
   torch.linalg.cholesky(M, out = M)
   torch.cholesky_inverse(M, out = M)
   if g is not None:
      L.addr_(g, g.conj(), alpha = -1 / n) if Q is None else L.addmm_(Q, Q.mH, alpha = -1)
   return L


@_higher_order(hypergraph = True, simplicial = True)
def laplacian(net, component = 0, weight = None, kind = None, q = 0.25, alpha = 0.05, sparse = False, sign = None):
   """
   Laplacian of network components (see the module description for the available kinds).

   :param net: A :class:`~graphoskop.Network`.
   :param component: Index of the component (0 is the largest), or ``None`` for all components.
   :param weight: Name of the edge attribute used as edge weight, or ``None`` for unit weights.
   :param kind: Laplacian kind: for directed networks ``"chung"`` (the default without signs),
      ``"magnetic"`` (the default with signs), ``"sign_magnetic"`` or ``"out"``; for undirected
      signed networks ``"opposing"`` (the default) or ``"repelling"`` (see the module description).
      ``None`` picks the default.
   :param q: Charge of the magnetic Laplacian.
   :param alpha: Teleportation probability of the Chung Laplacian.
   :param sparse: Return a sparse CSR tensor instead of a dense one. Not possible for a Chung
      Laplacian with teleportation or dangling nodes, which is dense.
   :param sign: Edge attribute (name or position) holding the sign of every edge, for a signed
      Laplacian, or ``None``.
   :return: ``n`` by ``n`` tensor on the device of the component, or a list of them if
      ``component`` is ``None``.
   :raises ValueError: For negative weights (signs go in ``sign``), ``"chung"`` with signs, signed
      multilayer networks, hypergraphs or simplicial complexes.

   Example:

   .. code-block:: python

      import graphoskop as gsk

      net = gsk.load_network("edges.tsv", directed = True)
      L = gsk.laplacian(net)                                   # largest component, out-degree
      L = gsk.laplacian(net, kind = "magnetic", sparse = True)

      signed = gsk.signed_network(trust, weight = "score")    # sign attribute "sign"
      L = gsk.laplacian(signed, sign = "sign")                 # opposing (undirected) or magnetic signed (directed)
      L = gsk.laplacian(signed, sign = "sign", kind = "sign_magnetic")
   """
   net, weight = _signed_view(net, weight, sign)
   if component is None:
      return [laplacian(net, c, weight, kind, q, alpha, sparse, sign) for c in range(len(net.components))]
   S, g, _, _, _ = _operator(net, component, weight, kind, q, alpha, net.components[component].edge_attr.dtype, sign)
   if not sparse:
      return _dense(S, g)
   if g is not None and bool(g.any()):
      raise ValueError("this Chung Laplacian is dense: use alpha = 0 on a component without dangling nodes, or sparse = False")
   with _quiet_sparse():
      return S.to_sparse_csr()


@_higher_order(hypergraph = True, simplicial = True)
def laplacian_pinv(net, component = 0, weight = None, kind = None, q = 0.25, alpha = 0.05, sign = None):
   """
   Moore-Penrose pseudoinverse of the Laplacian of network components.

   Undirected, ``"magnetic"``, ``"sign_magnetic"``, ``"opposing"`` and ``"chung"`` Laplacians are
   Hermitian positive semidefinite with a known null space (constant vector, gauge vector of
   balanced phases or signs, one per block of a block diagonal Laplacian, or none), so the
   pseudoinverse is computed exactly and in place with a Cholesky factorization: the only
   ``n`` by ``n`` matrix allocated is the result. ``"out"`` and ``"repelling"`` have no known null
   space and use :func:`torch.linalg.pinv` (singular value decomposition, several ``n`` by ``n``
   matrices, small singular values below its default threshold are treated as zero). For components too large for
   a dense ``n`` by ``n`` matrix, use :func:`laplacian_solver`.

   :param net: A :class:`~graphoskop.Network`.
   :param component: Index of the component (0 is the largest), or ``None`` for all components.
   :param weight: Name of the edge attribute used as edge weight, or ``None`` for unit weights.
   :param kind: Laplacian kind: for directed networks ``"chung"`` (the default without signs),
      ``"magnetic"`` (the default with signs), ``"sign_magnetic"`` or ``"out"``; for undirected
      signed networks ``"opposing"`` (the default) or ``"repelling"`` (see the module description).
      ``None`` picks the default.
   :param q: Charge of the magnetic Laplacian.
   :param alpha: Teleportation probability of the Chung Laplacian; use ``alpha > 0`` unless the
      component is strongly connected and aperiodic.
   :param sign: Edge attribute (name or position) holding the sign of every edge, for a signed
      Laplacian, or ``None``.
   :return: Dense ``n`` by ``n`` tensor on the device of the component, or a list of them if
      ``component`` is ``None``.

   Example:

   .. code-block:: python

      import graphoskop as gsk

      net = gsk.load_network("edges.tsv")
      lp = gsk.laplacian_pinv(net)                            # largest component, unweighted
      lps = gsk.laplacian_pinv(net, None, weight = "weight")  # all components, weighted

      net = gsk.load_network("edges.tsv", directed = True)
      lp = gsk.laplacian_pinv(net, kind = "magnetic", q = 0.1)
      lp = gsk.laplacian_pinv(net, kind = "chung", alpha = 0.1)
      lp = gsk.laplacian_pinv(signed, sign = "sign")        # signed network (see signed_network)
   """
   net, weight = _signed_view(net, weight, sign)
   if component is None:
      return [laplacian_pinv(net, c, weight, kind, q, alpha, sign) for c in range(len(net.components))]
   S, g, null, psd, hermitian = _operator(net, component, weight, kind, q, alpha, net.components[component].edge_attr.dtype, sign)
   L = _dense(S, g)
   del S
   return _pinv_null(L, null) if psd else torch.linalg.pinv(L, hermitian = hermitian)


@_higher_order(hypergraph = True, simplicial = True)
def effective_resistance(net, component = 0, lpinv = None, weight = None, kind = None, q = 0.25, alpha = 0.05, sign = None):
   """
   Effective resistance between all pairs of nodes,
   :math:`R_{uv} = (e_u - e_v)^H L^+ (e_u - e_v) = L^+_{uu} + L^+_{vv} - L^+_{uv} - L^+_{vu}`,
   with :math:`L^+` the pseudoinverse of the Laplacian (see
   :func:`~graphoskop.laplacian`). For complex Laplacians the real part is taken.

   :math:`L^+` is used as given in ``lpinv`` (a dense tensor from
   :func:`~graphoskop.laplacian_pinv`, left unchanged), or computed if ``None``. A
   computed real symmetric :math:`L^+` is turned into :math:`R` in place, so no further ``n`` by
   ``n`` matrix is allocated.

   :param net: A :class:`~graphoskop.Network`.
   :param component: Index of the component (0 is the largest), or ``None`` for all components.
      With ``None``, ``lpinv`` is given as a list with one entry per component.
   :param lpinv: Cached dense pseudoinverse, or ``None``.
   :param weight: Name of the edge attribute used as edge weight, or ``None`` for unit weights.
   :param kind: Laplacian kind: for directed networks ``"chung"`` (the default without signs),
      ``"magnetic"`` (the default with signs), ``"sign_magnetic"`` or ``"out"``; for undirected
      signed networks ``"opposing"`` (the default) or ``"repelling"`` (see the module description).
      ``None`` picks the default.
   :param q: Charge of the magnetic Laplacian.
   :param alpha: Teleportation probability of the Chung Laplacian.
   :param sign: Edge attribute (name or position) holding the sign of every edge, for a signed
      Laplacian, or ``None``. With the ``"opposing"`` Laplacian this is the signed resistance distance of
      Kunegis et al. (2010); with ``"repelling"`` it can be negative.
   :return: Real ``n`` by ``n`` tensor, rows and columns ordered by internal node index, or a list
      of them if ``component`` is ``None``.

   Example:

   .. code-block:: python

      import graphoskop as gsk

      net = gsk.load_network("edges.tsv")
      R = gsk.effective_resistance(net, weight = "weight")
      c, i = net.node_map["alice"]
      c, j = net.node_map["bob"]
      r = R[i, j]                                     # if both are in component 0
   """
   net, weight = _signed_view(net, weight, sign)
   if component is None:
      pick = lambda x, c: x[c] if isinstance(x, list) else x
      return [effective_resistance(net, c, pick(lpinv, c), weight, kind, q, alpha, sign) for c in range(len(net.components))]
   own = lpinv is None
   if own:
      lpinv = laplacian_pinv(net, component, weight, kind, q, alpha, sign)
   d = lpinv.diagonal().real.clone()
   if lpinv.is_complex():
      R = lpinv.real.mul(-2)
   elif not net.directed or kind != "out":
      R = lpinv.mul_(-2) if own else lpinv.mul(-2)
   else:
      R = torch.add(lpinv, lpinv.mT).neg_()
   ones = torch.ones_like(d)
   R.addr_(d, ones).addr_(ones, d)
   R.fill_diagonal_(0)
   return R


@_higher_order(hypergraph = True, simplicial = True)
def hitting_time(net, component = 0, lpinv = None, weight = None, alpha = 0):
   """
   Hitting times between all pairs of nodes: :math:`H_{ij}` is the expected number of steps a
   random walk starting at :math:`i` takes to reach :math:`j` for the first time
   (:math:`H_{ii} = 0`). The walk is the one of :func:`stationary_distribution`: it follows an out
   edge with probability proportional to its weight (self loops included: the walk may stay), or,
   with probability ``alpha``, jumps to a uniformly random node; dangling nodes always jump. Hitting
   times are not symmetric, even in undirected networks; :math:`H_{ij} + H_{ji}` is the commute
   time, :math:`\\mathrm{vol} \\cdot R_{ij}` in undirected networks (:func:`effective_resistance`).

   * Undirected networks with ``alpha = 0``: from the Laplacian pseudoinverse,
     :math:`H_{ij} = \\sum_k d_k (L^+_{ik} - L^+_{ij} - L^+_{jk} + L^+_{jj})`, with :math:`d` the
     (weighted) degrees. :math:`L^+` is used as given in ``lpinv`` (from
     :func:`laplacian_pinv` with the same ``weight``) or computed.
   * Otherwise (directed networks, or ``alpha > 0``), from the fundamental matrix of the walk
     (Kemeny and Snell): :math:`H_{ij} = (Z_{jj} - Z_{ij}) / \\pi_j`, with
     :math:`Z = (I - P + \\mathbf{1} \\pi^T)^{-1}`, :math:`P` the transition matrix and :math:`\\pi`
     its stationary distribution, found exactly (not by power iteration), so periodic walks are
     fine. ``lpinv`` is ignored. With ``alpha = 0`` the walk must be able to reach every node from
     every node (dangling nodes jump anywhere, so this fails when a set of nodes has edges only
     among themselves; restrict to a strongly connected component, see
     :func:`~graphoskop.to_strongly_connected`, or use ``alpha > 0``), otherwise some hitting
     times are infinite.

   Both are dense :math:`O(n^3)` computations in float64 on the device of the component, with a few
   ``n`` by ``n`` matrices. In multilayer networks the walk moves along couplings like along any
   edge.

   :param net: A :class:`~graphoskop.Network`.
   :param component: Index of the component (0 is the largest), or ``None`` for all components.
      With ``None``, ``lpinv`` is given as a list with one entry per component.
   :param lpinv: Cached dense pseudoinverse (undirected networks, ``alpha = 0``), or ``None``.
   :param weight: Name of the edge attribute used as edge weight, or ``None`` for unit weights.
   :param alpha: Teleportation probability.
   :return: Float64 ``n`` by ``n`` tensor, rows (origins) and columns (targets) ordered by internal
      node index, or a list of them if ``component`` is ``None``.
   :raises ValueError: If ``alpha = 0`` and some node cannot reach some other.

   Example:

   .. code-block:: python

      import graphoskop as gsk

      net = gsk.load_network("edges.tsv")
      H = gsk.hitting_time(net)
      c, i = net.node_map["alice"]
      c, j = net.node_map["bob"]
      H[i, j], H[j, i]                         # alice to bob, bob to alice (if in component 0)

      net = gsk.load_network("follows.tsv", directed = True)
      H = gsk.hitting_time(net, alpha = 0.15)  # PageRank walk
   """
   net, weight = _walk_view(net, weight)
   if component is None:
      pick = lambda x, c: x[c] if isinstance(x, list) else x
      return [hitting_time(net, c, pick(lpinv, c), weight, alpha) for c in range(len(net.components))]
   data = net.components[component]
   n, (s, t) = data.num_nodes, data.edge_index
   w = _weights(net, component, weight).double()
   d = torch.zeros(n, dtype = torch.float64, device = w.device).index_add_(0, s, w)
   if not net.directed and alpha == 0:
      if lpinv is None:   # in float64, for accuracy
         S, g, null, _, _ = _operator(net, component, weight, "out", 0.25, 0.15, torch.float64)
         lpinv = _pinv_null(_dense(S, g), null)
      Lp = lpinv.double()
      u = Lp @ d
      vol = d.sum()
      H = (vol * Lp).neg_().add_(u[:, None]).sub_(u[None, :]).add_(vol * Lp.diagonal()[None, :])
      return H.fill_diagonal_(0)
   P = torch.zeros((n, n), dtype = torch.float64, device = w.device)
   P.index_put_((s, t), (1 - alpha) * w / d[s], accumulate = True)
   P += ((alpha + (1 - alpha) * (d == 0)) / n)[:, None]   # teleportation, dangling nodes
   if alpha == 0:
      if connected_components(sp.csr_matrix((P > 0).cpu().numpy()), directed = True, connection = "strong")[0] > 1:
         raise ValueError("some nodes cannot reach some others, so some hitting times are infinite: use alpha > 0, or restrict to a strongly connected component (to_strongly_connected)")
   I = torch.eye(n, dtype = torch.float64, device = w.device)
   pi = torch.linalg.solve((I - P + 1).T, torch.ones(n, dtype = torch.float64, device = w.device))   # pi^T (I - P + 1 1^T) = 1^T
   Z = torch.linalg.inv(I - P + pi[None, :])
   del P, I
   return (Z.diagonal()[None, :] - Z).div_(pi[None, :]).fill_diagonal_(0)


def _vector(net, component, x):
   """
   Node vector of a component, as a tensor on the component's device.

   :param net: Network.
   :param component: Component index.
   :param x: Node attribute (position in ``net.node_attributes`` or name), or a vector
      (:class:`numpy.ndarray` or :class:`torch.Tensor`).
   :return: Vector.
   :raises ValueError: If ``x`` names a qualitative node attribute.
   """
   if isinstance(x, str) and x in net.qualitative_node_attributes:
      raise ValueError(f"node attribute {x!r} is qualitative: only numeric attributes can be used here")
   if isinstance(x, (int, np.integer, str)):
      return net.get_node_attribute(x, component)
   return torch.as_tensor(x, device = net.components[component].edge_index.device)


def _div(a, b):
   """
   Elementwise ``a / b``, with 0 where ``b`` is 0.
   """
   return torch.where(b == 0, 0, a / torch.where(b == 0, 1, b))


def _cg(mv, b, dinv, null, tol, max_iter):
   """
   Jacobi preconditioned conjugate gradient for :math:`L^+ b`, with :math:`L` Hermitian positive
   semidefinite. ``b`` is projected onto the range of :math:`L`, making the system consistent, and
   the solution is projected out of the null space, giving the minimum norm solution.

   :param mv: Product with :math:`L`.
   :param b: Right hand sides, one per column.
   :param dinv: Inverse diagonal of :math:`L`.
   :param null: Null space vector (entries of modulus 1), matrix of them (one per block), or ``None``.
   :param tol: Relative residual tolerance.
   :param max_iter: Maximum number of iterations.
   :return: Solutions, one per column.
   """
   if null is not None and null.dim() == 2:   # several blocks: orthonormal basis of the null space
      Q = null / null.abs().pow(2).sum(0).sqrt()
      proj = lambda y: y - Q @ (Q.mH @ y)
   else:
      proj = (lambda y: y) if null is None else (lambda y: y - null[:, None] * (null.conj() @ y)[None] / len(null))
   r = proj(b.clone())   # (b may share memory with the caller's array)
   stop = tol * r.norm(dim = 0)
   x, z = torch.zeros_like(r), dinv * r
   p, rz = z.clone(), (r.conj() * z).sum(0).real
   for _ in range(max_iter):
      if not (r.norm(dim = 0) > stop).any():   # NaN right hand sides count as done
         return proj(x)
      Ap = mv(p)
      a = _div(rz, (p.conj() * Ap).sum(0).real)
      x += a * p
      r -= a * Ap
      z = dinv * r
      rz, old = (r.conj() * z).sum(0).real, rz
      p = z + _div(rz, old) * p
   warnings.warn("laplacian_solver: conjugate gradient did not converge")
   return proj(x)


def _cgls(mv, mvt, b, tol, max_iter):
   """
   Conjugate gradient on the normal equations (CGLS) for :math:`L^+ b`. Started from zero, the
   iterates stay in the range of :math:`L^T`, so they converge to the minimum norm least squares
   solution.

   :param mv: Product with :math:`L`.
   :param mvt: Product with :math:`L^T`.
   :param b: Right hand sides, one per column.
   :param tol: Relative tolerance on the normal equations residual :math:`L^T r`.
   :param max_iter: Maximum number of iterations.
   :return: Solutions, one per column.
   """
   x, r = torch.zeros_like(b), b.clone()
   s = mvt(r)
   p, gamma = s.clone(), (s * s).sum(0)
   stop = tol * s.norm(dim = 0)
   for _ in range(max_iter):
      if not (s.norm(dim = 0) > stop).any():   # NaN right hand sides count as done
         return x
      Ap = mv(p)
      a = _div(gamma, (Ap * Ap).sum(0))
      x += a * p
      r -= a * Ap
      s = mvt(r)
      gamma, old = (s * s).sum(0), gamma
      p = s + _div(gamma, old) * p
   warnings.warn("laplacian_solver: CGLS did not converge")
   return x


@_higher_order(hypergraph = True, simplicial = True)
def laplacian_solver(net, component = 0, weight = None, kind = None, q = 0.25, alpha = 0.05, tol = 1e-8, max_iter = None, sign = None):
   """
   Solver computing :math:`L^+ b` without forming the pseudoinverse :math:`L^+`.

   The Laplacian is kept sparse (plus a rank two term for the Chung Laplacian), so memory is
   linear in the number of edges and nodes. Positive semidefinite Laplacians (undirected,
   ``"magnetic"``, ``"sign_magnetic"``, ``"opposing"``, ``"chung"``) use Jacobi preconditioned
   conjugate gradient on the range of :math:`L`; ``"out"`` and ``"repelling"`` use CGLS, which
   converges to the minimum norm least squares solution.
   Both give :math:`L^+ b`. Computations run in double precision on the device of the component.

   The returned function ``solve(b)`` accepts:

   * a vector of length ``n`` or an ``n`` by ``k`` matrix (one right hand side per column), as a
     :class:`numpy.ndarray` (the result is a :class:`numpy.ndarray`) or a :class:`torch.Tensor`;
   * a numeric node attribute, by position in ``net.node_attributes`` or by name (the result is
     a :class:`torch.Tensor`). Missing values must be filled beforehand, as they propagate as NaN.

   :param net: A :class:`~graphoskop.Network`.
   :param component: Index of the component (0 is the largest), or ``None`` for all components.
   :param weight: Name of the edge attribute used as edge weight, or ``None`` for unit weights.
   :param kind: Laplacian kind: for directed networks ``"chung"`` (the default without signs),
      ``"magnetic"`` (the default with signs), ``"sign_magnetic"`` or ``"out"``; for undirected
      signed networks ``"opposing"`` (the default) or ``"repelling"`` (see the module description).
      ``None`` picks the default.
   :param q: Charge of the magnetic Laplacian.
   :param alpha: Teleportation probability of the Chung Laplacian.
   :param tol: Relative residual tolerance.
   :param max_iter: Maximum number of iterations, ``10 * n`` if ``None``.
   :param sign: Edge attribute (name or position) holding the sign of every edge, for a signed
      Laplacian, or ``None``.
   :return: The function ``solve``, or a list of them if ``component`` is ``None``. Its attribute
      ``solve.transpose`` computes :math:`(L^+)^T b` in the same way.

   Example:

   .. code-block:: python

      import numpy as np
      import graphoskop as gsk

      net = gsk.load_network("edges.tsv", "nodes.tsv")
      solve = gsk.laplacian_solver(net, weight = "weight")
      x = solve("age")                                          # node attribute by name
      x = solve(0)                                              # node attribute by position
      x = solve(np.random.rand(net.components[0].num_nodes))
   """
   if sign is None and _incidence(net, weight):   # large hyperedges: products with the incidence matrix (see set_hypergraph_route)
      if component is None:
         return [laplacian_solver(net, c, weight, kind, q, alpha, tol, max_iter) for c in range(len(net.components))]
      from .higher_order import _incidence_operator
      n, mv, d, _, _ = _incidence_operator(net, component, weight)   # d: the diagonal of L
      dtype, At, psd = torch.float64, None, True
      null = torch.ones(n, dtype = dtype, device = d.device)
   else:
      net, weight = _signed_view(net, weight, sign)
      if component is None:
         return [laplacian_solver(net, c, weight, kind, q, alpha, tol, max_iter, sign) for c in range(len(net.components))]
      n = net.components[component].num_nodes
      S, g, null, psd, _ = _operator(net, component, weight, kind, q, alpha, torch.float64, sign)
      dtype = S.dtype
      with _quiet_sparse():
         A = S.to_sparse_csr()
         At = None if psd else S.t().coalesce().to_sparse_csr()
      if g is None:
         mv = lambda x: A @ x
      else:
         mv = lambda x: A @ x - (g[:, None] * x.sum(0) + (g @ x)[None]) / 2
      i = S.indices()
      d = torch.zeros(n, dtype = torch.float64, device = A.device).index_add_(0, i[0][i[0] == i[1]], S.values()[i[0] == i[1]].real)
      if g is not None:
         d -= g
   max_iter = 10 * n if max_iter is None else max_iter
   dinv = torch.where(d > 0, 1 / d, 1).to(dtype)[:, None]

   def solver(transpose):
      def solve(b):
         numpy = isinstance(b, np.ndarray)
         b = _vector(net, component, b)
         vector = b.dim() == 1
         b = b.reshape(n, -1).to(dtype)
         if psd:
            x = _cg(mv, b.conj(), dinv, null, tol, max_iter).conj().resolve_conj() if transpose else _cg(mv, b, dinv, null, tol, max_iter)
         elif transpose:   # (L^+)^T b = (L^T)^+ b: CGLS with the roles of L and L^T swapped
            x = _cgls(lambda y: At @ y, mv, b, tol, max_iter)
         else:
            x = _cgls(mv, lambda y: At @ y, b, tol, max_iter)
         x = x[:, 0] if vector else x
         return x.cpu().numpy() if numpy else x
      return solve

   solve = solver(False)
   solve.transpose = solver(True)
   return solve
