"""
Exponential random graph models (ERGMs): the probability of a network :math:`y` is
:math:`P_\\theta(y) = e^{\\theta^T g(y)} / \\kappa(\\theta)`, where :math:`g(y)` is a vector of
network statistics (number of edges, of triangles, of edges between nodes with the same value of
an attribute, ...) and :math:`\\theta` their coefficients: a positive coefficient makes networks
with more of that statistic more likely, all else equal. Equivalently, the log-odds of a tie,
given the rest of the network, is :math:`\\theta^T \\delta_{ij}(y)`, where
:math:`\\delta_{ij}(y)` is the change in the statistics when the tie is added (Robins, Pattison,
Kalish and Lusher, 2007).

Models are written as in R's ``ergm`` package (Hunter, Handcock, Butts, Goodreau and Morris,
2008), with the same terms, statistics and coefficient names, so that results can be compared:

.. code-block:: python

   fit = gsk.ergm(net, "edges + nodematch('city') + nodecov('age') + gwesp(0.5, fixed = TRUE)")

Node attributes enter through terms such as ``nodecov`` (numeric), ``nodefactor`` (one dummy
variable per category of a qualitative attribute, the first category being the baseline),
``nodematch`` (homophily) and ``nodemix`` (mixing between categories); dyadic covariates, such as
the weights of another network, through ``edgecov``. See :func:`ergm` for the list of terms.

Count ERGMs (Krivitsky, 2012) model a count edge attribute instead, such as the number of
interactions of every pair of nodes: :math:`P_\\theta(y) = h(y) e^{\\theta^T g(y)} / \\kappa(\\theta)`, with
:math:`y` the counts of all the dyads and :math:`h` a reference measure (Poisson, geometric or
binomial), as in R's ``ergm.count``:

.. code-block:: python

   fit = gsk.ergm(net, "sum + nonzero + nodematch('city') + CMP", response = "calls", reference = "Poisson")

Markov chain Monte Carlo on networks is sequential (every step depends on the network left by the
previous one), so it does not benefit from a GPU: change statistics and the sampler are compiled
with Numba and run on the CPU, a few chains in parallel threads, on the dense adjacency matrix.
Models are meant for networks of up to a few thousand nodes, as ERGMs usually are. The first fit
of a session compiles the kernels (cached on disk afterwards). Multilayer and bipartite networks
are not supported yet.
"""

import ast
import math
import re
import warnings

import numba
import numpy as np
import pandas as pd
import torch
from numba import njit, prange

from ._policy import _higher_order
from .network import _memberships


# ------------------------------------------------------------------------------------------------
# Network data
# ------------------------------------------------------------------------------------------------


class _Data:
   """
   A network as a dense 0/1 adjacency matrix, with its node attributes and dyadic covariates; for
   count ERGMs, also the dense matrix of the counts.

   :param net: Network, neither multilayer nor bipartite.
   :param covariates: Dictionary of dyadic covariates for ``edgecov``, or ``None``.
   :param response: Edge attribute of the counts (count ERGMs), or ``None``.
   :raises ValueError: If ``net`` is multilayer or bipartite, or the counts are not non-negative
      integers.
   :raises KeyError: If there is no edge attribute ``response``.
   """

   def __init__(self, net, covariates, response = None):
      if net.layer_labels is not None or net.bipartite_labels is not None:
         raise ValueError("ERGMs of multilayer or bipartite networks are not supported")
      self.net, self.covariates = net, covariates or {}
      self.directed = net.directed
      self.ids = np.concatenate(net.node_ids)
      self.n = n = len(self.ids)
      S, T, W = [], [], []
      if response is not None and response not in net.edge_attributes:
         raise KeyError(f"no numeric edge attribute {response!r} for the counts")
      for c in range(len(net.components)):
         ei, ea = net._input_edges(c)
         S.append(ei[0].cpu().numpy() + int(net.node_offsets[c]))
         T.append(ei[1].cpu().numpy() + int(net.node_offsets[c]))
         if response is not None:
            W.append(ea[:, net.edge_attributes.index(response)].double().cpu().numpy())
      S, T = np.concatenate(S), np.concatenate(T)
      keep = S != T   # self loops are not part of the model; parallel edges count once (counts: are summed)
      self.response, self.Y = response, None
      if response is not None:
         w = np.concatenate(W)[keep]
         if not (np.isfinite(w).all() and (w >= 0).all() and (w == np.round(w)).all()):
            raise ValueError(f"the counts {response!r} must be non-negative integers")
         self.Y = np.zeros((n, n), dtype = np.int64)
         np.add.at(self.Y, (S[keep], T[keep]), w.astype(np.int64))
         if not self.directed:
            self.Y = self.Y + self.Y.T
         self.A = (self.Y > 0).astype(np.uint8)
      else:
         self.A = np.zeros((n, n), dtype = np.uint8)
         self.A[S[keep], T[keep]] = 1
         if not self.directed:
            self.A |= self.A.T
      self.dyads = n * (n - 1) // (1 if self.directed else 2)

   def attribute(self, name):
      """
      Node attribute over all the nodes, in network wide order.

      :param name: Attribute name.
      :return: float64 :class:`numpy.ndarray` (numeric) or object array (qualitative).
      :raises KeyError: If there is no such attribute.
      :raises ValueError: If some node has several values.
      """
      if name in self.net.qualitative_node_attributes:
         v = _memberships(np.concatenate([np.asarray(x, dtype = object) for x in self.net.get_node_attribute(name, None)]))
         if any(isinstance(x, tuple) for x in v):
            raise ValueError(f"some nodes have several {name!r} values: ERGM terms need one value per node")
         return v
      if name in self.net.node_attributes:
         return torch.cat(self.net.get_node_attribute(name, None)).double().cpu().numpy()
      raise KeyError(f"no node attribute {name!r}")

   def categories(self, name):
      """
      Categories of a node attribute: the code of every node (-1 if missing) and the sorted
      levels (in order of appearance if they cannot be sorted).

      :param name: Attribute name.
      :return: ``(codes, levels)``: int64 array and list.
      """
      v = pd.Series(self.attribute(name), dtype = object)
      try:
         code, levels = pd.factorize(v, sort = True)
      except TypeError:
         code, levels = pd.factorize(v)
      return code.astype(np.int64), [x.item() if isinstance(x, np.generic) else x for x in levels]

   def dyad_matrix(self, name, attribute):
      """
      Dense ``n`` by ``n`` matrix of a dyadic covariate (see ``edgecov`` in :func:`ergm`).

      :param name: Key of the covariate in ``covariates``.
      :param attribute: Edge attribute, for a covariate given as a network, or ``None``.
      :return: float64 :class:`numpy.ndarray`.
      :raises KeyError: If there is no such covariate.
      :raises ValueError: If it has the wrong shape.
      """
      if name not in self.covariates:
         raise KeyError(f"no dyadic covariate {name!r}: give it in covariates = {{{name!r}: ...}}")
      x = self.covariates[name]
      if hasattr(x, "components"):   # another network on the same nodes
         rows = []
         for c in range(len(x.components)):
            ei, ea = x._input_edges(c)
            ids = x.node_ids[c]
            w = ea[:, x.edge_attributes.index(attribute)].double().cpu().numpy() if attribute else np.ones(ei.shape[1])
            rows.append(pd.DataFrame({"s": ids[ei[0].cpu().numpy()], "t": ids[ei[1].cpu().numpy()], "w": w}))
         x, symmetric = pd.concat(rows), not x.directed
      elif isinstance(x, pd.DataFrame):
         x, symmetric = x.iloc[:, :3].set_axis(["s", "t", "w"], axis = 1), False
      else:
         M = np.asarray(x.cpu().numpy() if torch.is_tensor(x) else x, dtype = np.float64)
         if M.shape != (self.n, self.n):
            raise ValueError(f"dyadic covariate {name!r} must be {self.n} by {self.n} (network wide node order), got shape {M.shape}")
         return M
      where = {v: i for i, v in enumerate(self.ids.tolist())}
      i, j = x["s"].map(where).to_numpy(), x["t"].map(where).to_numpy()
      ok = ~(pd.isna(i) | pd.isna(j))
      W = np.zeros((self.n, self.n))
      np.add.at(W, (i[ok].astype(np.int64), j[ok].astype(np.int64)), x["w"].to_numpy(np.float64)[ok])
      if symmetric or not self.directed:
         W = W + W.T - np.diag(np.diag(W))
      return W


# ------------------------------------------------------------------------------------------------
# Terms: specifications for the compiled change statistics
# ------------------------------------------------------------------------------------------------

# kinds of terms, as understood by _delta; the last ones are terms of count ERGMs only (_vdelta)
(EDGES, NODECOV, NODEFACTOR, NODEMATCH, NODEMIX, ABSDIFF, EDGECOV, MUTUAL, ASYMMETRIC, TRIANGLE,
 TTRIPLE, CTRIPLE, KSTAR, ISTAR, OSTAR, DEGREE, IDEGREE, ODEGREE, CONCURRENT, ISOLATES, GWDEGREE,
 ESP, DSP, GWESP, GWDSP, VSUM, INTERVAL, CMP, VMUTUAL) = range(29)
# forms of terms in count ERGMs: binary statistic of the nonzero dyads, sum over dyads of the count
# times the binary change statistic, or a statistic of the counts themselves (count terms)
NONZERO, SUM, COUNT = range(3)


class _Spec:
   """
   A model term for the compiled kernels: its kind, statistic names, integer and float
   parameters, a node vector, node categories or a dyad matrix, and its statistics on the empty
   graph.
   """

   def __init__(self, kind, names, ints = (), floats = (), vec = None, cat = None, mat = None, empty = None, independent = False, sp = False, form = NONZERO):
      self.kind, self.names, self.form = kind, names, form
      self.ints, self.floats = np.asarray(ints, dtype = np.int64), np.asarray(floats, dtype = np.float64)
      self.vec, self.cat, self.mat = vec, cat, mat
      self.empty = np.zeros(len(names)) if empty is None else np.asarray(empty, dtype = np.float64)
      self.independent, self.sp = independent, sp


def _num(x):
   """Level as text, as R prints it (8 rather than 8.0)."""
   return f"{x:g}" if isinstance(x, float) else str(x)


def _levels(levels, given, default):
   """
   Selected levels, as in R's ``ergm``: ``None`` for ``default``; ``True`` for all; a negative
   integer ``-k`` to drop the ``k``-th; a list of level values (or of negative integers to drop).

   :return: Positions of the selected levels.
   """
   x = default if given is None else given
   all_ = list(range(len(levels)))
   if x is True:
      return all_
   if isinstance(x, int) and not isinstance(x, bool):
      x = [x]
   x = list(x)
   if all(isinstance(v, int) and not isinstance(v, bool) and v < 0 for v in x):
      drop = {-v - 1 for v in x}
      return [p for p in all_ if p not in drop]
   pos = {v: p for p, v in enumerate(levels)}
   missing = [v for v in x if v not in pos]
   if missing:
      raise ValueError(f"levels not in the attribute: {missing}")
   return [pos[v] for v in x]


def _many(x):
   return list(x) if isinstance(x, (list, tuple)) else [x]


def _undirected_only(d, term):
   if d.directed:
      raise ValueError(f"{term} is for undirected networks (see the directed terms of ergm)")


def _directed_only(d, term):
   if not d.directed:
      raise ValueError(f"{term} is for directed networks")


def _decay(term, decay, fixed):
   if fixed is False:
      warnings.warn(f"{term}: the decay is fixed at {decay} (curved terms, which estimate it, are not supported); in R write fixed = TRUE for the same model")
   return float(decay)


def _gw_tables(d, alpha):
   """Lookup tables over counts ``0 .. n``: :math:`r^k` and :math:`e^\\alpha (1 - r^k)`, :math:`r = 1 - e^{-\\alpha}`."""
   r = (1 - math.exp(-alpha)) ** np.arange(d.n + 1)
   return np.concatenate([r, math.exp(alpha) * (1 - r)])


def _edges(d):
   return _Spec(EDGES, ["edges"], independent = True)


def _nodecov(d, attr, mode = 0):
   x = np.asarray(d.attribute(attr), dtype = np.float64)
   return _Spec(NODECOV, [f"node{['', 'i', 'o'][mode]}cov.{attr}"], [mode], vec = x, independent = True)


def _nodefactor(d, attr, mode = 0, levels = None, base = None):
   code, lev = d.categories(attr)
   keep = _levels(lev, levels if base is None else -base, -1)
   return _Spec(NODEFACTOR, [f"node{['', 'i', 'o'][mode]}factor.{attr}.{_num(lev[p])}" for p in keep], [mode] + keep, cat = code, independent = True)


def _nodematch(d, attr, diff = False, keep = None, levels = None):
   code, lev = d.categories(attr)
   sel = _levels(lev, levels if keep is None else [lev[k - 1] for k in keep], True)
   names = [f"nodematch.{attr}.{_num(lev[p])}" for p in sel] if diff else [f"nodematch.{attr}"]
   return _Spec(NODEMATCH, names, [int(bool(diff))] + sel, cat = code, independent = True)


def _nodemix(d, attr, levels = None, levels2 = None):
   code, lev = d.categories(attr)
   rows = _levels(lev, levels, True)
   if d.directed:   # ordered pairs, sender level first, column by column
      pairs = [(a, b) for b in rows for a in rows]
   else:   # unordered pairs, column by column of the upper triangle
      pairs = [(a, b) for q, b in enumerate(rows) for a in rows[:q + 1]]
   if isinstance(levels2, list) and levels2 and isinstance(levels2[0], (list, tuple)):   # pairs of level values
      pos = {v: p for p, v in enumerate(lev)}
      pairs = [(pos[a], pos[b]) for a, b in levels2]
   else:
      pairs = [pairs[p] for p in _levels(pairs, levels2, -1)]
   if not d.directed:
      pairs = [tuple(sorted(p)) for p in pairs]
   L = len(lev)
   table = np.full(L * L, -1, dtype = np.int64)   # statistic of every pair of codes
   for s, (a, b) in enumerate(pairs):
      table[a * L + b] = s
   return _Spec(NODEMIX, [f"mix.{attr}.{_num(lev[a])}.{_num(lev[b])}" for a, b in pairs], [L] + table.tolist(), cat = code, independent = True)


def _absdiff(d, attr, pow = 1):
   x = np.asarray(d.attribute(attr), dtype = np.float64)
   name = f"absdiff.{attr}" if pow == 1 else f"absdiff{_num(float(pow))}.{attr}"
   return _Spec(ABSDIFF, [name], floats = [pow], vec = x, independent = True)


def _edgecov(d, x, attrname = None):
   return _Spec(EDGECOV, [f"edgecov.{x}" if attrname is None else f"edgecov.{attrname}"], mat = d.dyad_matrix(x, attrname), independent = True)


def _mutual(d):
   _directed_only(d, "mutual")
   return _Spec(MUTUAL, ["mutual"])


def _asymmetric(d):
   _directed_only(d, "asymmetric")
   return _Spec(ASYMMETRIC, ["asymmetric"])


def _triangle(d):
   return _Spec(TRIANGLE, ["triangle"])


def _ttriple(d):
   _directed_only(d, "ttriple")
   return _Spec(TTRIPLE, ["ttriple"])


def _ctriple(d):
   _directed_only(d, "ctriple")
   return _Spec(CTRIPLE, ["ctriple"])


def _kstar(d, k, attr = None):
   _undirected_only(d, "kstar")
   if attr is not None:
      raise ValueError("kstar with attr is not supported")
   return _Spec(KSTAR, [f"kstar{k}" for k in _many(k)], _many(k))


def _star(d, k, kind):
   _directed_only(d, f"{kind}star")
   return _Spec(ISTAR if kind == "i" else OSTAR, [f"{kind}star{k}" for k in _many(k)], _many(k))


def _degree(d, dd, kind = ""):
   ds = _many(dd)
   (_undirected_only if kind == "" else _directed_only)(d, f"{kind}degree")
   return _Spec({"": DEGREE, "i": IDEGREE, "o": ODEGREE}[kind], [f"{kind}degree{v}" for v in ds], ds, empty = [d.n if v == 0 else 0 for v in ds])


def _concurrent(d):
   _undirected_only(d, "concurrent")
   return _Spec(CONCURRENT, ["concurrent"])


def _isolates(d):
   return _Spec(ISOLATES, ["isolates"], empty = [d.n])


def _gwdegree(d, decay, fixed = None, cutoff = None, kind = ""):
   alpha = _decay(f"gw{kind}degree", decay, fixed)
   (_undirected_only if kind == "" else _directed_only)(d, f"gw{kind}degree")
   return _Spec(GWDEGREE, [f"gw{kind}deg.fixed.{_num(alpha)}"], [{"": 0, "i": 1, "o": 2}[kind]], _gw_tables(d, alpha))


def _sp_check(type):
   if type not in (None, "OTP"):
      raise ValueError("only OTP shared partners are supported")


def _gwesp(d, decay, fixed = None, cutoff = None, type = None):
   _sp_check(type)
   alpha = _decay("gwesp", decay, fixed)
   return _Spec(GWESP, [f"gwesp.fixed.{_num(alpha)}"], floats = _gw_tables(d, alpha), sp = True)


def _gwdsp(d, decay, fixed = None, cutoff = None, type = None):
   _sp_check(type)
   alpha = _decay("gwdsp", decay, fixed)
   return _Spec(GWDSP, [f"gwdsp.fixed.{_num(alpha)}"], floats = _gw_tables(d, alpha), sp = True)


def _esp(d, dd, type = None):
   _sp_check(type)
   return _Spec(ESP, [f"esp{v}" for v in _many(dd)], _many(dd), sp = True)


def _dsp(d, dd, type = None):
   _sp_check(type)
   ds = _many(dd)
   return _Spec(DSP, [f"dsp{v}" for v in ds], ds, empty = [d.dyads if v == 0 else 0 for v in ds], sp = True)


def _sum(d, pow = 1):
   if pow <= 0:
      raise ValueError("sum: pow must be positive")
   return _Spec(VSUM, ["sum" if pow == 1 else f"sum{_num(float(pow))}"], floats = [pow], independent = True, form = COUNT)


def _nonzero(d):
   return _Spec(EDGES, ["nonzero"], independent = True)


def _interval(d, name, lo, hi):
   """Number of dyads with a count in ``[lo, hi]``."""
   return _Spec(INTERVAL, [name], floats = [lo, hi], empty = [d.dyads * (lo <= 0 <= hi)], independent = True, form = COUNT)


def _cmp(d):
   return _Spec(CMP, ["CMP"], independent = True, form = COUNT)


def _vmutual(d, form = "min"):
   _directed_only(d, "mutual")
   forms = ["min", "nabsdiff", "geometric"]
   if form not in forms:
      raise ValueError(f"mutual: form must be one of {forms}, got {form!r}")
   return _Spec(VMUTUAL, [f"mutual.{form}"], [forms.index(form)], form = COUNT)


#: Terms of count ERGMs only (and ``mutual``, whose count version differs from the binary one).
_COUNT_TERMS = {
   "sum": _sum, "nonzero": _nonzero, "CMP": _cmp, "mutual": _vmutual,
   "atleast": lambda d, threshold = 0: _interval(d, f"atleast.{_num(threshold)}", threshold, math.inf),
   "atmost": lambda d, threshold = 0: _interval(d, f"atmost.{_num(threshold)}", -math.inf, threshold),
   "greaterthan": lambda d, threshold = 0: _interval(d, f"greaterthan.{_num(threshold)}", math.floor(threshold) + 1, math.inf),
   "smallerthan": lambda d, threshold = 0: _interval(d, f"smallerthan.{_num(threshold)}", -math.inf, math.ceil(threshold) - 1),
   "equalto": lambda d, value = 0, tolerance = 0: _interval(d, f"equalto.{_num(value)}.pm.{_num(tolerance)}", value - tolerance, value + tolerance),
}
#: Dyad independent terms with a ``form`` in count ERGMs: ``"sum"`` (default) or ``"nonzero"``.
_FORM_TERMS = {"nodecov", "nodemain", "nodeicov", "nodeocov", "nodefactor", "nodeifactor", "nodeofactor", "nodematch", "nodemix", "absdiff", "edgecov"}


def _formed(name, form):
   """Statistic name with its form, as R writes it: ``nodematch.sum.city``."""
   head, _, rest = name.partition(".")
   return f"{head}.{form}.{rest}" if rest else f"{head}.{form}"


_TERMS = {
   "edges": _edges, "nodecov": _nodecov, "nodemain": _nodecov, "nodefactor": _nodefactor,
   "nodematch": _nodematch, "nodemix": _nodemix, "absdiff": _absdiff, "edgecov": _edgecov,
   "nodeicov": lambda d, attr: _nodecov(d, attr, 1), "nodeocov": lambda d, attr: _nodecov(d, attr, 2),
   "nodeifactor": lambda d, attr, **k: _nodefactor(d, attr, 1, **k), "nodeofactor": lambda d, attr, **k: _nodefactor(d, attr, 2, **k),
   "mutual": _mutual, "asymmetric": _asymmetric, "triangle": _triangle, "triangles": _triangle,
   "ttriple": _ttriple, "ctriple": _ctriple, "kstar": _kstar,
   "istar": lambda d, k: _star(d, k, "i"), "ostar": lambda d, k: _star(d, k, "o"),
   "degree": _degree, "idegree": lambda d, dd: _degree(d, dd, "i"), "odegree": lambda d, dd: _degree(d, dd, "o"),
   "concurrent": _concurrent, "isolates": _isolates,
   "gwdegree": _gwdegree, "gwidegree": lambda d, decay, **k: _gwdegree(d, decay, kind = "i", **k), "gwodegree": lambda d, decay, **k: _gwdegree(d, decay, kind = "o", **k),
   "gwesp": _gwesp, "gwdsp": _gwdsp, "esp": _esp, "dsp": _dsp,
}


def _arguments(text):
   """
   Arguments of a term, written as in R: numbers, strings, ``TRUE`` / ``FALSE``, ``c(...)`` vectors
   and ``a:b`` ranges, positional or ``name = value``.

   :param text: Text between the parentheses.
   :return: ``(args, kwargs)``.
   :raises ValueError: If an argument is not a constant.
   """
   text = re.sub(r"\bTRUE\b|\bT\b", "True", re.sub(r"\bFALSE\b|\bF\b", "False", text))
   text = re.sub(r"(-?\d+)\s*:\s*(-?\d+)", lambda m: "[" + ", ".join(map(str, range(int(m.group(1)), int(m.group(2)) + 1))) + "]", text)
   call = ast.parse(f"f({text})", mode = "eval").body

   def value(node):
      if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "c":
         return [value(a) for a in node.args]
      if isinstance(node, ast.Name) and node.id == "NULL":
         return None
      try:
         return ast.literal_eval(node)
      except ValueError:
         raise ValueError(f"term arguments must be constants, got {ast.unparse(node)!r}") from None

   return [value(a) for a in call.args], {k.arg: value(k.value) for k in call.keywords}


def _parse(formula):
   """
   Terms of a model formula, as in R: ``"edges + nodematch('city', diff = TRUE) + gwesp(0.5)"``,
   with or without a left hand side ``net ~``.

   :return: List of ``(name, args, kwargs)``.
   :raises ValueError: If the formula is malformed.
   """
   if "~" in formula:
      formula = formula.split("~", 1)[1]
   parts, depth, quote, start = [], 0, None, 0
   for p, ch in enumerate(formula + "+"):
      if quote:
         quote = None if ch == quote else quote
      elif ch in "'\"":
         quote = ch
      elif ch == "(":
         depth += 1
      elif ch == ")":
         depth -= 1
      elif ch == "+" and depth == 0:
         parts.append(formula[start:p].strip())
         start = p + 1
   out = []
   for t in parts:
      m = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_.]*)\s*(?:\((.*)\))?", t, re.S)
      if not m:
         raise ValueError(f"cannot read the term {t!r}")
      args, kwargs = _arguments(m.group(2)) if m.group(2) is not None and m.group(2).strip() else ([], {})
      out.append((m.group(1), args, kwargs))
   if not out:
      raise ValueError("the formula has no terms")
   return out


class _Model:
   """
   The terms of a formula on a network, packed into flat arrays for the compiled kernels.

   :param d: :class:`_Data`.
   :param formula: Model formula.
   :raises ValueError: For unknown terms or arguments, or terms that do not apply.
   """

   def __init__(self, d, formula):
      self.d, specs = d, []
      self.valued = valued = d.Y is not None
      for name, args, kwargs in _parse(formula):
         try:
            if valued and name in _COUNT_TERMS:
               specs.append(_COUNT_TERMS[name](d, *args, **kwargs))
               continue
            if name not in _TERMS:
               if name in _COUNT_TERMS:
                  raise ValueError(f"{name} is a term of count ERGMs: give the edge attribute of the counts, response = ...")
               raise ValueError(f"unknown ERGM term {name!r}; available: {', '.join(sorted(set(_TERMS) | (set(_COUNT_TERMS) if valued else set())))}")
            form = kwargs.pop("form", None)
            if form is not None and not (valued and name in _FORM_TERMS):
               raise ValueError(f"{name}: form is for {', '.join(sorted(_FORM_TERMS))} in count ERGMs")
            spec = _TERMS[name](d, *args, **kwargs)
         except TypeError as e:
            raise ValueError(f"{name}: {e}") from None
         if valued and name in _FORM_TERMS:   # binary statistic times the count, or of the nonzero dyads
            form = "sum" if form is None else form
            if form not in ("sum", "nonzero"):
               raise ValueError(f"{name}: form must be 'sum' or 'nonzero', got {form!r}")
            spec.form, spec.names = (SUM if form == "sum" else NONZERO), [_formed(x, form) for x in spec.names]
            if spec.form == SUM:
               spec.empty = np.zeros(len(spec.names))
         specs.append(spec)
      self.form = np.array([s.form for s in specs], dtype = np.int64)
      self.names = [x for s in specs for x in s.names]
      if len(set(self.names)) < len(self.names):
         raise ValueError(f"repeated statistics: {self.names}")
      self.independent = all(s.independent for s in specs)
      self.col_independent = np.array([s.independent for s in specs for _ in s.names], dtype = bool)
      self.sp = any(s.sp for s in specs)
      self.empty = np.concatenate([s.empty for s in specs])
      cum = lambda sizes: np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
      n = d.n
      vecs = [s.vec for s in specs if s.vec is not None] or [np.zeros(n)]
      cats = [s.cat for s in specs if s.cat is not None] or [np.zeros(n, dtype = np.int64)]
      mats = [s.mat for s in specs if s.mat is not None] or [np.zeros((1, 1))]
      index = lambda field: np.cumsum([getattr(s, field) is not None for s in specs]) - 1
      self.packed = (np.array([s.kind for s in specs], dtype = np.int64), cum([len(s.names) for s in specs]),
                     np.concatenate([s.ints for s in specs] + [np.zeros(0, np.int64)]), cum([len(s.ints) for s in specs]),
                     np.concatenate([s.floats for s in specs] + [np.zeros(0)]), cum([len(s.floats) for s in specs]),
                     index("vec").astype(np.int64), np.stack(vecs), index("cat").astype(np.int64), np.stack(cats),
                     index("mat").astype(np.int64), np.stack(mats))

   def state(self, A):
      """
      Two-path counts (if needed) and degrees of a graph, as kept by the kernels.

      :return: ``(SP, out-degrees, in-degrees)``.
      """
      SP = (A.astype(np.int32) @ A.astype(np.int32)) if self.sp else np.zeros((1, 1), dtype = np.int32)
      return SP, A.sum(1).astype(np.int64), A.sum(0).astype(np.int64)

   def stat(self, A):
      """
      Statistics of a graph: their values on the empty graph plus the change statistics of adding
      its ties one by one.

      :param A: 0/1 ``n`` by ``n`` adjacency matrix (symmetric if undirected).
      :return: float64 array.
      """
      i, j = np.nonzero(np.triu(A, 1) if not self.d.directed else A)
      return _statistics(*self.packed, self.d.directed, self.sp, self.d.n, self.empty, i.astype(np.int64), j.astype(np.int64))

   def vstat(self, Y):
      """
      Statistics of a count ERGM: their values on the empty network plus the change statistics of
      setting the counts one by one.

      :param Y: ``n`` by ``n`` matrix of counts (symmetric if undirected).
      :return: float64 array.
      """
      i, j = np.nonzero(np.triu(Y, 1) if not self.d.directed else Y)
      return _vstatistics(*self.packed, self.form, self.d.directed, self.sp, self.d.n, self.empty, i.astype(np.int64), j.astype(np.int64), Y[i, j].astype(np.int64))


# ------------------------------------------------------------------------------------------------
# Compiled kernels
# ------------------------------------------------------------------------------------------------


@njit(cache = True, nogil = True)
def _choose(x, k):
   """Binomial coefficient of a non-negative integer ``x``."""
   out = 1.
   for t in range(k):
      out *= max(x - t, 0) / (t + 1)
   return out


@njit(cache = True, nogil = True)
def _delta(K, off, ip, ipo, fp, fpo, vi, V, ci, C, mi, M, directed, A, SP, dout, din, i, j, out):
   """
   Change statistics of adding the tie ``i -> j`` (``i < j`` if undirected) to the graph without
   it, written to ``out``. ``A`` is the current 0/1 adjacency matrix (the tie may be there),
   ``SP = A @ A`` its two-path counts (for shared partner terms), ``dout`` and ``din`` its degrees.
   """
   n = A.shape[0]
   a = A[i, j]
   for t in range(K.shape[0]):
      kind, o = K[t], off[t]
      if kind >= VSUM:   # terms of count ERGMs, see _vdelta
         continue
      q = off[t + 1] - o
      I, F = ip[ipo[t]:ipo[t + 1]], fp[fpo[t]:fpo[t + 1]]
      if kind == EDGES:
         out[o] = 1.
      elif kind == NODECOV:
         x = V[vi[t]]
         out[o] = x[i] + x[j] if I[0] == 0 else (x[j] if I[0] == 1 else x[i])
      elif kind == NODEFACTOR:
         c = C[ci[t]]
         for s in range(q):
            lev = I[1 + s]
            if I[0] == 0:
               out[o + s] = (c[i] == lev) + (c[j] == lev)
            elif I[0] == 1:
               out[o + s] = c[j] == lev
            else:
               out[o + s] = c[i] == lev
      elif kind == NODEMATCH:
         c = C[ci[t]]
         same = c[i] == c[j] and c[i] >= 0
         if I[0] == 1:
            for s in range(q):
               out[o + s] = same and c[i] == I[1 + s]
         else:
            ok = False
            for s in range(1, I.shape[0]):
               ok = ok or c[i] == I[s]
            out[o] = same and ok
      elif kind == NODEMIX:
         c = C[ci[t]]
         L = I[0]
         for s in range(q):
            out[o + s] = 0.
         x, y = c[i], c[j]
         if not directed and x > y:
            x, y = y, x
         if x >= 0 and y >= 0 and I[1 + x * L + y] >= 0:
            out[o + I[1 + x * L + y]] = 1.
      elif kind == ABSDIFF:
         x = V[vi[t]]
         out[o] = abs(x[i] - x[j]) ** F[0]
      elif kind == EDGECOV:
         out[o] = M[mi[t]][i, j]
      elif kind == MUTUAL:
         out[o] = A[j, i]
      elif kind == ASYMMETRIC:
         out[o] = 1. - 2. * A[j, i]
      elif kind == TRIANGLE or kind == TTRIPLE or kind == CTRIPLE:
         s = 0.
         for k in range(n):
            if not directed:
               s += A[i, k] * A[j, k]
            else:
               if kind != CTRIPLE:
                  s += A[i, k] * A[k, j] + A[i, k] * A[j, k] + A[k, i] * A[k, j]
               if kind != TTRIPLE:
                  s += A[j, k] * A[k, i]
         out[o] = s
      elif kind == KSTAR:
         for s in range(q):
            out[o + s] = _choose(dout[i] - a, I[s] - 1) + _choose(dout[j] - a, I[s] - 1)
      elif kind == ISTAR:
         for s in range(q):
            out[o + s] = _choose(din[j] - a, I[s] - 1)
      elif kind == OSTAR:
         for s in range(q):
            out[o + s] = _choose(dout[i] - a, I[s] - 1)
      elif kind == DEGREE or kind == IDEGREE or kind == ODEGREE:
         for s in range(q):
            v = I[s]
            if kind == DEGREE:
               x, y = dout[i] - a, dout[j] - a
               out[o + s] = (x + 1 == v) - (x == v) + (y + 1 == v) - (y == v)
            else:
               x = din[j] - a if kind == IDEGREE else dout[i] - a
               out[o + s] = (x + 1 == v) - (x == v)
      elif kind == CONCURRENT:
         out[o] = (dout[i] - a == 1) + (dout[j] - a == 1)
      elif kind == ISOLATES:
         if directed:
            out[o] = -1. * (dout[i] - a + din[i] == 0) - 1. * (dout[j] + din[j] - a == 0)
         else:
            out[o] = -1. * (dout[i] - a == 0) - 1. * (dout[j] - a == 0)
      elif kind == GWDEGREE:
         if I[0] == 0:
            out[o] = F[dout[i] - a] + F[dout[j] - a]
         elif I[0] == 1:
            out[o] = F[din[j] - a]
         else:
            out[o] = F[dout[i] - a]
      else:   # shared partners: edgewise (esp) or dyadwise (dsp), counts or geometrically weighted
         for s in range(q):
            out[o + s] = 0.
         gw = kind == GWESP or kind == GWDSP
         if kind == ESP or kind == GWESP:   # the tie itself
            sp = SP[i, j]
            if gw:
               out[o] += F[n + 1 + sp]
            else:
               for s in range(q):
                  out[o + s] += sp == I[s]
         for k in range(n):
            if k == i or k == j:
               continue
            for side in range(2):
               # ties or dyads gaining the shared partner, and their counts without the tie
               if not directed:
                  if kind == ESP or kind == GWESP:
                     hit = A[i, k] * A[j, k] > 0
                  else:
                     hit = (A[j, k] if side == 0 else A[i, k]) > 0
                  x = (SP[i, k] if side == 0 else SP[j, k]) - a
               else:
                  if kind == ESP or kind == GWESP:
                     hit = (A[i, k] * A[j, k] if side == 0 else A[k, i] * A[k, j]) > 0
                  else:
                     hit = (A[j, k] if side == 0 else A[k, i]) > 0
                  x = (SP[i, k] if side == 0 else SP[k, j]) - a
               if hit:
                  if gw:
                     out[o] += F[x]
                  else:
                     for s in range(q):
                        out[o + s] += (x + 1 == I[s]) - (x == I[s])


@njit(cache = True, nogil = True)
def _apply(A, SP, dout, din, i, j, directed, sp):
   """Toggle the tie ``i -> j`` (both directions if undirected), keeping two-paths and degrees."""
   n = A.shape[0]
   s = 1 - 2 * A[i, j]
   if sp:   # (A + sX)^2 = A^2 + s (A X + X A) + X^2, with A before the toggle
      if directed:
         for c in range(n):
            SP[i, c] += s * A[j, c]
            SP[c, j] += s * A[c, i]
      else:
         a = A[i, j]
         for c in range(n):
            ui, uj = s * A[j, c], s * A[i, c]
            SP[i, c] += ui
            SP[j, c] += uj
            if c != i:
               SP[c, i] += ui
            if c != j:
               SP[c, j] += uj
         SP[i, i] += s * a + 1
         SP[j, j] += s * a + 1
   A[i, j] = 1 - A[i, j]
   dout[i] += s
   if directed:
      din[j] += s
   else:
      A[j, i] = A[i, j]
      dout[j] += s
      din[i] += s
      din[j] += s


@njit(cache = True, nogil = True)
def _vdelta(K, off, ip, ipo, fp, fpo, vi, V, ci, C, mi, M, form, directed, Y, A, SP, dout, din, i, j, a, b, out):
   """
   Change statistics of a count ERGM when the count of the dyad ``i -> j`` (``i < j`` if
   undirected) goes from ``a`` to ``b``, written to ``out``. ``Y`` is the current matrix of
   counts, ``A`` its nonzero dyads, with their two-paths and degrees (see :func:`_delta`).
   """
   nz = (1. if b > 0 else 0.) - (1. if a > 0 else 0.)
   binary = nz != 0.
   for t in range(K.shape[0]):
      binary = binary or form[t] == SUM
   if binary:   # binary change statistics of the dyad, for the nonzero and sum forms
      _delta(K, off, ip, ipo, fp, fpo, vi, V, ci, C, mi, M, directed, A, SP, dout, din, i, j, out)
   for t in range(K.shape[0]):
      kind, o, f = K[t], off[t], form[t]
      q = off[t + 1] - o
      F = fp[fpo[t]:fpo[t + 1]]
      if f == NONZERO:
         for s in range(q):
            out[o + s] = out[o + s] * nz if binary else 0.
      elif f == SUM:
         for s in range(q):
            out[o + s] *= b - a
      elif kind == VSUM:
         out[o] = float(b) ** F[0] - float(a) ** F[0]
      elif kind == INTERVAL:
         out[o] = (1. if F[0] <= b and b <= F[1] else 0.) - (1. if F[0] <= a and a <= F[1] else 0.)
      elif kind == CMP:
         out[o] = math.lgamma(b + 1.) - math.lgamma(a + 1.)
      else:   # VMUTUAL
         y = Y[j, i]
         c = ip[ipo[t]]
         if c == 0:
            out[o] = min(b, y) - min(a, y)
         elif c == 1:
            out[o] = abs(a - y) - abs(b - y)
         else:
            out[o] = (math.sqrt(b) - math.sqrt(a)) * math.sqrt(y)


@njit(cache = True, nogil = True)
def _vapply(Y, A, SP, dout, din, i, j, b, directed, sp):
   """Set the count of the dyad ``i -> j`` (both directions if undirected) to ``b``, keeping the nonzero dyads."""
   if (Y[i, j] > 0) != (b > 0):
      _apply(A, SP, dout, din, i, j, directed, sp)
   Y[i, j] = b
   if not directed:
      Y[j, i] = b


@njit(cache = True, nogil = True)
def _log_reference(y, ref, trials):
   """Log of the reference measure of a count: Poisson :math:`1 / y!`, geometric 1, binomial :math:`\\binom{m}{y}`."""
   if ref == 0:
      return -math.lgamma(y + 1.)
   if ref == 1:
      return 0.
   return math.lgamma(trials + 1.) - math.lgamma(y + 1.) - math.lgamma(trials - y + 1.)


@njit(cache = True, nogil = True)
def _vstatistics(K, off, ip, ipo, fp, fpo, vi, V, ci, C, mi, M, form, directed, sp, n, empty, I, J, W):
   """Statistics of the counts ``W`` of the dyads ``(I, J)``, adding them one by one to the empty network."""
   Y = np.zeros((n, n), dtype = np.int64)
   A = np.zeros((n, n), dtype = np.uint8)
   SP = np.zeros((n, n) if sp else (1, 1), dtype = np.int32)
   dout, din = np.zeros(n, dtype = np.int64), np.zeros(n, dtype = np.int64)
   stats = empty.copy()
   d = np.zeros(stats.shape[0])
   for e in range(I.shape[0]):
      _vdelta(K, off, ip, ipo, fp, fpo, vi, V, ci, C, mi, M, form, directed, Y, A, SP, dout, din, I[e], J[e], 0, W[e], d)
      stats += d
      _vapply(Y, A, SP, dout, din, I[e], J[e], W[e], directed, sp)
   return stats


@njit(cache = True, nogil = True)
def _statistics(K, off, ip, ipo, fp, fpo, vi, V, ci, C, mi, M, directed, sp, n, empty, I, J):
   """Statistics of the graph with ties ``(I, J)``, adding them one by one to the empty graph."""
   A = np.zeros((n, n), dtype = np.uint8)
   SP = np.zeros((n, n) if sp else (1, 1), dtype = np.int32)
   dout, din = np.zeros(n, dtype = np.int64), np.zeros(n, dtype = np.int64)
   stats = empty.copy()
   d = np.zeros(stats.shape[0])
   for e in range(I.shape[0]):
      _delta(K, off, ip, ipo, fp, fpo, vi, V, ci, C, mi, M, directed, A, SP, dout, din, I[e], J[e], d)
      stats += d
      _apply(A, SP, dout, din, I[e], J[e], directed, sp)
   return stats


@njit(cache = True, parallel = True)
def _change_matrix(K, off, ip, ipo, fp, fpo, vi, V, ci, C, mi, M, directed, A, SP, dout, din, I, J, p):
   """Change statistics of all the dyads ``(I, J)`` of a graph, in parallel."""
   X = np.zeros((I.shape[0], p))
   for e in prange(I.shape[0]):
      _delta(K, off, ip, ipo, fp, fpo, vi, V, ci, C, mi, M, directed, A, SP, dout, din, I[e], J[e], X[e])
   return X


@njit(cache = True, nogil = True)
def _random(state):
   """Uniform number in [0, 1) from a xorshift64* generator (one per chain, for reproducibility)."""
   x = state[0]
   x ^= x >> np.uint64(12)
   x ^= x << np.uint64(25)
   x ^= x >> np.uint64(27)
   state[0] = x
   return float((x * np.uint64(2685821657736338717)) >> np.uint64(11)) * (1. / 9007199254740992.)


@njit(cache = True, parallel = True)
def _sample(K, off, ip, ipo, fp, fpo, vi, V, ci, C, mi, M, directed, sp, A, SP, dout, din, edges, pos, count, stats, rng, theta, burnin, interval, size, out):
   """
   Metropolis-Hastings chains with the tie / no tie proposal, one per thread: ``burnin`` steps,
   then ``size`` samples of the statistics every ``interval`` steps, written to ``out``.
   """
   B, n = A.shape[0], A.shape[1]
   D = n * (n - 1) if directed else n * (n - 1) // 2
   p = theta.shape[0]
   for b in prange(B):
      d = np.zeros(p)
      st = rng[b:b + 1]
      recorded = 0
      for step in range(burnin + interval * size):
         E = count[b]
         if E > 0 and _random(st) < 0.5:   # a random tie, proposed for removal
            e = min(int(_random(st) * E), E - 1)
            i, j = edges[b, e, 0], edges[b, e, 1]
         else:   # a random dyad
            i = min(int(_random(st) * n), n - 1)
            j = min(int(_random(st) * (n - 1)), n - 2)
            if j >= i:
               j += 1
            if not directed and i > j:
               i, j = j, i
         adding = A[b, i, j] == 0
         _delta(K, off, ip, ipo, fp, fpo, vi, V, ci, C, mi, M, directed, A[b], SP[b], dout[b], din[b], i, j, d)
         sgn = 1. if adding else -1.
         lr = 0.
         for s in range(p):
            if d[s] != 0.:   # (infinite coefficients: statistics fixed at their extreme)
               lr += sgn * d[s] * theta[s]
         if adding:   # proposal ratio of TNT
            lr += math.log((0.5 / (E + 1) + 0.5 / D) * D / (0.5 if E > 0 else 1.))
         else:
            lr += math.log((0.5 if E > 1 else 1.) / D / (0.5 / E + 0.5 / D))
         if math.log(_random(st) + 1e-300) < lr:
            _apply(A[b], SP[b], dout[b], din[b], i, j, directed, sp)
            for s in range(p):
               stats[b, s] += sgn * d[s]
            if adding:   # tie lists: new ties at the end, removed ones replaced by the last
               edges[b, E, 0], edges[b, E, 1] = i, j
               pos[b, i, j] = E
               count[b] = E + 1
            else:
               at = pos[b, i, j]
               li, lj = edges[b, E - 1, 0], edges[b, E - 1, 1]
               edges[b, at, 0], edges[b, at, 1] = li, lj
               pos[b, li, lj] = at
               pos[b, i, j] = -1
               count[b] = E - 1
         if step + 1 > burnin and (step + 1 - burnin) % interval == 0:
            out[b, recorded] = stats[b]
            recorded += 1


@njit(cache = True, parallel = True)
def _vsample(K, off, ip, ipo, fp, fpo, vi, V, ci, C, mi, M, form, directed, sp, Y, A, SP, dout, din, edges, pos, count, stats, rng, theta, ref, trials, cap, top, burnin, interval, size, out):
   """
   Metropolis-Hastings chains of a count ERGM, one per thread (see :func:`_sample`). A step picks a
   dyad, a nonzero one with probability 1/2 (as the tie / no tie proposal), and proposes a count
   :math:`b = a \\pm k`, :math:`k` uniform in :math:`1 .. w(a)`, :math:`w(a) = \\lfloor \\sqrt a
   \\rfloor + 1`; counts below 0, above ``trials`` (binomial reference) or above ``cap`` are
   rejected. The largest count reached by every chain is kept in ``top``.
   """
   B, n = A.shape[0], A.shape[1]
   D = n * (n - 1) if directed else n * (n - 1) // 2
   p = theta.shape[0]
   for c in prange(B):
      d = np.zeros(p)
      st = rng[c:c + 1]
      recorded = 0
      for step in range(burnin + interval * size):
         E = count[c]
         if E > 0 and _random(st) < 0.5:   # a nonzero dyad
            e = min(int(_random(st) * E), E - 1)
            i, j = edges[c, e, 0], edges[c, e, 1]
         else:   # a random dyad
            i = min(int(_random(st) * n), n - 1)
            j = min(int(_random(st) * (n - 1)), n - 2)
            if j >= i:
               j += 1
            if not directed and i > j:
               i, j = j, i
         a = Y[c, i, j]
         w = int(math.sqrt(a)) + 1
         k = min(int(_random(st) * 2 * w), 2 * w - 1)
         b = a + (k - w if k < w else k - w + 1)
         ok = b >= 0 and b <= cap and (ref != 2 or b <= trials)
         w2 = int(math.sqrt(b)) + 1 if ok else 1
         if ok and abs(b - a) <= w2:   # the reverse move is possible
            _vdelta(K, off, ip, ipo, fp, fpo, vi, V, ci, C, mi, M, form, directed, Y[c], A[c], SP[c], dout[c], din[c], i, j, a, b, d)
            lr = _log_reference(b, ref, trials) - _log_reference(a, ref, trials) + math.log(w / w2)
            for s in range(p):
               if d[s] != 0.:
                  lr += d[s] * theta[s]
            E2 = E + (b > 0) - (a > 0)
            fwd = (0.5 / E if a > 0 else 0.) + (0.5 if E > 0 else 1.) / D
            rev = (0.5 / E2 if b > 0 else 0.) + (0.5 if E2 > 0 else 1.) / D
            lr += math.log(rev / fwd)
            if math.log(_random(st) + 1e-300) < lr:
               for s in range(p):
                  stats[c, s] += d[s]
               if a == 0:   # lists of nonzero dyads: new ones at the end, removed ones replaced by the last
                  edges[c, E, 0], edges[c, E, 1] = i, j
                  pos[c, i, j] = E
                  count[c] = E + 1
               elif b == 0:
                  at = pos[c, i, j]
                  li, lj = edges[c, E - 1, 0], edges[c, E - 1, 1]
                  edges[c, at, 0], edges[c, at, 1] = li, lj
                  pos[c, li, lj] = at
                  pos[c, i, j] = -1
                  count[c] = E - 1
               _vapply(Y[c], A[c], SP[c], dout[c], din[c], i, j, b, directed, sp)
               top[c] = max(top[c], b)
         if step + 1 > burnin and (step + 1 - burnin) % interval == 0:
            out[c, recorded] = stats[c]
            recorded += 1


# ------------------------------------------------------------------------------------------------
# Estimation
# ------------------------------------------------------------------------------------------------


def _dyad_list(d):
   """All the dyads: ``i < j`` if undirected, ``i != j`` if directed."""
   n = d.n
   if d.directed:
      i, j = np.nonzero(~np.eye(n, dtype = bool))
   else:
      i, j = np.triu_indices(n, 1)
   return i.astype(np.int64), j.astype(np.int64)


def _change_rows(model, d):
   """
   Change statistics of all the dyads of the observed network, compressed: the distinct rows of
   change statistics and tie values, with their counts (as R's ``ergm`` does for the MPLE).

   :return: ``(X, y, w)``: float64 arrays.
   """
   I, J = _dyad_list(d)
   SP, dout, din = model.state(d.A)
   X = _change_matrix(*model.packed, d.directed, d.A, SP, dout, din, I, J, len(model.names))
   u, w = np.unique(np.column_stack([X, d.A[I, J]]), axis = 0, return_counts = True)
   return u[:, :-1], u[:, -1], w.astype(np.float64)


def _extremes_binary(X, y, w, candidates):
   """
   Statistics at their smallest or largest attainable value (binary ERGMs): a dyad independent
   statistic whose change statistic is positive on no absent dyad and negative on no present one
   (smallest: the reverse) is at its extreme, its coefficient infinite; the dyads it constrains
   (nonzero change statistic) are left out, and the check repeated on the others.

   :param X: Distinct rows of change statistics, ``y`` their tie values, ``w`` their counts.
   :param candidates: Boolean mask of the statistics to check (dyad independent ones).
   :return: ``(fixed, keep)``: dictionary statistic -> -1 (smallest) or 1 (largest), and the
      boolean mask of the rows left.
   """
   fixed, keep = {}, w > 0
   while True:
      found = False
      for k in np.nonzero(candidates)[0]:
         x = X[keep, k]
         if k in fixed or not x.any():
            continue
         t = y[keep] == 1
         lo = not ((x > 0) & t).any() and not ((x < 0) & ~t).any()
         hi = not ((x < 0) & t).any() and not ((x > 0) & ~t).any()
         if lo or hi:
            fixed[k] = -1 if lo else 1
            keep &= X[:, k] == 0
            found = True
      if not found:
         return fixed, keep


def _recession(A):
   """
   Direction of recession of an exponential family likelihood, if any: :math:`\\delta \\neq 0` with
   :math:`\\delta^T a \\geq 0` for every row :math:`a` of ``A`` (observed minus alternative change
   statistics of a dyad), at least one strictly. The likelihood then grows without bound along
   :math:`\\delta` and the maximum (pseudo-)likelihood estimate does not exist (separation; Geyer,
   2009). Found by linear programming (maximize :math:`\\sum_a \\delta^T a`, :math:`\\delta \\in
   [-1, 1]^p`), on columns scaled to unit maximum.

   :return: :math:`\\delta` (zeros for negligible entries), or ``None``.
   """
   from scipy.optimize import linprog
   if A.shape[0] == 0 or A.shape[1] == 0:
      return None
   scale = np.abs(A).max(0)
   scale[scale == 0] = 1.
   B = A / scale
   res = linprog(-B.sum(0), A_ub = -B, b_ub = np.zeros(len(B)), bounds = (-1, 1), method = "highs")
   if res.status != 0 or -res.fun < 1e-7 * len(B):
      return None
   delta = res.x / scale
   delta[np.abs(res.x) < 1e-6] = 0.
   return delta if delta.any() else None


def _logistic(X, y, w, ridge = 0., iterations = 100):
   """
   Weighted logistic regression without intercept, by Newton's method (iteratively reweighted
   least squares), with an optional ridge penalty :math:`\\lambda \\|\\theta\\|^2 / 2`.

   :return: ``(coefficients, covariance, log-likelihood, information)``.
   """
   theta = np.zeros(X.shape[1])
   eye = np.eye(X.shape[1])
   for _ in range(iterations):
      p = np.exp(-np.logaddexp(0, -(X @ theta)))   # 1 / (1 + e^{-x}), without overflow
      H = (X * (w * p * (1 - p))[:, None]).T @ X + ridge * eye
      step = np.linalg.lstsq(H, X.T @ (w * (y - p)) - ridge * theta, rcond = None)[0]
      theta = theta + step
      if np.abs(step).max() < 1e-10:
         break
   eta = X @ theta
   p = np.exp(-np.logaddexp(0, -eta))
   H = (X * (w * p * (1 - p))[:, None]).T @ X
   ll = float((w * (y * eta - np.logaddexp(0, eta))).sum())
   return theta, np.linalg.pinv(H, hermitian = True) if H.size else H, ll, H


#: Largest count the samplers of count ERGMs propose (a model reaching it is not normalizable).
_COUNT_CAP = 10 ** 6


def _reference(text):
   """
   Reference measure of a count ERGM, written as in R: ``"Poisson"``, ``"Geometric"`` or
   ``"Binomial(m)"`` (case ignored, ``~`` optional).

   :return: ``(code, trials)``: 0 Poisson, 1 geometric, 2 binomial with ``trials`` trials.
   :raises ValueError: For other references.
   """
   t = text.replace("~", "").replace(" ", "").lower()
   if t in ("poisson", "geometric"):
      return (0 if t == "poisson" else 1), 0
   m = re.fullmatch(r"binomial\((\d+)\)", t)
   if not m or int(m.group(1)) < 1:
      raise ValueError(f"reference must be 'Poisson', 'Geometric' or 'Binomial(m)', got {text!r}")
   return 2, int(m.group(1))


def _column_values(model, v, y):
   """
   Functions of the count :math:`v` of a dyad behind each statistic of a count ERGM (see
   :class:`_CountRows`): :math:`1(v > 0)` (nonzero form), :math:`v` (sum form), or the change of a
   count term from count 0 to :math:`v`, the reverse count being ``y`` (``mutual``).

   :param model: :class:`_Model`.
   :param v: Counts, int64 array.
   :param y: Count of the reverse dyad.
   :return: ``len(v)`` by statistics float64 array.
   """
   K, off, ip, ipo, fp, fpo = model.packed[:6]
   v = v.astype(np.float64)
   F = np.zeros((len(v), off[-1]))
   for t in range(len(K)):
      o, q, f, kind, P = off[t], off[t + 1] - off[t], model.form[t], K[t], fp[fpo[t]:fpo[t + 1]]
      if f == NONZERO:
         col = (v > 0).astype(np.float64)
      elif f == SUM:
         col = v
      elif kind == VSUM:
         col = v ** P[0]
      elif kind == INTERVAL:
         col = ((P[0] <= v) & (v <= P[1])).astype(np.float64) - float(P[0] <= 0 <= P[1])
      elif kind == CMP:
         col = np.array([math.lgamma(x + 1) for x in v])
      else:   # mutual: min, nabsdiff, geometric
         col = [np.minimum(v, y), y - np.abs(v - y), np.sqrt(v * y)][ip[ipo[t]]]
      F[:, o:o + q] = np.asarray(col)[:, None]
   return F


class _CountRows:
   """
   The dyads of a count ERGM for its likelihood (dyad independent models) or pseudo-likelihood:
   given the rest of the network, the count :math:`y_{ij}` of a dyad has the distribution
   :math:`P(y_{ij} = v) \\propto h(v) e^{\\theta^T \\Delta_{ij}(v)}`, :math:`\\Delta_{ij}(v)` the change in
   the statistics when the count goes from 0 to :math:`v` and :math:`h` the reference measure.
   Every statistic is :math:`\\Delta_{ijk}(v) = x_{ijk} f_k(v)`, with :math:`x_{ijk}` the binary change
   statistic of the dyad (1 for count terms) and :math:`f_k` a function of :math:`v` (see
   :func:`_column_values`), so dyads are grouped by distinct rows :math:`x_{ij}` (and reverse count,
   for ``mutual``), and the counts summed over :math:`v = 0 .. V`: :math:`V` is the number of trials
   of the binomial reference, otherwise large enough that the distributions have no mass left
   beyond it (doubled as needed).

   :param model: :class:`_Model` of a count ERGM.
   :param d: :class:`_Data`.
   :param reference: ``(code, trials)``, see :func:`_reference`.
   """

   def __init__(self, model, d, reference):
      self.model, (self.ref, self.trials) = model, reference
      I, J = _dyad_list(d)
      SP, dout, din = model.state(d.A)
      X = _change_matrix(*model.packed, d.directed, d.A, SP, dout, din, I, J, len(model.names))
      count = np.repeat(model.form == COUNT, np.diff(model.packed[1]))
      X[:, count] = 1.
      mutual = (model.packed[0] == VMUTUAL).any()
      yji = d.Y[J, I] if mutual else np.zeros(len(I), dtype = np.int64)
      u, inv = np.unique(np.column_stack([X, yji]), axis = 0, return_inverse = True)
      self.X, self.yji = u[:, :-1], u[:, -1].astype(np.int64)
      pairs, self.weight = np.unique(np.column_stack([inv.ravel(), d.Y[I, J]]), axis = 0, return_counts = True)
      self.row, self.value = pairs[:, 0], pairs[:, 1]
      top = int(self.value.max()) if len(self.value) else 0
      K, fp, fpo = model.packed[0], model.packed[4], model.packed[5]
      bounds = [abs(b) for t in np.nonzero(K == INTERVAL)[0] for b in fp[fpo[t]:fpo[t + 1]] if np.isfinite(b)]
      self.V = self.trials if self.ref == 2 else max(2 * top, top + 20, int(max(bounds, default = 0)) + 2)
      self.groups = [np.nonzero(self.yji == y)[0] for y in np.unique(self.yji)]
      self.fixed = {}   # statistics at their extreme: -1 smallest, 1 largest attainable value

   def _allowed(self, rows, F):
      """
      Counts each dyad of ``rows`` can still take: those keeping every statistic of ``self.fixed``
      at its extreme (all of them if none), ``F`` the functions of the counts of all statistics.
      """
      ok = np.ones((len(rows), F.shape[0]), dtype = bool)
      for k, sign in self.fixed.items():
         D = self.X[rows, k][:, None] * F[None, :, k]
         ext = np.where(ok, D, np.inf).min(1) if sign < 0 else np.where(ok, D, -np.inf).max(1)
         ok &= D == ext[:, None]
      return ok

   def extremes(self, candidates):
      """
      Find the statistics at their smallest or largest attainable value (see :func:`ergm`) among
      ``candidates`` (boolean mask: dyad independent statistics), repeating the check on the dyads
      the ones found leave free, and keep them in ``self.fixed``.

      :return: ``self.fixed``.
      """
      v = np.arange(self.V + 1)
      local = np.empty(len(self.X), dtype = np.int64)
      while True:
         found = False
         for k in np.nonzero(candidates)[0]:
            if k in self.fixed:
               continue
            lo = hi = True
            varying = False
            for rows in self.groups:
               F = _column_values(self.model, v, self.yji[rows[0]])
               ok = self._allowed(rows, F)
               D = self.X[rows, k][:, None] * F[None, :, k]
               mn, mx = np.where(ok, D, np.inf).min(1), np.where(ok, D, -np.inf).max(1)
               local[rows] = np.arange(len(rows))
               pairs = np.isin(self.row, rows)
               r, obs = local[self.row[pairs]], D[local[self.row[pairs]], self.value[pairs]]
               lo &= bool((obs == mn[r]).all())
               hi &= bool((obs == mx[r]).all())
               varying |= bool((mx > mn).any())
            if varying and (lo or hi):
               self.fixed[k] = -1 if lo else 1
               found = True
         if not found:
            return self.fixed

   def alternatives(self, cols, limit = 2 * 10 ** 7):
      """
      Observed minus alternative statistics of every dyad and every other count it can take, over
      the statistics ``cols`` (rows for :func:`_recession`), or ``None`` beyond ``limit`` numbers.
      """
      v = np.arange(self.V + 1)
      if len(self.row) * len(v) * len(cols) > limit:
         return None
      local, out = np.empty(len(self.X), dtype = np.int64), []
      for rows in self.groups:
         F = _column_values(self.model, v, self.yji[rows[0]])
         ok = self._allowed(rows, F)
         local[rows] = np.arange(len(rows))
         pairs = np.isin(self.row, rows)
         r, obs = self.row[pairs], self.value[pairs]
         Fc = F[:, cols]
         A = self.X[r][:, cols][:, None, :] * (Fc[obs][:, None, :] - Fc[None, :, :])
         out.append(A[ok[local[r]] & (v[None, :] != obs[:, None])])
      return np.concatenate(out)

   def evaluate(self, theta, cols):
      """
      Log-likelihood, gradient and information matrix at ``theta`` (coefficients of the
      statistics ``cols``, the others 0), and the largest probability of the count :math:`V`.
      """
      v = np.arange(self.V + 1)
      logh = np.array([_log_reference(x, self.ref, self.trials) for x in v])
      N = np.zeros((len(self.X), self.V + 1))
      np.add.at(N, (self.row, self.value), self.weight)
      n = N.sum(1)
      p = len(cols)
      ll, grad, H, tail = 0., np.zeros(p), np.zeros((p, p)), 0.
      for rows in self.groups:
         F = _column_values(self.model, v, self.yji[rows[0]])
         ok = self._allowed(rows, F)
         F = F[:, cols]
         X, Ng, ng = self.X[rows][:, cols], N[rows], n[rows]
         eta = (X * theta) @ F.T + logh
         masked = np.where(ok, eta, -np.inf)   # counts excluded by statistics at their extreme
         top = masked.max(1, keepdims = True)
         lz = (top + np.log(np.exp(masked - top).sum(1, keepdims = True)))[:, 0]
         P = np.exp(masked - lz[:, None])
         ll += float((Ng * eta).sum() - (ng * lz).sum())
         mean = X * (P @ F)
         grad += (X * (Ng @ F)).sum(0) - (ng[:, None] * mean).sum(0)
         for k in range(self.V + 1):
            Z = X * F[k]
            H += Z.T @ (Z * (ng * P[:, k])[:, None])
         H -= mean.T @ (mean * ng[:, None])
         tail = max(tail, float(P[:, -1].max()))
      return ll, grad, H, tail

   def fit(self, theta = None, ridge = 0., cols = None):
      """
      Maximum (pseudo-)likelihood estimate by Newton's method with backtracking, with an optional
      ridge penalty :math:`\\lambda \\|\\theta\\|^2 / 2`, over the statistics ``cols`` (all by
      default; the others stay 0).

      :return: ``(coefficients, covariance, log-likelihood, information)``, over all statistics.
      """
      p = len(self.model.names)
      cols = np.arange(p) if cols is None else np.asarray(cols)
      t = np.zeros(len(cols)) if theta is None else np.asarray(theta, dtype = np.float64)[cols]
      penalized = lambda x: self.evaluate(x, cols)[0] - ridge * (x @ x) / 2
      while True:
         for _ in range(200):
            ll, g, H, tail = self.evaluate(t, cols)
            step = np.linalg.lstsq(H + ridge * np.eye(len(cols)), g - ridge * t, rcond = None)[0]
            a, base = 1., ll - ridge * (t @ t) / 2
            while penalized(t + a * step) < base - 1e-12 and a > 1e-10:
               a /= 2
            t = t + a * step
            if np.abs(a * step).max() < 1e-10:
               break
         ll, g, H, tail = self.evaluate(t, cols)
         if self.ref == 2 or tail < 1e-12:
            break
         if self.V >= 2 ** 15:
            warnings.warn("the fitted counts do not vanish for large values: the model may not be normalizable (e.g. CMP coefficient at least 1, or a non-negative sum coefficient with the geometric reference)")
            break
         self.V *= 2
      theta, cov, info = np.zeros(p), np.zeros((p, p)), np.zeros((p, p))
      theta[cols], info[np.ix_(cols, cols)] = t, H
      cov[np.ix_(cols, cols)] = np.linalg.pinv(H, hermitian = True)
      return theta, cov, ll, info


class _Chains:
   """
   Parallel Markov chains on networks, each with its adjacency matrix, two-path counts, degrees,
   list of ties and current statistics, all started at the observed network; for count ERGMs, also
   its matrix of counts (ties are then the nonzero dyads).

   :param model: :class:`_Model`.
   :param count: Number of chains.
   :param seed: Seed of the random numbers, or ``None``.
   :param reference: Reference measure of count ERGMs: ``(code, trials)``, see :func:`_reference`.
   """

   def __init__(self, model, count, seed, reference = (0, 0)):
      d = model.d
      self.model, self.d, self.B = model, d, count
      n = d.n
      self.A = np.repeat(d.A[None], count, 0)
      SP, dout, din = model.state(d.A)
      self.SP = np.repeat(SP[None], count, 0)
      self.dout, self.din = np.repeat(dout[None], count, 0), np.repeat(din[None], count, 0)
      i, j = np.nonzero(np.triu(d.A, 1) if not d.directed else d.A)
      m = len(i)
      self.edges = np.zeros((count, d.dyads, 2), dtype = np.int64)
      self.edges[:, :m, 0], self.edges[:, :m, 1] = i, j
      self.pos = np.full((count, n, n), -1, dtype = np.int64)
      self.pos[:, i, j] = np.arange(m)
      self.count = np.full(count, m, dtype = np.int64)
      self.stats = np.repeat((model.vstat(d.Y) if model.valued else model.stat(d.A))[None], count, 0)
      if model.valued:
         self.Y, self.top, self.reference = np.repeat(d.Y[None], count, 0), np.zeros(count, dtype = np.int64), reference
      rs = np.random.default_rng(seed)
      self.rng = rs.integers(1, 2 ** 63, size = count, dtype = np.uint64)

   def sample(self, theta, burnin, interval, size):
      """
      Statistics sampled at ``theta``: after ``burnin`` steps, ``size`` per chain, every
      ``interval`` steps.

      :return: Samples (chain by chain) by statistics, and the chain of every sample.
      """
      out = np.zeros((self.B, size, len(theta)))
      theta = np.asarray(theta, dtype = np.float64)
      if self.model.valued:
         _vsample(*self.model.packed, self.model.form, self.d.directed, self.model.sp, self.Y, self.A, self.SP, self.dout, self.din, self.edges, self.pos,
                  self.count, self.stats, self.rng, theta, *self.reference, _COUNT_CAP, self.top, burnin, interval, size, out)
      else:
         _sample(*self.model.packed, self.d.directed, self.model.sp, self.A, self.SP, self.dout, self.din, self.edges, self.pos,
                 self.count, self.stats, self.rng, theta, burnin, interval, size, out)
      return out.reshape(-1, len(theta)), np.repeat(np.arange(self.B), size)


def _in_hull(S, x):
   """
   Whether a point is in the convex hull of sampled points (a linear feasibility problem).
   """
   from scipy.optimize import linprog
   N = S.shape[0]
   res = linprog(np.zeros(N), A_eq = np.vstack([S.T, np.ones(N)]), b_eq = np.append(x, 1), bounds = (0, None), method = "highs")
   return res.status == 0


def _pinv(C):
   """
   Pseudo-inverse of a covariance matrix, ignoring directions of (numerically) zero variance,
   e.g. statistics that do not vary in the sample.
   """
   w, U = np.linalg.eigh(C)
   keep = w > 1e-9 * max(1., float(np.abs(np.diag(C)).max()))
   return (U[:, keep] / w[keep]) @ U[:, keep].T


def _mcmle_step(S, target):
   """
   Monte Carlo maximum likelihood step (Geyer and Thompson, 1992): with statistics ``S`` sampled
   at ``theta0``, :math:`\\ell(\\theta) - \\ell(\\theta_0) \\approx (\\theta - \\theta_0)^T x -
   \\log \\frac{1}{N} \\sum_t e^{(\\theta - \\theta_0)^T s_t}`, maximized by Newton's method with the
   target statistics ``x``. The step is then halved until the importance weights of the samples at
   the new :math:`\\theta` keep an effective sample size of at least 5% of the sample.

   :param S: Samples by statistics.
   :param target: Target statistics.
   :return: The maximizing :math:`\\theta - \\theta_0`.
   """
   D = S - target
   f = lambda v: np.logaddexp.reduce(D @ v)
   v = np.zeros(S.shape[1])
   for _ in range(100):
      z = D @ v
      w = np.exp(z - z.max())
      w /= w.sum()
      mean = w @ D
      C = (D - mean).T @ ((D - mean) * w[:, None])
      step = -_pinv(C) @ mean
      t = 1.
      while f(v + t * step) > f(v) + 1e-12 and t > 1e-8:   # backtracking
         t /= 2
      v = v + t * step
      if np.abs(t * step).max() < 1e-9:
         break
   for _ in range(30):   # trust region: the approximation needs enough effective samples
      z = (S - S.mean(0)) @ v
      w = np.exp(z - z.max())
      w /= w.sum()
      if 1 / (w ** 2).sum() >= 0.05 * S.shape[0]:
         break
      v = v / 2
   return v


def _covariances(S, unit):
   """
   Covariance of sampled statistics and Monte Carlo covariance of their mean, from the sums of the
   centred samples over independent units (batches of consecutive samples of a chain).

   :return: ``(I, V)``.
   """
   X = S - S.mean(0)
   I = X.T @ X / S.shape[0]
   U = np.zeros((int(unit.max()) + 1, S.shape[1]))
   np.add.at(U, unit, X / S.shape[0])
   return I, U.T @ U


def _mcmle(chain, theta, observed, null, burnin, interval, size, max_iterations, tolerance, free = None):
   """
   Monte Carlo maximum likelihood (see :func:`ergm`): Hummel steps from ``theta`` with the chains
   ``chain`` until the observed statistics are within ``tolerance`` of the sampled ones, then a last
   sample at the estimate.

   :param null: Coefficients the estimate moves halfway back to when the sample cannot move it.
   :param free: Boolean mask of the statistics estimated (default all); the others keep their
      (infinite) coefficients.
   :return: ``(theta, iterations, converged, last sample, information, Monte Carlo covariance)``,
      information and covariance over the free statistics.
   """
   theta = np.asarray(theta, dtype = np.float64).copy()
   free = np.ones(len(theta), dtype = bool) if free is None else free
   observed = observed[free]
   B, p = chain.B, int(free.sum())
   unit = lambda: np.repeat(np.arange(B) * 16, size) + np.tile(np.arange(size) * min(16, size) // size, B)   # batch means: 16 batches per chain
   converged, it, stuck = False, 0, 0
   for it in range(1, max_iterations + 1):
      S, _ = chain.sample(theta, burnin, interval, size)
      S = S[:, free]
      mean = S.mean(0)
      C, M = _covariances(S, unit())
      diff = mean - observed
      Cinv = _pinv(C)
      distance = math.sqrt(max(float(diff @ Cinv @ diff), 0.))   # about the error of theta, in standard errors
      noise = math.sqrt(max(float(np.trace(Cinv @ M)), 0.))   # its Monte Carlo noise at the MLE (batch means: autocorrelated samples)
      gamma = 1.
      if not _in_hull(S, mean + 1.05 * (observed - mean)):   # Hummel stepping
         lo, hi = 0., 1.
         for _ in range(12):
            g = (lo + hi) / 2
            lo, hi = (g, hi) if _in_hull(S, mean + 1.05 * g * (observed - mean)) else (lo, g)
         gamma = lo
      stuck = stuck + 1 if gamma < 0.01 else 0
      if stuck >= 2:   # the sample cannot move the estimate (e.g. frozen chains): halfway back to the null model
         theta[free], stuck = (theta[free] + null[free]) / 2, 0
         continue
      theta[free] = theta[free] + _mcmle_step(S, mean + gamma * (observed - mean))
      if gamma == 1 and distance < max(tolerance, 2 * math.sqrt(p / S.shape[0]), 2 * noise):
         converged = True
         break
   if not converged:
      warnings.warn(f"MCMC MLE did not converge in {max_iterations} iterations: the estimates may be unreliable (raise max_iterations, burnin or samplesize)")
   S, _ = chain.sample(theta, burnin, interval, size)   # final sample, for the standard errors
   I, V = _covariances(S[:, free], unit())
   return theta, it, converged, S, I, V


class ERGMFit:
   """
   A fitted exponential random graph model, as returned by :func:`ergm`.

   :ivar coef: :class:`pandas.Series` of estimated coefficients, by statistic (``-inf`` or ``inf``
      for statistics at their smallest or largest attainable value, see :func:`ergm`).
   :ivar stderr: :class:`pandas.Series` of standard errors (including the Monte Carlo error; NaN for
      infinite coefficients).
   :ivar summary: :class:`pandas.DataFrame` with columns ``Estimate``, ``Std. Error``,
      ``MCMC %`` (share of the variance of the estimate due to the Monte Carlo sample), ``z value``
      and ``Pr(>|z|)``, as R's ``summary()``.
   :ivar observed: :class:`pandas.Series` of the statistics of the network.
   :ivar mple: :class:`pandas.Series` of the maximum pseudo-likelihood estimates.
   :ivar method: ``"MLE"`` (exact, dyad independent models), ``"MCMC MLE"`` or ``"MPLE"``.
   :ivar iterations: Number of Monte Carlo MLE iterations.
   :ivar converged: Whether the Monte Carlo MLE converged.
   :ivar samples: :class:`pandas.DataFrame` of the statistics sampled at the estimate (MCMC MLE),
      or ``None``.
   :ivar loglik: Log-likelihood (dyad independent models; pseudo-likelihood for the MPLE of
      dependent ones), or ``None``.
   :ivar aic: Akaike information criterion, from ``loglik`` and the finite coefficients, or ``None``.
   :ivar bic: Bayesian information criterion, with the number of dyads as sample size, or ``None``.
   :ivar response: Edge attribute of the counts (count ERGMs), or ``None``.
   :ivar reference: Reference measure of a count ERGM, as given, or ``None``.
   """

   def __init__(self, names, coef, cov, mcmc, observed, mple, method, iterations, converged, samples, loglik, dyads):
      from scipy.stats import norm
      self.coef = pd.Series(coef, index = names)
      total = cov + mcmc
      finite = np.isfinite(np.asarray(coef, dtype = np.float64))   # infinite: statistic at its extreme
      se = np.where(finite, np.sqrt(np.maximum(np.diag(total), 0)), np.nan)
      self.stderr = pd.Series(se, index = names)
      z = self.coef / self.stderr
      share = pd.array(np.where(finite, np.round(100 * np.diag(mcmc) / np.maximum(np.diag(total), 1e-300)), 0) if np.nan_to_num(mcmc).any() else np.zeros(len(names)), dtype = "Int64")
      share[~finite] = pd.NA
      self.summary = pd.DataFrame({"Estimate": self.coef, "Std. Error": self.stderr, "MCMC %": share, "z value": z, "Pr(>|z|)": 2 * norm.sf(np.abs(z))})
      self.covariance = pd.DataFrame(total, index = names, columns = names)
      self.observed, self.mple, self.method = observed, mple, method
      self.iterations, self.converged, self.samples, self.loglik = iterations, converged, samples, loglik
      k = int(finite.sum())   # parameters estimated (as R, which fixes the infinite ones as offsets)
      self.aic = None if loglik is None else -2 * loglik + 2 * k
      self.bic = None if loglik is None else -2 * loglik + math.log(dyads) * k

   def _keep(self, net, model, X, y, w, response = None, reference = None):
      """Keep the network, the model and the change statistic rows, for simulation and fit measures."""
      self._net, self._model, self._rows = net, model, (X, y, w)
      self.response, self.reference = response, reference
      return self

   def _draw(self, count, burnin, interval, seed):
      """
      Networks drawn from the model at the estimate: chains in parallel threads, started at the
      observed network, each giving a network after ``burnin`` steps and then every ``interval``
      steps.

      :return: List of ``(i, j, counts)`` arrays of the ties (network wide node positions; counts
         ``None`` if not a count ERGM), and their statistics.
      """
      B = min(count, numba.get_num_threads())
      chain = _Chains(self._model, B, seed, _reference(self.reference) if self.response is not None else (0, 0))
      ties, stats = [], []
      for r in range(math.ceil(count / B)):
         S, _ = chain.sample(self.coef.to_numpy(), burnin if r == 0 else 0, interval, 1)
         for b in range(B):
            e = chain.edges[b, :chain.count[b]]
            ties.append((e[:, 0].copy(), e[:, 1].copy(), chain.Y[b, e[:, 0], e[:, 1]].copy() if self.response is not None else None))
            stats.append(S[b])
      return ties[:count], np.array(stats[:count])

   def simulate(self, count = 1, burnin = 16384, interval = 1024, seed = None):
      """
      Networks drawn from the fitted model, as R's ``simulate()``: Markov chains at the estimated
      coefficients, started at the observed network, give a network after ``burnin`` steps and
      then one every ``interval`` steps (several chains run in parallel threads). Simulated
      networks keep the nodes of the observed one, with their ids and attributes (see
      :doc:`generators`); their edges take the attributes of observed edges, drawn at random. For
      count ERGMs, the edges are the dyads with a nonzero count, and the edge attribute of the
      counts (``response``) has the simulated counts.

      :param count: Number of networks.
      :param burnin: Steps of every chain before its first network.
      :param interval: Steps of every chain between networks.
      :param seed: Seed of the random numbers, or ``None`` for a random seed.
      :return: List of :class:`~graphoskop.Network`.

      Example:

      .. code-block:: python

         fit = gsk.ergm(net, "edges + nodematch('city') + gwesp(0.5, fixed = TRUE)", seed = 1)
         sims = fit.simulate(100, seed = 2)
         [gsk.average_clustering(g) for g in sims]
      """
      from .generators import _randomize
      ties, _ = self._draw(count, burnin, interval, seed)
      out = []
      for k, (i, j, y) in enumerate(ties):
         make = lambda l, nodes, n0, m, loops, gen, i = i, j = j, y = y: (torch.as_tensor(i, device = nodes.device), torch.as_tensor(j, device = nodes.device)) + \
            (() if y is None else ({self.response: torch.as_tensor(y, dtype = torch.float64, device = nodes.device)},))
         out.append(_randomize(self._net, None if seed is None else seed + k, make))
      return out

   def gof(self, count = 100, burnin = 16384, interval = 1024, seed = None):
      """
      Goodness of fit, as R's ``gof()``: distributions of statistics of the observed network
      compared with those of ``count`` networks simulated from the fitted model (see
      :meth:`simulate`): the degree distribution (in- and out-degrees if directed), edgewise shared
      partners (outgoing two-paths if directed), geodesic distances (number of dyads at each
      distance, ``inf`` for unreachable ones) and the statistics of the model. For every value
      the table gives the observed count, the minimum, mean and maximum of the simulated ones and
      the Monte Carlo p-value, :math:`\\min(1, 2 \\min(P(sim \\leq obs), P(sim \\geq obs)))`: small
      values flag features of the network the model does not reproduce. For count ERGMs, the
      degrees, shared partners and distances are those of the dyads with a nonzero count, and
      ``"value"`` adds the number of dyads with each count.

      :param count: Number of simulated networks.
      :param burnin: Steps of every chain before its first network.
      :param interval: Steps of every chain between networks.
      :param seed: Seed of the random numbers, or ``None``.
      :return: Dictionary from ``"model"``, ``"degree"`` (``"idegree"`` and ``"odegree"`` if
         directed), ``"espartners"``, ``"distance"`` (and ``"value"`` for count ERGMs) to
         :class:`pandas.DataFrame` with columns ``obs``, ``min``, ``mean``, ``max`` and
         ``MC p-value``.
      """
      from scipy.sparse.csgraph import shortest_path
      d = self._model.d
      n, directed = d.n, d.directed
      ties, stats = self._draw(count, burnin, interval, seed)

      top = max([int(d.Y.max(initial = 0))] + [int(y.max(initial = 0)) for _, _, y in ties if y is not None]) if d.Y is not None else 0
      dyads = np.triu_indices(n, 1) if not directed else np.nonzero(~np.eye(n, dtype = bool))

      def features(A, Y = None):
         A = (Y > 0).astype(np.uint8) if Y is not None else A
         if directed:
            out = {"idegree": np.bincount(A.sum(0), minlength = n), "odegree": np.bincount(A.sum(1), minlength = n)}
         else:
            out = {"degree": np.bincount(A.sum(1), minlength = n)}
         SP = A.astype(np.int64) @ A.astype(np.int64)
         i, j = np.nonzero(np.triu(A, 1) if not directed else A)
         out["espartners"] = np.bincount(SP[i, j], minlength = n - 1)[:n - 1]
         G = shortest_path(A.astype(float), unweighted = True, directed = directed)
         G = G[np.triu_indices(n, 1)] if not directed else G[~np.eye(n, dtype = bool)]
         G = np.where(np.isinf(G), n, G).astype(np.int64)   # unreachable last
         out["distance"] = np.bincount(G, minlength = n + 1)[1:]
         if Y is not None:
            out["value"] = np.bincount(Y[dyads], minlength = top + 1)
         return out

      obs = features(d.A, d.Y)
      sims = []
      for i, j, y in ties:
         A = np.zeros((n, n), dtype = np.int64)
         A[i, j] = 1 if y is None else y
         if not directed:
            A = A + A.T
         sims.append(features(A.astype(np.uint8), None) if y is None else features(None, A))

      def table(o, S, index, trim = True):
         S = np.asarray(S, dtype = float)
         p = np.minimum(1, 2 * np.minimum((S <= o).mean(0), (S >= o).mean(0)))
         t = pd.DataFrame({"obs": o, "min": S.min(0), "mean": S.mean(0), "max": S.max(0), "MC p-value": p}, index = index)
         seen = np.nonzero((t[["obs", "max"]] > 0).any(axis = 1).to_numpy())[0]
         return t.iloc[:seen.max() + 1 if len(seen) else 1] if trim else t   # up to the last value seen

      out = {"model": table(self.observed.to_numpy(), stats, self.coef.index, trim = False)}
      for key in obs:
         S = [x[key] for x in sims]
         if key == "distance":   # finite distances seen, and the unreachable dyads
            t = table(obs[key], S, list(range(1, n)) + [math.inf], trim = False)
            out[key] = pd.concat([table(obs[key][:-1], [x[:-1] for x in S], list(range(1, n))), t.iloc[[-1]]])
         else:
            out[key] = table(obs[key], S, list(range(len(obs[key]))))
      return out

   def pseudo_r2(self):
      """
      McFadden's pseudo-:math:`R^2` of the model, :math:`1 - \\ell / \\ell_0`, with :math:`\\ell`
      the log pseudo-likelihood of the model (logistic regression of the dyads on their change
      statistics; the log-likelihood for dyad independent models) and :math:`\\ell_0` that of the
      density only model (``edges``), and its decomposition among the statistics other than
      ``edges``:

      * ``pmvd``: proportional marginal variance decomposition (Feldman, 2005), as in R's
        ``relaimpo``: the average over all orders of the statistics of the increase of
        :math:`R^2` when each is added, each order weighted proportionally to
        :math:`\\prod_{i < p} 1 / (R^2 - R^2_{(i)})`, :math:`R^2_{(i)}` that of the first ``i``
        statistics of the order: a statistic that adds nothing given the others gets no share;
      * ``lmg``: the same with equal weights (Lindeman, Merenda and Gold, 1980; relaimpo's default).

      Both add up to the pseudo-:math:`R^2`. They need the model refitted on all :math:`2^p`
      subsets of the ``p`` statistics, computed once over subsets rather than over the :math:`p!`
      orders, so they are given for up to 16 statistics.

      :return: ``(r2, table)``: the pseudo-:math:`R^2` and a :class:`pandas.DataFrame` with columns
         ``pmvd`` and ``lmg``, by statistic.
      :raises ValueError: If there are more than 16 statistics besides ``edges``, or for count
         ERGMs (which have no logistic pseudo-likelihood).

      Example:

      .. code-block:: python

         r2, parts = fit.pseudo_r2()
         parts["pmvd"] / r2                                    # shares of the explained pseudo-likelihood
      """
      X, y, w = self._rows
      if X is None:
         raise ValueError("pseudo_r2 is for binary ERGMs: count ERGMs have no logistic pseudo-likelihood")
      names = list(self.coef.index)
      cols = [k for k, nm in enumerate(names) if nm != "edges"]
      p = len(cols)
      if p > 16:
         raise ValueError(f"the decomposition needs 2^{p} fits: at most 16 statistics besides edges")
      one = np.ones((X.shape[0], 1))
      ll0 = _logistic(one, y, w)[2]
      R = np.zeros(2 ** p)   # pseudo-R2 of every subset of statistics (bit k: statistic cols[k])
      for mask in range(1, 2 ** p):
         sel = [cols[k] for k in range(p) if mask >> k & 1]
         R[mask] = 1 - _logistic(np.column_stack([one, X[:, sel]]), y, w)[2] / ll0
      full = 2 ** p - 1
      out = pd.DataFrame(0., index = [names[c] for c in cols], columns = ["pmvd", "lmg"])
      for col, gap in (("pmvd", lambda U: 1 / max(R[full] - R[U], 1e-12 * max(R[full], 1e-300)) if U != full else 1.), ("lmg", lambda U: 1.)):
         g = np.array([gap(U) for U in range(2 ** p)])
         f = np.zeros(2 ** p)   # weight of the orders of every prefix set
         f[0] = 1.
         for U in range(1, 2 ** p):
            f[U] = g[U] * sum(f[U ^ (1 << k)] for k in range(p) if U >> k & 1)
         b = np.zeros(2 ** p)   # weight of the completions of every prefix set
         b[full] = 1.
         for U in range(full - 1, -1, -1):
            b[U] = sum(g[U | (1 << k)] * b[U | (1 << k)] for k in range(p) if not U >> k & 1)
         for k in range(p):
            total = sum(f[T] * g[T | (1 << k)] * b[T | (1 << k)] * (R[T | (1 << k)] - R[T]) for T in range(2 ** p) if not T >> k & 1)
            out.iloc[k, out.columns.get_loc(col)] = total / b[0]
      return float(R[full]), out

   def __repr__(self):
      kind = "" if self.response is None else f" (counts {self.response!r}, reference {self.reference})"
      text = f"{self.method} results{kind}:\n\n{self.summary.to_string(float_format = lambda x: f'{x:.5g}')}"
      if self.loglik is not None:
         text += f"\n\nlog-likelihood {self.loglik:.4f}, AIC {self.aic:.4f}, BIC {self.bic:.4f}"
      if self.method == "MCMC MLE":
         text += f"\n\n{self.iterations} iterations, " + ("converged" if self.converged else "NOT converged")
      return text


@_higher_order()
def ergm(net, formula, method = "mcmc", covariates = None, samplesize = 1024, burnin = 16384, interval = 1024, max_iterations = 20, tolerance = 0.1, chains = None, seed = None, response = None, reference = "Poisson"):
   """
   Fit an exponential random graph model (ERGM), as R's ``ergm()``, of the ties of a network or,
   with ``response``, of a count edge attribute (count ERGMs, see below).

   The model gives every network :math:`y` the probability
   :math:`P_\\theta(y) = e^{\\theta^T g(y)} / \\kappa(\\theta)`, with :math:`g` the statistics of
   the terms of ``formula`` (see below). Estimation follows R's ``ergm``:

   * the maximum pseudo-likelihood estimate (MPLE; Strauss and Ikeda, 1990): a logistic
     regression of every dyad on its change statistics, computed on the distinct rows of change
     statistics. For dyad independent models (only terms whose change statistics do not depend
     on the rest of the network, such as ``edges``, ``nodecov``, ``nodematch``, ``edgecov``) it is
     the maximum likelihood estimate, with exact standard errors and log-likelihood;
   * otherwise, the Monte Carlo maximum likelihood estimate (MCMC MLE; Geyer and Thompson, 1992),
     starting from the MPLE: networks are sampled at the current coefficients by Markov chain Monte
     Carlo, the log-likelihood ratio is approximated from their statistics and maximized, and the
     step repeats until the observed statistics are well within those sampled. When the observed
     statistics are outside the convex hull of the sample, the step aims at a point between them
     and the sample mean (Hummel, Hunter and Handcock, 2012); steps are also kept short enough for
     the sample to approximate the likelihood (effective sample size of the importance weights at
     least 5%). Standard errors come from the inverse information matrix (covariance of
     statistics sampled at the estimate) plus the Monte Carlo error (from batch means), whose share
     is reported as ``MCMC %``.

   Networks are sampled by Metropolis-Hastings with R's tie / no tie proposal, compiled, with
   ``chains`` chains in parallel threads, each started at the observed network and continued from
   one iteration to the next: in every iteration each chain makes ``burnin`` steps, then
   ``samplesize / chains`` samples, ``interval`` steps apart (R's defaults). Convergence: the
   coefficients are updated until the observed statistics are within ``tolerance`` standard
   deviations of the mean sampled ones (Mahalanobis distance, which is about the distance of the
   estimate from the MLE in standard errors; at least twice its Monte Carlo noise,
   :math:`2 \\sqrt{p / samplesize}` for independent samples, more when consecutive samples are
   correlated, from batch means); a last sample at the estimate gives the standard errors.
   If the sample cannot move the estimate for two iterations, the coefficients go halfway back to a
   density only model. A model that only produces empty or complete networks (degenerate)
   triggers a warning.

   **Infinite estimates.** A dyad independent statistic whose observed value is the smallest
   (largest) it can take, e.g. an ``edgecov`` of a covariate that is positive only on pairs of
   nodes not joined, has a coefficient of ``-inf`` (``inf``), as in R: its standard error,
   :math:`z` and p-value are NaN, and a warning names it. The dyads it constrains keep their
   observed values (in MCMC, moves changing the statistic are rejected), the other coefficients are
   estimated given them, and the check is repeated on the dyads left. ``aic`` and ``bic`` count
   only the finite coefficients. Beyond single statistics, the (pseudo-)likelihood may grow without
   bound along a combination of statistics (separation); this is found exactly, by linear
   programming on the change statistics, and warned about, naming the statistics involved: their
   estimates are then not meaningful (dyad independent models and MPLE), or, for the MCMC MLE, the
   chains start from a ridge penalized MPLE. Large coefficients alone raise no warning: a
   coefficient can be large and finite (e.g. a covariate measured in small units).

   Terms (as in R; ``attr`` is a node attribute name, numeric or qualitative, missing values
   matching nothing):

   * ``edges``: number of ties;
   * ``nodecov(attr)``: sum over ties of the sum of the attribute of the two nodes (numeric);
     directed variants ``nodeicov``, ``nodeocov`` (receiver, sender);
   * ``nodefactor(attr, levels = -1)``: per category, number of tie ends at nodes of that category,
     the first (in sorted order) being the baseline (``levels = TRUE`` for all); directed
     ``nodeifactor``, ``nodeofactor``. This is how qualitative attributes enter as dummy variables;
   * ``nodematch(attr, diff = FALSE, levels = NULL)``: ties between nodes with the same value
     (homophily), one statistic, or one per category with ``diff = TRUE``;
   * ``nodemix(attr, levels2 = -1)``: ties per pair of categories (ordered if directed), the first
     pair being the baseline;
   * ``absdiff(attr, pow = 1)``: sum over ties of :math:`|x_i - x_j|^{pow}`;
   * ``edgecov(x, attrname = NULL)``: sum over ties of a dyadic covariate ``covariates[x]``: an
     ``n`` by ``n`` matrix (network wide node order, ``np.concatenate(net.node_ids)``), a table of
     ``source, target, value`` rows, or another :class:`~graphoskop.Network` on the same nodes (its
     ties, or their edge attribute ``attrname``). Edge attributes of the modelled network itself
     cannot be covariates: they exist only on ties, so they would predict ties perfectly; they are
     covariates when they come from another relation (e.g. a past wave, another layer);
   * ``mutual``, ``asymmetric``: reciprocated and unreciprocated dyads (directed);
   * ``triangle``: triangles (directed: transitive plus cyclic triples), ``ttriple``,
     ``ctriple`` (directed);
   * ``kstar(k)``: k-stars (undirected); ``istar(k)``, ``ostar(k)`` (directed); ``k`` can be a
     vector, e.g. ``kstar(2:3)``;
   * ``degree(d)``, ``idegree(d)``, ``odegree(d)``: nodes with degree ``d``; ``concurrent``: nodes
     with degree at least 2; ``isolates``;
   * ``gwdegree(decay)``, ``gwidegree``, ``gwodegree``: geometrically weighted degree
     distribution, :math:`e^\\alpha \\sum_k (1 - (1 - e^{-\\alpha})^k) D_k`;
   * ``gwesp(decay)``, ``gwdsp(decay)``: geometrically weighted edgewise and dyadwise shared
     partners (directed: outgoing two-paths, R's default ``OTP``); ``esp(d)``, ``dsp(d)``: ties and
     dyads with exactly ``d`` shared partners.

   The decay of geometrically weighted terms is fixed: in R, write ``fixed = TRUE`` for the same
   model (R's default ``fixed = FALSE`` estimates it as a curved ERGM, not supported here). Self
   loops are left out, parallel edges count once, and the network is the union of its components.

   **Count ERGMs** (Krivitsky, 2012; R's ``ergm.count``, with ``response = ...``) model the
   non-negative integer values :math:`y_{ij}` of the edge attribute ``response`` on all the dyads
   (0 for pairs of nodes not joined; parallel edges are summed):
   :math:`P_\\theta(y) = h(y) e^{\\theta^T g(y)} / \\kappa(\\theta)`, with the reference measure
   :math:`h(y) = \\prod_{ij} h(y_{ij})` the distribution of the counts when :math:`\\theta = 0`:
   ``reference = "Poisson"`` (:math:`1 / y_{ij}!`: with ``sum`` alone, independent Poisson
   counts), ``"Geometric"`` (1) or ``"Binomial(m)"`` (:math:`\\binom{m}{y_{ij}}`, counts up to
   ``m``). Terms, with R's names:

   * ``sum(pow = 1)``: sum of the counts (to the power ``pow``), the intercept of most models;
     ``nonzero``: number of dyads with a nonzero count (zero inflation or deflation);
   * ``atleast(threshold = 0)``, ``atmost``, ``greaterthan``, ``smallerthan``,
     ``equalto(value = 0, tolerance = 0)``: number of dyads with such counts;
   * ``CMP``: :math:`\\sum_{ij} \\log y_{ij}!`, which makes a Poisson reference Conway-Maxwell-Poisson:
     a positive coefficient for overdispersion, a negative one for underdispersion;
   * ``mutual(form = "min")`` (directed): :math:`\\sum_{i < j}` of :math:`\\min(y_{ij}, y_{ji})`, of
     :math:`-|y_{ij} - y_{ji}|` (``"nabsdiff"``) or of :math:`\\sqrt{y_{ij} y_{ji}}`
     (``"geometric"``);
   * ``nodecov``, ``nodeicov``, ``nodeocov``, ``nodefactor``, ``nodeifactor``, ``nodeofactor``,
     ``nodematch``, ``nodemix``, ``absdiff``, ``edgecov``, with ``form = "sum"`` (default): the
     binary statistic with every tie counted :math:`y_{ij}` times (e.g. ``nodematch.sum.city``,
     :math:`\\sum_{ij} y_{ij} 1(c_i = c_j)`, a Poisson regression effect), or ``form = "nonzero"``:
     the binary statistic of the dyads with a nonzero count (``nodematch.nonzero.city``);
   * the other terms (``triangle``, ``gwesp``, ``degree``, ...): their binary statistic on the dyads
     with a nonzero count, as R's ``B(~term, form = "nonzero")``.

   Estimation is as for binary ERGMs: given the rest of the network, the count of every dyad has a
   distribution over :math:`0, 1, 2, \\ldots` proportional to :math:`h(v) e^{\\theta^T
   \\Delta_{ij}(v)}`; the (pseudo-)likelihood of these distributions gives the exact MLE of dyad
   independent models, and otherwise the MPLE from which the MCMC MLE starts. Networks are sampled
   by Metropolis-Hastings, choosing a dyad (a nonzero one half of the time, as the tie / no tie
   proposal) and a nearby count. A model whose counts grow without bound (not normalizable, e.g. a
   ``CMP`` coefficient of at least 1) triggers a warning. R's ``transitiveweights`` and
   ``cyclicalweights`` are not supported. R reports the log-likelihood of count ERGMs relative to
   :math:`\\theta = 0` (its null deviance is 0); ``loglik`` here is :math:`\\log P_{\\hat\\theta}(y)`.

   :param net: A :class:`~graphoskop.Network`, neither multilayer nor bipartite.
   :param formula: Model formula, as in R, with or without ``net ~``:
      ``"edges + nodematch('city', diff = TRUE) + gwesp(0.5, fixed = TRUE)"``.
   :param method: ``"mcmc"`` (MCMC MLE, or exact MLE for dyad independent models) or ``"mple"``.
   :param covariates: Dictionary of dyadic covariates for ``edgecov`` terms, or ``None``.
   :param samplesize: Number of networks sampled per iteration.
   :param burnin: Steps of every chain before sampling, in every iteration.
   :param interval: Steps of every chain between samples.
   :param max_iterations: Maximum number of MCMC MLE iterations.
   :param tolerance: Convergence tolerance, in standard deviations of the statistics.
   :param chains: Number of chains, run in parallel threads; ``None`` for the number of Numba
      threads (by default, the number of CPU cores).
   :param seed: Seed of the random numbers, or ``None`` for a random seed.
   :param response: Numeric edge attribute of non-negative integer counts, for a count ERGM, or
      ``None`` for a binary ERGM of the ties.
   :param reference: Reference measure of a count ERGM, as R's ``reference = ~...``:
      ``"Poisson"``, ``"Geometric"`` or ``"Binomial(m)"``.
   :return: :class:`ERGMFit`.
   :raises ValueError: For unknown terms or arguments, terms that do not apply to the network
      (e.g. ``mutual`` on an undirected one), attributes with several values for some node,
      multilayer or bipartite networks, counts that are not non-negative integers (or exceed the
      trials of a binomial reference), or an unknown reference.
   :raises KeyError: For missing node attributes, dyadic covariates or ``response``.

   Example:

   .. code-block:: python

      import graphoskop as gsk

      net = gsk.load_network("edges.tsv", "nodes.tsv")                    # node attributes age, city
      fit = gsk.ergm(net, "edges + nodecov('age') + nodematch('city')")    # dyad independent: exact MLE
      fit.summary
      fit = gsk.ergm(net, "edges + nodematch('city') + gwesp(0.5, fixed = TRUE)", seed = 1)
      fit.coef["gwesp.fixed.0.5"], fit.stderr["gwesp.fixed.0.5"]

      trade = gsk.load_network("trade.tsv")                                # another relation, same nodes
      fit = gsk.ergm(net, "edges + edgecov('trade', 'weight')", covariates = {"trade": trade})

      calls = gsk.load_network("calls.tsv", "nodes.tsv", directed = True)  # edge attribute calls: counts
      fit = gsk.ergm(calls, "sum + nonzero + nodematch('city') + CMP", response = "calls")   # exact MLE
      fit = gsk.ergm(calls, "sum + nonzero + mutual('min') + gwesp(0.5, fixed = TRUE)", response = "calls", seed = 1)
   """
   if method not in ("mcmc", "mple"):
      raise ValueError(f"method must be 'mcmc' or 'mple', got {method!r}")
   ref = _reference(reference) if response is not None else (0, 0)
   d = _Data(net, covariates, response)
   if ref[0] == 2 and d.Y.max(initial = 0) > ref[1]:
      raise ValueError(f"counts up to {d.Y.max()} exceed the {ref[1]} trials of the binomial reference")
   model = _Model(d, formula)
   names, p = model.names, len(model.names)
   if model.valued:
      observed = model.vstat(d.Y)
      rows = _CountRows(model, d, ref)
      fixed = rows.extremes(model.col_independent)
      free = np.array([k not in fixed for k in range(p)])
      theta, cov, ll, H = rows.fit(cols = np.nonzero(free)[0])
      X = y = w = None
      A = rows.alternatives(np.nonzero(free)[0])
   else:
      observed = model.stat(d.A)
      X, y, w = _change_rows(model, d)
      fixed, kept = _extremes_binary(X, y, w, model.col_independent)
      free = np.array([k not in fixed for k in range(p)])
      Xf, yf, wf = X[kept][:, free], y[kept], w[kept]
      tf, cf, ll, Hf = _logistic(Xf, yf, wf)
      theta, cov, H = np.zeros(p), np.zeros((p, p)), np.zeros((p, p))
      theta[free], cov[np.ix_(free, free)], H[np.ix_(free, free)] = tf, cf, Hf
      A = (2 * yf - 1)[:, None] * Xf
   for side, sign in (("smallest", -1), ("largest", 1)):
      at = [names[k] for k, s_ in fixed.items() if s_ == sign]
      if at:
         warnings.warn(f"observed statistics at their {side} attainable values: {', '.join(at)}; their coefficients are {'-' if sign < 0 else '+'}Inf (no standard error), the others estimated given them")
   for k, sign in fixed.items():   # infinite coefficients, undefined variances
      theta[k] = sign * np.inf
      cov[k, :] = cov[:, k] = np.nan
   mple = pd.Series(theta, index = names)
   delta = _recession(A) if A is not None else None   # the (pseudo-)likelihood grows without bound
   if delta is None and np.linalg.matrix_rank(H[np.ix_(free, free)], hermitian = True) < free.sum():   # (separation also makes it singular)
      warnings.warn("some statistics are linearly dependent (e.g. nodefactor with nodemix of the same attribute): their coefficients are not identifiable")
   if delta is not None:
      involved = ", ".join(n for n, x in zip(np.array(names)[free], delta) if x != 0)
      warnings.warn(f"the {'MLE' if model.independent else 'MPLE'} does not exist: the observed statistics are at the boundary of the attainable ones along a combination of {involved} (separation): " +
                    ("these estimates and their standard errors are not meaningful" if model.independent or method == "mple" else "the MCMC MLE starts from a ridge penalized MPLE"))
   obs = pd.Series(observed, index = names)
   keep = lambda fit: fit._keep(net, model, X, y, w, response, reference if response is not None else None)
   if method == "mple" or model.independent:
      return keep(ERGMFit(names, theta, cov, np.zeros((p, p)), obs, mple, "MLE" if model.independent else "MPLE", 0, True, None, ll, d.dyads))

   # Monte Carlo maximum likelihood, of the coefficients not fixed at infinity
   B = chains or numba.get_num_threads()
   size = math.ceil(samplesize / B)
   chain = _Chains(model, B, seed, ref)
   if delta is not None:   # start from a ridge penalized MPLE, which is finite
      if model.valued:
         cols = np.nonzero(free)[0]
         scale = float(np.diag(rows.evaluate(np.zeros(len(cols)), cols)[2]).mean())
         theta[free] = rows.fit(ridge = 1e-2 * scale, cols = cols)[0][free]
      else:
         scale = float(((Xf ** 2) * wf[:, None]).sum(0).mean()) / 4   # typical curvature of the log-likelihood
         theta[free] = _logistic(Xf, yf, wf, 1e-2 * scale)[0]
   null = np.where(free, 0., theta)
   if model.valued:   # null model: the dyad independent terms alone
      ind = model.col_independent & free
      if ind.any():
         null[ind] = rows.fit(cols = np.nonzero(ind)[0])[0][ind]
   elif "edges" in names and free[names.index("edges")]:   # density only
      m = observed[names.index("edges")]
      null[names.index("edges")] = math.log(max(m, 0.5) / max(d.dyads - m, 0.5))
   theta, it, converged, S, I, V = _mcmle(chain, theta, observed, null, burnin, interval, size, max_iterations, tolerance, free)
   if model.valued and chain.top.max() >= _COUNT_CAP:
      warnings.warn(f"the sampled counts reached {_COUNT_CAP}: the model looks degenerate (not normalizable)")
   elif ((chain.count == 0) | ((chain.count == d.dyads) & (not model.valued))).mean() > 0.5:
      warnings.warn("the model looks degenerate: most sampled networks are empty" + ("" if model.valued else " or complete"))
   cov, mcmc = np.full((p, p), np.nan), np.full((p, p), np.nan)
   Iinv = _pinv(I)
   cov[np.ix_(free, free)], mcmc[np.ix_(free, free)] = Iinv, Iinv @ V @ Iinv
   return keep(ERGMFit(names, theta, cov, mcmc, obs, mple, "MCMC MLE", it, converged, pd.DataFrame(S, columns = names), None, d.dyads))


@_higher_order()
def ergm_statistics(net, formula, covariates = None, response = None):
   """
   Network statistics of an ERGM formula: the values of the statistics :math:`g(y)` of the
   network, as R's ``summary(net ~ ...)`` (``summary(net ~ ..., response = ...)`` for count
   ERGMs).

   :param net: A :class:`~graphoskop.Network`, neither multilayer nor bipartite.
   :param formula: Model formula (see :func:`ergm`).
   :param covariates: Dyadic covariates for ``edgecov`` terms (see :func:`ergm`).
   :param response: Edge attribute of the counts, for the statistics of a count ERGM (see
      :func:`ergm`), or ``None``.
   :return: :class:`pandas.Series` of statistics, by name.
   :raises ValueError: See :func:`ergm`.

   Example:

   .. code-block:: python

      import graphoskop as gsk

      net = gsk.load_network("edges.tsv", "nodes.tsv")
      gsk.ergm_statistics(net, "edges + triangle + nodematch('city')")
      gsk.ergm_statistics(net, "sum + nonzero + nodematch('city')", response = "weight")
   """
   d = _Data(net, covariates, response)
   model = _Model(d, formula)
   return pd.Series(model.vstat(d.Y) if model.valued else model.stat(d.A), index = model.names)
