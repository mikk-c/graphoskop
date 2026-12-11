Signed networks
===============

.. automodule:: graphoskop.signed
   :no-members:

*Atlas:* signed networks as two-layer networks, Section 7.2 (Multilayer Graphs); structural balance
and social status, Section 24.1 (Signed Networks).

.. autodata:: graphoskop.SIGN
   :annotation: = "sign"

Building a signed network
-------------------------

.. code-block:: python

   import graphoskop as gsk

   # (i) two layers of a multilayer network
   # relations.tsv:   source   target   layer
   #                  alice    bob      ally
   #                  bob      carol    enemy
   net = gsk.load_network("relations.tsv", multilayer = True)
   signed = gsk.signed_network(net, positive = "ally", negative = "enemy")

   # (ii) thresholding an edge attribute of an ordinary network
   net = gsk.load_network("ratings.tsv")                  # column "score"
   signed = gsk.signed_network(net, weight = "score", threshold = 3)   # score >= 3 positive

   signed.get_edge_attribute("sign")                       # +1 / -1, one entry per stored edge

The result is an ordinary network, so every other function works on it; the sign is one more edge
attribute, kept when saving and loading. Laplacians, their pseudoinverses, effective resistances
and Laplacian solvers take the signs into account with ``sign = "sign"``: opposing and repelling
signed Laplacians of undirected networks, magnetic signed and sign-magnetic Laplacians of directed
ones (see :doc:`laplacians`). So do the node vector functions built on them: generalized Euclidean
distances, network correlation, variance and entropy (see :doc:`node_vector_analysis`):

.. code-block:: python

   L = gsk.laplacian(signed, sign = "sign")                    # opposing: singular iff balanced
   R = gsk.effective_resistance(signed, sign = "sign")         # signed resistance distance
   d = gsk.generalized_euclidean(signed, "x", "y", sign = "sign")

.. autofunction:: graphoskop.signed_adjacency

.. autofunction:: graphoskop.signed_network

Structural balance and signed triangles
---------------------------------------

*Atlas:* Section 24.1 (Signed Networks).

.. code-block:: python

   gsk.structural_balance(signed)        # Tr(A^3) / Tr(|A|^3), a float
   gsk.structural_balance(signed, beta = 0.5)   # Tr(exp(beta A)) / Tr(exp(beta |A|)), all closed walks
   gsk.signed_triangle_counts(signed)    # count of each type, expected under shuffled signs, ratio, z

.. autofunction:: graphoskop.signed_triangle_counts

.. autofunction:: graphoskop.structural_balance

Signed clustering coefficient
-----------------------------

*Atlas:* the clustering coefficient, Section 12.2 (Clustering Coefficient).

The local clustering coefficient of Costantini and Perugini (2014) counts the triangles around a
node with their sign: positive triangles raise it, negative ones lower it, from -1 to 1. Three
variants generalize the Watts-Strogatz coefficient (signs only), the one of Onnela et al. (signed
cube roots of normalized weights) and the one of Zhang and Horvath (signed weights over absolute
ones), for undirected networks such as signed correlation networks.

.. code-block:: python

   c = gsk.signed_clustering(signed)                                  # signs only
   gsk.signed_clustering(signed, kind = "onnela", weight = "correlation")
   gsk.signed_clustering(signed, ["a", "b"], kind = "zhang", weight = "correlation")

.. autofunction:: graphoskop.signed_clustering

.. autodata:: graphoskop.SIGNED_CLUSTERING
