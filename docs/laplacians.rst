Matrices and Laplacians
=======================

.. automodule:: graphoskop.utils

*Atlas:* Chapter 8 (Matrices); the Laplacian, Section 8.4 (Laplacian).

Signed Laplacians (opposing, repelling, magnetic signed and sign-magnetic) are the same functions
with ``sign`` (see the module description above and :doc:`signed`). Other matrices: the signed
adjacency matrix, :func:`~graphoskop.signed_adjacency` (:doc:`signed`);
the boundary matrices and Hodge Laplacians of simplicial complexes,
:func:`~graphoskop.boundary_matrix` and :func:`~graphoskop.hodge_laplacian`
(:ref:`hodge-laplacians`).

.. autofunction:: graphoskop.laplacian

.. autofunction:: graphoskop.laplacian_pinv

.. autofunction:: graphoskop.laplacian_solver
