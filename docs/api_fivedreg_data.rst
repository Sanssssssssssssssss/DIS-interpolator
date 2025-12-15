fivedreg.data
=============

Data loading and preprocessing utilities for the 5D regression coursework.

This module provides helpers to read the coursework dataset from disk, check
its structure and split it into train/validation/test sets with standardised
features.

Functions and classes
---------------------

.. list-table::
   :header-rows: 1

   * - Name
     - Description
   * - :func:`load_dataset`
     - Load a dataset from a ``.pkl`` or ``.npz`` file and return the feature
       matrix ``X`` and target vector ``y`` as NumPy arrays.
   * - :func:`split_and_standardize`
     - Split ``X`` and ``y`` into train, validation and test sets and apply
       feature standardisation based on the training split.
   * - :class:`DataSplits`
     - Container object holding the three splits and the fitted
       :class:`sklearn.preprocessing.StandardScaler` used for feature scaling.

Detailed API
------------

.. automodule:: fivedreg.data
   :members:
   :undoc-members:
   :show-inheritance:
   :noindex:
