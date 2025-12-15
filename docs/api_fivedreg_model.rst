fivedreg.model
==============

Neural-network regression model used by the C1 Interpolator backend.

The module wraps a small fully-connected MLP with a scikit-learn-like
interface so that it can be trained directly on NumPy arrays and used for
prediction inside the FastAPI service.

Classes
-------

.. list-table::
   :header-rows: 1

   * - Class
     - Description
   * - :class:`MLPConfig`
     - Configuration dataclass describing the network architecture and
       optimisation hyper-parameters (input size, hidden layer sizes, output
       size, learning rate, number of epochs, batch size, device, weight
       decay, etc.).
   * - :class:`MLPRegressor`
     - Simple fully-connected regression network with a sklearn-like
       interface. Implements :meth:`MLPRegressor.fit` to train the model on
       a dataset and :meth:`MLPRegressor.predict` to return predictions as a
       NumPy array.

Detailed API
------------

.. automodule:: fivedreg.model
   :members:
   :undoc-members:
   :show-inheritance:
   :noindex:
