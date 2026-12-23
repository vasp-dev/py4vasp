Calculation
===========

.. autoclass:: py4vasp.Calculation
   :members: from_path, from_file, from_archive, path, selections, is_available

Available quantities
--------------------

.. jinja::
    .. autosummary::
        :nosignatures:
    {% for autosummary in calculation.AUTOSUMMARIES %}
        {{ autosummary[1] }}
    {% endfor %}