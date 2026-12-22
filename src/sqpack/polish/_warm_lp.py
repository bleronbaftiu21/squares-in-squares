"""HiGHS simplex basis reuse for successive SLP linearizations."""

from __future__ import annotations

import numpy as np


def warm_solver():
    try:
        from highspy import (
            Highs,
            HighsBasis,
            HighsBasisStatus,
            HighsLp,
            HighsModelStatus,
            HighsStatus,
            MatrixFormat,
        )
    except ImportError:
        try:
            from scipy.optimize._highspy._core import (
                HighsBasis,
                HighsBasisStatus,
                HighsLp,
                HighsModelStatus,
                HighsStatus,
                MatrixFormat,
            )
            from scipy.optimize._highspy._core import _Highs as Highs
        except ImportError:
            return None
    return _WarmLP(Highs(), HighsBasis, HighsBasisStatus, HighsLp, HighsModelStatus,
                   HighsStatus, MatrixFormat)


class _WarmLP:
    def __init__(self, highs, basis_type, basis_status, lp_type, model_status, status, matrix_format):
        self.highs = highs
        self.basis_type = basis_type
        self.lp_type = lp_type
        self.optimal = model_status.kOptimal
        self.infeasible = model_status.kInfeasible
        self.error = status.kError
        self.colwise = matrix_format.kColwise
        self.basic = basis_status.kBasic
        self.rows = {}
        self.columns = None
        highs.setOptionValue("output_flag", False)
        highs.setOptionValue("parallel", "off")
        highs.setOptionValue("primal_feasibility_tolerance", 1e-10)
        highs.setOptionValue("dual_feasibility_tolerance", 1e-10)

    def solve_checked(self, cost, matrix, rhs, row_keys, options):
        """Return (solution, resolved), with no solution for a proven infeasible LP."""
        matrix = matrix.tocsc()
        m, n = matrix.shape
        lp = self.lp_type()
        lp.num_col_, lp.num_row_ = n, m
        lp.col_cost_ = cost
        lp.col_lower_ = np.full(n, -1.0)
        lp.col_upper_ = np.ones(n)
        lp.row_lower_ = np.full(m, -np.inf)
        lp.row_upper_ = rhs
        lp.a_matrix_.num_col_, lp.a_matrix_.num_row_ = n, m
        lp.a_matrix_.format_ = self.colwise
        lp.a_matrix_.start_ = matrix.indptr
        lp.a_matrix_.index_ = matrix.indices
        lp.a_matrix_.value_ = matrix.data
        if self.highs.passModel(lp) == self.error:
            self.columns = None
            return None, False
        if self.columns is not None:
            rows = [self.rows.get(key, self.basic) for key in row_keys]
            # New row slacks can enter the basis. Dropping an active row
            # requires replacing a structural basic column, which can make
            # this nearly parallel contact system ill-conditioned.
            if self.columns.count(self.basic) + rows.count(self.basic) == m:
                basis = self.basis_type()
                basis.row_status = rows
                basis.col_status = self.columns
                self.highs.setBasis(basis)
        if "time_limit" in options:
            self.highs.setOptionValue("time_limit", options["time_limit"])
        self.highs.run()
        status = self.highs.getModelStatus()
        if status != self.optimal:
            if status != self.infeasible:
                self.columns = None
            return None, status == self.infeasible
        basis = self.highs.getBasis()
        self.rows = dict(zip(row_keys, basis.row_status, strict=True))
        self.columns = basis.col_status
        return np.asarray(self.highs.getSolution().col_value), True
