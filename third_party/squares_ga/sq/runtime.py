"""Explicit CPU worker limits; importing this module has no global side effects.

CPU entrypoints call configure_cpu_threads before importing numerical libraries.
LP calls use SQ_LP_THREADS independently, without changing any BLAS environment.
"""
from __future__ import annotations

import os
import re
import warnings


CPU_POOL_ENV = (
    'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
    'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS',
    'NUMBA_NUM_THREADS',
)


def thread_count(name, default=1):
    raw = os.environ.get(name, str(default))
    try:
        count = int(raw)
    except (TypeError, ValueError) as error:
        raise ValueError(f'{name} must be a positive integer, got {raw!r}') from error
    if count < 1:
        raise ValueError(f'{name} must be a positive integer, got {raw!r}')
    return count


def configure_cpu_threads():
    """Set native pool sizes from SQ_CPU_THREADS (default 1), before NumPy.

    SQ_CPU_THREADS intentionally overrides inherited machine-wide BLAS settings:
    each farm process is already one unit of CPU parallelism. An explicit
    SQ_LP_THREADS controls HiGHS separately and is validated at startup too.
    """
    count = thread_count('SQ_CPU_THREADS')
    lp_count = thread_count('SQ_LP_THREADS')
    for name in CPU_POOL_ENV:
        os.environ[name] = str(count)
    # CPU farms opt into the separately validated official-metric cache. Other
    # callers of sq.core.certify retain its default-off behavior.
    os.environ.setdefault('SQ_METRIC_CACHE', '1')
    return {'cpu_threads': count, 'lp_threads': lp_count,
            'metric_cache': os.environ['SQ_METRIC_CACHE']}


def linprog_highs(*args, options=None, **kwargs):
    """SciPy HiGHS call with an explicit per-process scheduler thread count.

    SciPy forwards this native HiGHS option but emits an OptimizeWarning for it.
    Suppress exactly that one message in this call; unknown unrelated options,
    numerical warnings and errors remain visible.
    """
    from scipy.optimize import OptimizeWarning, linprog

    count = thread_count('SQ_LP_THREADS')
    options = dict(options or {})
    options['threads'] = count
    kwargs.setdefault('method', 'highs')
    message = (f"Unrecognized options detected: {{'threads': {count}}}. "
               "These will be passed to HiGHS verbatim.")
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message=re.escape(message) + r'\Z', category=OptimizeWarning)
        return linprog(*args, options=options, **kwargs)