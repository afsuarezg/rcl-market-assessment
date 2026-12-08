#!/usr/bin/env python
# coding: utf-8

"""
nevo_blp.py
-----------
Reusable BLP estimation functions for the Nevo (2000a) fake cereal dataset.
Run as a script to compare estimates across different characteristic specifications.
"""

import pyblp
import numpy as np
import pandas as pd
from itertools import combinations
from pathlib import Path
from typing import NamedTuple, Optional

from solve_diagnostics import (GRADIENT_TOL, extract_solve_diagnostics, second_order_fields,
                               second_order_ok)

# Conlon-Gortmaker (2020) best practices: SQUAREM share inversion at a 1e-12 tolerance, and a
# separate results root so these runs never mix with the earlier (bundled-IV, 1e-14,
# lowest-objective-best) results under results/.
ITERATION_ATOL = 1e-12
RESULTS_DIRNAME = 'results_best_practices'


pyblp.options.digits = 2
pyblp.options.verbose = False


class StartResult(NamedTuple):
    """Bundles a solved result with the initial parameters used to start it."""
    result:     pyblp.ProblemResults
    sigma_init: np.ndarray
    pi_init:    Optional[np.ndarray]
    seed:       int


# ─────────────────────────────────────────────────────────────────────────────
# 1. Data loading
# ─────────────────────────────────────────────────────────────────────────────

def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load Nevo (2000a) product and agent data."""
    # Instruments: Nevo's ORIGINAL price instruments are kept on purpose. Every market has the
    # same 24 products and X1 absorbs product fixed effects, so differentiation (local /
    # quadratic) instruments built from product characteristics would be constant per product
    # and fully absorbed by the FE -- they cannot identify anything here.
    product_data = pd.read_csv(pyblp.data.NEVO_PRODUCTS_LOCATION)
    agent_data = pd.read_csv(pyblp.data.NEVO_AGENTS_LOCATION)
    return product_data, agent_data


# ─────────────────────────────────────────────────────────────────────────────
# 2. Problem builder
# ─────────────────────────────────────────────────────────────────────────────

def build_problem(
    product_data: pd.DataFrame,
    agent_data: pd.DataFrame,
    x2_vars: list[str],
    demo_vars: Optional[list[str]] = None,
    integration: str = 'product',
    integration_size: int = 5,
    seed: int = 0,
) -> pyblp.Problem:
    """
    Build a pyblp.Problem with configurable nonlinear product and demographic
    characteristics.

    Parameters
    ----------
    product_data, agent_data
        Raw DataFrames from load_data().
    x2_vars
        Additional product characteristics for X2 beyond the constant and prices.
        E.g. ['sugar', 'mushy'].
    demo_vars
        Demographic variables to interact with X2.
        If None, no agent formulation is used and integration nodes are simulated.
    integration
        Integration method when demo_vars is None: 'product' or 'monte_carlo'.
    integration_size
        Size parameter for the integration configuration.
    seed
        Random seed for monte_carlo integration.
    """
    X1_formulation = pyblp.Formulation('0 + prices', absorb='C(product_ids)')
    X2_formulation = pyblp.Formulation('1 + prices + ' + ' + '.join(x2_vars))
    product_formulations = (X1_formulation, X2_formulation)

    if demo_vars is None:
        if integration == 'monte_carlo':
            integration_config = pyblp.Integration(
                'monte_carlo', size=integration_size,
                specification_options={'seed': seed}
            )
        else:
            integration_config = pyblp.Integration('product', size=integration_size)
        return pyblp.Problem(product_formulations, product_data,
                             integration=integration_config)
    else:
        agent_formulation = pyblp.Formulation('0 + ' + ' + '.join(demo_vars))
        return pyblp.Problem(product_formulations, product_data,
                             agent_formulation, agent_data)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Initial parameter builder
# ─────────────────────────────────────────────────────────────────────────────

_NEVO_X2    = ['sugar', 'mushy']
_NEVO_DEMOS = ['income', 'income_squared', 'age', 'child']
_NEVO_SIGMA   = np.diag([0.3302, 2.4526, 0.0163, 0.2441])
_NEVO_PI      = np.array([
    [ 5.4819,  0,       0.2037,  0     ],
    [15.8935, -1.2000,  0,       2.6342],
    [-0.2506,  0,       0.0511,  0     ],
    [ 1.2650,  0,      -0.8091,  0     ],
])


def _random_pi_init(
    K2: int,
    n_demo: int,
    n_instruments: Optional[int],
    rng: 'np.random.Generator',
) -> np.ndarray:
    """
    Draw a pi_init matrix with randomly chosen sparsity.

    K2 nonzero sigma entries are assumed fixed; the remaining budget
    (n_instruments - K2) determines how many pi entries can be nonzero.
    Positions are chosen uniformly at random; values from standard_normal.
    If n_instruments is None all entries are activated.
    """
    n_total = K2 * n_demo
    if n_instruments is not None:
        max_nonzero = n_instruments - K2
        if max_nonzero <= 0:
            raise ValueError(
                f"Specification requires at least {K2} instruments for sigma "
                f"but only {n_instruments} excluded instruments are available."
            )
        n_active = min(max_nonzero, n_total)
    else:
        n_active = n_total
    indices = rng.choice(n_total, size=n_active, replace=False)
    pi = np.zeros((K2, n_demo))
    pi.flat[indices] = rng.standard_normal(n_active)
    return pi


def build_initial_params(
    x2_vars: list[str],
    demo_vars: Optional[list[str]] = None,
    n_instruments: Optional[int] = None,
    seed: int = 0,
    force_random: bool = False,   # NEW: skip Nevo-baseline detection
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Return (sigma_init, pi_init) appropriate for the given specification.

    When x2_vars == ['sugar', 'mushy'] and demo_vars == all four Nevo demographics,
    the Nevo (2000a) published starting values are returned. Otherwise sigma_init
    is a diagonal matrix whose entries are drawn from Uniform(0, 1) using the
    provided seed, and nonzero random pi are returned (zeros would fix params at
    zero in pyblp's sparsity convention).

    K2 = 2 + len(x2_vars)  (constant + prices + x2_vars)

    Parameters
    ----------
    n_instruments
        Number of excluded demand instruments. If provided, an order-condition
        check is performed and a ValueError is raised if the spec is underidentified.
    seed
        RNG seed for random sigma and pi starting values (ensures reproducibility).
    force_random
        If True, skip the Nevo-baseline detection and always draw random values.
        Useful for multistart optimization where subsequent starts need fresh draws.
    """
    K2 = 2 + len(x2_vars)
    rng = np.random.default_rng(seed)

    # For the exact baseline specification use published sigma; randomise pi with seed.
    if not force_random and x2_vars == _NEVO_X2 and demo_vars == _NEVO_DEMOS:
        return _NEVO_SIGMA.copy(), _random_pi_init(K2, len(demo_vars), n_instruments, rng)

    sigma_init = np.diag(rng.uniform(0, 1, K2))
    if demo_vars is None:
        return sigma_init, None

    return sigma_init, _random_pi_init(K2, len(demo_vars), n_instruments, rng)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Solver
# ─────────────────────────────────────────────────────────────────────────────

def solve_spec(
    problem: pyblp.Problem,
    sigma_init: np.ndarray,
    pi_init: Optional[np.ndarray] = None,
    gtol: float = 1e-5,
    method: str = '1s',
) -> pyblp.ProblemResults:
    """Solve a pyblp.Problem with BFGS and the given initial parameters."""
    optimization = pyblp.Optimization('bfgs', {'gtol': gtol})
    iteration = pyblp.Iteration('squarem', {'atol': ITERATION_ATOL})
    kwargs = dict(optimization=optimization, iteration=iteration, method=method)
    if pi_init is not None:
        return problem.solve(sigma_init, pi_init, **kwargs)
    return problem.solve(sigma_init, **kwargs)


# ─────────────────────────────────────────────────────────────────────────────
# 5. End-to-end convenience runner
# ─────────────────────────────────────────────────────────────────────────────

def run_specification(
    product_data: pd.DataFrame,
    agent_data: pd.DataFrame,
    x2_vars: list[str],
    demo_vars: Optional[list[str]] = None,
    integration: str = 'product',
    integration_size: int = 5,
    gtol: float = 1e-5,
    method: str = '1s',
    seed: int = 0,
) -> pyblp.ProblemResults:
    """Build the problem, construct initial parameters, and solve — all in one call."""
    problem = build_problem(
        product_data, agent_data, x2_vars, demo_vars,
        integration=integration, integration_size=integration_size,
        seed=seed,
    )
    n_instr = len([c for c in product_data.columns if c.startswith('demand_instruments')])
    sigma_init, pi_init = build_initial_params(
        x2_vars, demo_vars, n_instruments=n_instr, seed=seed
    )
    return solve_spec(problem, sigma_init, pi_init, gtol=gtol, method=method)


# ─────────────────────────────────────────────────────────────────────────────
# 6. Multi-start runner
# ─────────────────────────────────────────────────────────────────────────────

def run_multistart(
    product_data: pd.DataFrame,
    agent_data: pd.DataFrame,
    x2_vars: list[str],
    demo_vars: Optional[list[str]] = None,
    n_starts: int = 5,
    base_seed: int = 0,
    integration: str = 'product',
    integration_size: int = 5,
    gtol: float = 1e-5,
    method: str = '1s',
) -> tuple[list[StartResult], list[tuple[int, Exception]]]:
    """
    Solve a specification n_starts times from different random starting points.

    Start 0 uses Nevo (2000a) values for the baseline spec or a seeded draw
    otherwise. Starts 1..n_starts-1 always use fresh random draws (force_random=True)
    with seed = base_seed + start_index to ensure reproducibility.

    A start whose solve raises is collected instead of killing the batch.

    Returns (results, failures): StartResult objects sorted ascending by
    objective (best = index 0), and (seed, exception) pairs for starts that
    raised, so callers can record them as diagnostics.
    Each StartResult exposes .result, .sigma_init, and .pi_init.
    """
    problem = build_problem(
        product_data, agent_data, x2_vars, demo_vars,
        integration=integration, integration_size=integration_size,
        seed=base_seed,
    )
    n_instr = len([c for c in product_data.columns if c.startswith('demand_instruments')])

    results = []
    failures: list[tuple[int, Exception]] = []
    for i in range(n_starts):
        seed = base_seed + i
        force_random = (i > 0)   # start 0 uses Nevo values when applicable
        sigma_init, pi_init = build_initial_params(
            x2_vars, demo_vars,
            n_instruments=n_instr,
            seed=seed,
            force_random=force_random,
        )
        try:
            res = solve_spec(problem, sigma_init, pi_init, gtol=gtol, method=method)
        except Exception as exc:  # noqa: BLE001 — one bad start must not kill the batch
            print(f"  Dropping seed {seed}: stage-1 solve raised "
                  f"({type(exc).__name__}: {exc}).")
            failures.append((seed, exc))
            continue
        results.append(StartResult(result=res, sigma_init=sigma_init, pi_init=pi_init, seed=seed))

    return sorted(results, key=lambda sr: float(sr.result.objective)), failures


# ─────────────────────────────────────────────────────────────────────────────
# 7. Optimal instruments
# ─────────────────────────────────────────────────────────────────────────────

def is_usable_start(sr: StartResult) -> tuple[bool, str]:
    """Pre-screen a first-stage start before applying optimal instruments.

    Returns (ok, reason). A start is rejected unless it is a VERIFIED local minimum
    (converged, projected gradient <= GRADIENT_TOL, positive-definite reduced Hessian --
    the Conlon-Gortmaker second-order check) with a finite objective and parameters:
    optimal instruments evaluated at a saddle point are built at the wrong theta.
    """
    res = sr.result
    if not res.converged:
        return False, "did not converge"
    if not np.isfinite(float(res.objective)):
        return False, "non-finite objective"
    for name, arr in (('sigma', res.sigma), ('pi', res.pi),
                      ('beta', res.beta), ('gamma', res.gamma)):
        if arr is not None and not np.all(np.isfinite(np.asarray(arr, dtype=float))):
            return False, f"non-finite {name}"
    so = second_order_fields(res)
    if not so["valid_second_order"]:
        return False, (f"not a verified minimum (grad={so['projected_gradient_norm']}, "
                       f"min_eig={so['hessian_min_eig']}; need grad <= {GRADIENT_TOL:g} "
                       f"and a PD Hessian)")
    return True, "ok"


def apply_optimal_instruments(
    sr: StartResult,
    gtol: float = 1e-5,
    method: str = '1s',
) -> StartResult:
    """Re-solve from sr using approximate optimal instruments."""
    instrument_results = sr.result.compute_optimal_instruments(method='approximate')
    updated_problem = instrument_results.to_problem()
    updated_result = solve_spec(updated_problem, sr.result.sigma, sr.result.pi,
                                gtol=gtol, method=method)
    return StartResult(result=updated_result, sigma_init=sr.result.sigma,
                       pi_init=sr.result.pi, seed=sr.seed)


# ─────────────────────────────────────────────────────────────────────────────
# 9. Comparison helpers
# ─────────────────────────────────────────────────────────────────────────────

def compare_results(results_dict: dict[str, pyblp.ProblemResults]) -> pd.DataFrame:
    """
    Summarise a collection of solved specifications into a tidy DataFrame.

    Columns: price_coef, objective, sigma_0 … sigma_{K2-1},
             and (when demographics are present) pi_{i}_{j} for each entry.
    """
    rows = []
    for label, res in results_dict.items():
        row = {
            'label':      label,
            'price_coef': float(res.beta[0]),
            'objective':  float(res.objective),
        }
        for i, v in enumerate(np.diag(res.sigma)):
            row[f'sigma_{i}'] = float(v)
        if res.pi is not None:
            for i in range(res.pi.shape[0]):
                for j in range(res.pi.shape[1]):
                    row[f'pi_{i}_{j}'] = float(res.pi[i, j])
        rows.append(row)
    return pd.DataFrame(rows).set_index('label')


def compare_multistart_results(
    multistart_dict: dict[str, list[StartResult]],
) -> pd.DataFrame:
    """
    Summarise multi-start results into a tidy DataFrame.

    Columns: spec, start, price_coef, objective, best,
             init_sigma_0 … init_sigma_{K2-1},
             (when demographics are present) init_pi_{i}_{j},
             est_sigma_0 … est_sigma_{K2-1},
             and (when demographics are present) est_pi_{i}_{j}.
    """
    rows = []
    for label, sr_list in multistart_dict.items():
        for i, sr in enumerate(sr_list):
            row = {
                'spec':       label,
                'start':      i,
                'seed':       sr.seed,
                'price_coef': float(sr.result.beta[0]),
                'objective':  float(sr.result.objective),
                'best':       False,   # set below: lowest-objective VERIFIED minimum
                'iteration_atol': ITERATION_ATOL,
                **second_order_fields(sr.result),
            }
            sigma_labels = sr.result.sigma_labels
            pi_labels    = sr.result.pi_labels
            for lbl, v in zip(sigma_labels, np.diag(sr.sigma_init)):
                row[f'init_sigma[{lbl}]'] = float(v)
            if sr.pi_init is not None:
                for r, rlbl in enumerate(sigma_labels):
                    for c, clbl in enumerate(pi_labels):
                        row[f'init_pi[{rlbl},{clbl}]'] = float(sr.pi_init[r, c])
            for lbl, v in zip(sigma_labels, np.diag(sr.result.sigma)):
                row[f'est_sigma[{lbl}]'] = float(v)
            if sr.result.pi is not None:
                for r, rlbl in enumerate(sigma_labels):
                    for c, clbl in enumerate(pi_labels):
                        row[f'est_pi[{rlbl},{clbl}]'] = float(sr.result.pi[r, c])
            rows.append(row)
    df = pd.DataFrame(rows)
    if not df.empty:
        # best = lowest-objective row that passes the second-order check, per spec (no
        # fallback: a spec with no verified minimum has no best row).
        for _spec, idx in df.groupby('spec').groups.items():
            pool = df.loc[idx]
            pool = pool[pool['valid_second_order'].astype(bool)]
            if not pool.empty:
                df.loc[pool['objective'].idxmin(), 'best'] = True
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 10. Post-estimation summary
# ─────────────────────────────────────────────────────────────────────────────

def summarise_post_estimation(
    multistart_results: dict[str, list[StartResult]],
    product_data: pd.DataFrame,
    include_supply: bool = True,
) -> pd.DataFrame:
    """
    Compute demand- and supply-side post-estimation statistics for each
    specification, using the best start (index 0).

    Demand columns (always present):
        mean_own_elas     — mean own-price elasticity
        mean_outside_div  — mean diversion to outside good

    Supply columns (present when results include a supply side and
    include_supply=True):
        mean_markup       — mean markup  (p − mc) / p
        mean_hhi          — mean HHI across markets
        mean_delta_markup — mean markup change from merging firm 2 → 1
        mean_delta_hhi    — mean HHI change from merging firm 2 → 1
        mean_delta_cs     — mean consumer-surplus change from merging firm 2 → 1

    Supply columns are NaN when the result has no marginal-cost estimates or
    when include_supply=False.

    Parameters
    ----------
    multistart_results:
        Mapping of spec label → list of StartResult (best start at index 0).
    product_data:
        Product-level DataFrame used to build merger firm_ids.
    include_supply:
        If False, skip all supply-side calculations even when the result
        includes marginal-cost estimates. Default True.
    """
    rows = []
    for label, starts in multistart_results.items():
        res = starts[0].result

        mean_own_elas    = float(
            np.asarray(res.extract_diagonal_means(res.compute_elasticities())).mean()
        )
        mean_outside_div = float(
            np.asarray(res.extract_diagonal_means(res.compute_diversion_ratios())).mean()
        )

        row: dict = {
            'label':           label,
            'mean_own_elas':   mean_own_elas,
            'mean_outside_div': mean_outside_div,
            'mean_markup':     np.nan,
            'mean_hhi':        np.nan,
            'mean_delta_markup': np.nan,
            'mean_delta_hhi':  np.nan,
            'mean_delta_cs':   np.nan,
        }

        # Supply-side statistics (only when marginal costs are available and requested)
        if include_supply:
            try:
                costs   = res.compute_costs()
                markups = res.compute_markups(costs=costs)
                hhi     = res.compute_hhi()
                cs      = res.compute_consumer_surpluses()

                row['mean_markup'] = float(np.asarray(markups).mean())
                row['mean_hhi']    = float(np.asarray(hhi).mean())

                # Merger simulation: firm 2 acquires firm 1 (BLP tutorial convention)
                merger_ids    = product_data['firm_ids'].replace(2, 1)
                changed_prices = res.compute_prices(
                    firm_ids=merger_ids, costs=costs
                )
                changed_shares = res.compute_shares(changed_prices)
                changed_markups = res.compute_markups(changed_prices, costs)
                changed_hhi     = res.compute_hhi(
                    firm_ids=merger_ids, shares=changed_shares
                )
                changed_cs      = res.compute_consumer_surpluses(changed_prices)

                row['mean_delta_markup'] = float(
                    np.asarray(changed_markups - markups).mean()
                )
                row['mean_delta_hhi'] = float(
                    np.asarray(changed_hhi - hhi).mean()
                )
                row['mean_delta_cs'] = float(
                    np.asarray(changed_cs - cs).mean()
                )
            except (AttributeError, pyblp.exceptions.MultipleErrors):
                pass

        rows.append(row)
    return pd.DataFrame(rows).set_index('label')


# ─────────────────────────────────────────────────────────────────────────────
# 11. Elasticity export
# ─────────────────────────────────────────────────────────────────────────────

def export_elasticities(
    multistart_results: dict[str, list[StartResult]],
    product_data: pd.DataFrame,
) -> pd.DataFrame:
    """
    Export own- and cross-price elasticities aggregated (averaged) over all
    markets, one row per (spec, seed, product_j, product_k).

    Columns: spec, seed, product_j, product_k, elasticity, own_price

    elasticity is the mean of ε_jkt across all markets where both j and k
    appear. seed identifies the best start's random seed, allowing multiple
    runs of the same spec to be distinguished when rows are appended.
    """
    rows = []
    # Sort to match PyBLP's internal product ordering (by market_ids ascending)
    product_data = product_data.sort_values('market_ids').reset_index(drop=True)
    markets = np.sort(product_data['market_ids'].unique())
    for label, starts in multistart_results.items():
        for start in starts:
            res  = start.result
            seed = start.seed
            # compute_elasticities() returns a flat (N,) array; each element is a
            # 1-D array of length J_t — the j-th row of the J_t × J_t matrix.
            elasticities = res.compute_elasticities()

            # Accumulate elasticity values per (product_j, product_k) pair across markets
            pair_vals: dict[tuple, list[float]] = {}
            flat_idx = 0
            for market_id in markets:
                mask = product_data['market_ids'] == market_id
                product_ids = product_data.loc[mask, 'product_ids'].values
                J_t = len(product_ids)
                # Stack J_t rows → J_t × J_t matrix
                E_t = np.stack(list(elasticities[flat_idx:flat_idx + J_t]))
                for j, prod_j in enumerate(product_ids):
                    for k, prod_k in enumerate(product_ids):
                        pair = (prod_j, prod_k)
                        pair_vals.setdefault(pair, []).append(float(E_t[j, k]))
                flat_idx += J_t

            for (prod_j, prod_k), vals in pair_vals.items():
                rows.append({
                    'spec':       label,
                    'seed':       seed,
                    'product_j':  prod_j,
                    'product_k':  prod_k,
                    'elasticity': float(np.mean(vals)),
                    'own_price':  prod_j == prod_k,
                })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# 12. Script entry point — grid over specifications
# ─────────────────────────────────────────────────────────────────────────────

def _nevo_out_dir(results_root: Path) -> Path:
    """Resolve where nevo CSVs live: the canonical csv/ subdir, unless only the
    legacy flat dir already holds accumulated data (e.g. older cluster runs).

    This keeps top-up runs appending to the existing history wherever it sits,
    instead of silently starting a fresh file in a different directory.
    """
    nevo = results_root / 'nevo'
    if (nevo / 'multistart_all.csv').exists() \
            and not (nevo / 'csv' / 'multistart_all.csv').exists():
        return nevo
    return nevo / 'csv'


def _all_nonempty_subsets(items: list[str]) -> list[list[str]]:
    return [list(s) for r in range(1, len(items) + 1) for s in combinations(items, r)]


_NEVO_X2_VARS   = ['sugar', 'mushy']
_NEVO_DEMO_VARS = ['income', 'income_squared', 'age', 'child']
_X2_OPTIONS   = _all_nonempty_subsets(_NEVO_X2_VARS)
_DEMO_OPTIONS = _all_nonempty_subsets(_NEVO_DEMO_VARS)


def _prompt_combos(options: list[list[str]], label: str) -> list[list[str]]:
    """Print numbered options and return the user-selected subset."""
    print(f"\nAvailable {label} combinations:")
    for i, opt in enumerate(options):
        print(f"  [{i}] {opt}")
    raw = input(f"Select {label} indices (comma-separated, or 'all'): ").strip()
    if raw.lower() == 'all':
        return list(options)
    indices = [int(x.strip()) for x in raw.split(',')]
    return [options[i] for i in indices]


def _dedupe_multistart(df: pd.DataFrame, *, by: Optional[list], reflag_best: bool) -> pd.DataFrame:
    """Collapse appended multistart rows to one per key, keeping the lowest objective.

    The multistart_all / _best CSVs are appended across top-up runs, so the same
    (spec, seed) can recur — an identical re-run, or a divergent start that reused
    the seed. One seed is one simulation, so each (spec, seed) must fold to a
    single row: the best (lowest-objective) start. `by` is the list of key columns
    (None keys on the index, used by the spec-indexed _best file). With
    reflag_best, the `best` flag is rebuilt so exactly one row per spec — its
    global-minimum objective — is True (a plain concat leaves one True per run).
    """
    if 'objective' not in df.columns:
        return df
    df = df.copy()
    if by is not None:                      # column-keyed: concat left duplicate index labels
        df = df.reset_index(drop=True)
    df['__obj'] = pd.to_numeric(df['objective'], errors='coerce')
    df = df.sort_values(['spec', '__obj'] if 'spec' in df.columns else ['__obj'])
    if by is None:                          # index-keyed (spec) for the _best file
        df = df[~df.index.duplicated(keep='first')]
    else:
        df = df.drop_duplicates(subset=by, keep='first')
    if reflag_best and 'best' in df.columns and 'spec' in df.columns:
        # Rebuild best from VERIFIED minima only (valid_second_order); none if a spec has none.
        df['best'] = False
        if 'valid_second_order' in df.columns:
            ok = df['valid_second_order'].astype(str).str.lower() == 'true'
            pool = df[ok & df['__obj'].notna()]
            if not pool.empty:
                df.loc[pool.groupby('spec')['__obj'].idxmin(), 'best'] = True
    return df.drop(columns='__obj')


def _append_csv(df: pd.DataFrame, path: Path, *, index: bool = True,
                dedupe: Optional[str] = None) -> None:
    """Write df to path, appending below existing rows if the file exists.

    `dedupe='all'` folds duplicate (spec, seed) rows after the concat (keeping the
    lowest objective and rebuilding `best`); `dedupe='best'` folds the spec-indexed
    best file to one row per spec. Used only for the multistart CSVs — the
    elasticity / post-estimation files legitimately keep many rows per (spec, seed).
    """
    if path.exists():
        existing = pd.read_csv(path, index_col=0 if index else None)
        df = pd.concat([existing, df])
    if dedupe == 'all':
        df = _dedupe_multistart(df, by=['spec', 'seed'], reflag_best=True)
    elif dedupe == 'best':
        df = _dedupe_multistart(df, by=None, reflag_best=False)
    df.to_csv(path, index=index)


def _record_diag(diag_rows, res_or_exc, *, stage, seed, label,
                 note="", always=False) -> None:
    """Append a diagnostics row for a failed / non-converged solve.

    Converged results are skipped unless ``always=True`` (used for caught
    exceptions, which are failure events regardless of convergence flags).
    """
    diag = extract_solve_diagnostics(res_or_exc, stage=stage, seed=seed, note=note)
    if always or diag["outcome"] != "converged":
        diag_rows.append({"spec": label, **diag})


def _flush_diag(diag_rows: list[dict], path: Path, label: str) -> None:
    """Append accumulated diagnostics rows to path and clear the buffer.

    Called after each stage (not just at the end of a spec) so a crash or
    walltime kill cannot lose already-collected diagnostics.
    """
    if diag_rows:
        _append_csv(pd.DataFrame(diag_rows), path, index=False)
        print(f"Saved: {path.name}  [{label}] "
              f"({len(diag_rows)} failed/non-converged row(s))")
        diag_rows.clear()


def main(
    x2_combos:    Optional[list[list[str]]] = None,
    demo_combos:  Optional[list[list[str]]] = None,
    n_starts:     Optional[int]             = None,
    target_seeds: int                       = 40,
) -> None:
    if x2_combos is None:
        x2_combos = _prompt_combos(_X2_OPTIONS, 'x2')
    if demo_combos is None:
        demo_combos = _prompt_combos(_DEMO_OPTIONS, 'demo')

    _OAK_ROOT    = Path('/oak/stanford/groups/polinsky/blp_nevo')
    _LOCAL_ROOT  = Path(__file__).parent / RESULTS_DIRNAME
    _RESULTS_ROOT = _OAK_ROOT / RESULTS_DIRNAME if _OAK_ROOT.exists() else _LOCAL_ROOT
    # Write where the accumulated data already lives so top-up runs append to it
    # (canonical csv/ subdir read by count_seeds_per_spec.py / analyze_results.py /
    # plot_results.py, with a fallback to the legacy flat dir).
    OUT_DIR = _nevo_out_dir(_RESULTS_ROOT)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    RAW_ALL_CSV  = OUT_DIR / 'multistart_raw_all.csv'
    OPT_ALL_CSV  = OUT_DIR / 'multistart_all.csv'
    OPT_BEST_CSV = OUT_DIR / 'multistart_best.csv'
    POST_CSV     = OUT_DIR / 'post_estimation_summary.csv'
    ELAST_CSV    = OUT_DIR / 'elasticities_detail.csv'
    DIAG_CSV     = OUT_DIR / 'solve_diagnostics.csv'

    product_data, agent_data = load_data()

    def _seeds_by_spec(path: Path) -> dict[str, set[int]]:
        out: dict[str, set[int]] = {}
        if path.exists():
            df = pd.read_csv(path, usecols=['spec', 'seed'])
            df['seed'] = pd.to_numeric(df['seed'], errors='coerce')
            df = df[df['seed'].notna()]
            for spec_label, grp in df.groupby('spec'):
                out[spec_label] = set(grp['seed'].astype(int))
        return out

    # Progress counts seeds ATTEMPTED in stage 1 (raw + failed), not seeds that reached the
    # optimal-IV CSV: with the second-order prefilter few starts reach stage 2, and counting
    # only those would re-run target_seeds starts on every resubmission.
    # Attempted seeds (RAW_ALL_CSV) and failed seeds (DIAG_CSV, for starts that
    # raised before reaching the raw CSV) are unioned in only to pick a
    # collision-free base_seed, never to count progress toward the target.
    # Without the DIAG union a deterministically-failing seed would be retried
    # (and fail identically) on every top-up run.
    attempted_seeds_per_spec = _seeds_by_spec(RAW_ALL_CSV)
    failed_seeds_per_spec    = _seeds_by_spec(DIAG_CSV)

    for x2 in x2_combos:
        for demos in demo_combos:
            label = f"x2={x2} | demos={demos}"

            existing_seeds = (attempted_seeds_per_spec.get(label, set())
                              | failed_seeds_per_spec.get(label, set()))
            n_existing     = len(existing_seeds)
            used_seeds     = (existing_seeds
                              | attempted_seeds_per_spec.get(label, set())
                              | failed_seeds_per_spec.get(label, set()))
            base_seed      = max(used_seeds) + 1 if used_seeds else 0

            if n_starts is None:
                n_to_run = max(0, target_seeds - n_existing)
                if n_to_run == 0:
                    print(f"\nSkipping {label}: already has {n_existing} unique seeds "
                          f"(target={target_seeds}).")
                    continue
            else:
                n_to_run = n_starts

            # Diagnostics for failed / non-converged solves (this spec).
            diag_rows: list[dict] = []

            try:
                # ── Stage 1: multi-start ──────────────────────────────────────
                print(f"\nSolving ({n_to_run} starts): {label}, "
                      f"base_seed={base_seed}, existing={n_existing}/{target_seeds}")
                starts, stage1_failures = run_multistart(
                    product_data, agent_data, x2, demos, n_starts=n_to_run, base_seed=base_seed,
                )
                for seed, exc in stage1_failures:          # starts whose solve raised
                    _record_diag(diag_rows, exc, stage="stage1_solve",
                                 seed=seed, label=label, always=True)

                if starts:
                    raw_detail = compare_multistart_results({label: starts})
                    _append_csv(raw_detail, RAW_ALL_CSV, index=False)
                    print(f"Saved: multistart_raw_all.csv  [{label}]")

                for sr in starts:                          # non-converged stage-1 starts
                    _record_diag(diag_rows, sr.result, stage="stage1_solve",
                                 seed=sr.seed, label=label)
                _flush_diag(diag_rows, DIAG_CSV, label)    # stage-1 diags survive a stage-2 crash

                # ── Stage 2: optimal instruments ─────────────────────────────
                print(f"\nApplying optimal instruments: {label} ({len(starts)} start(s))")
                opt_starts = []
                for sr in starts:
                    ok, reason = is_usable_start(sr)            # verified minima only
                    if not ok:
                        print(f"  Skipping seed {sr.seed}: {reason} (pre-filter).")
                        _record_diag(diag_rows, sr.result, stage="stage2_prefilter",
                                     seed=sr.seed, label=label, note=reason, always=True)
                        continue
                    try:
                        opt_sr = apply_optimal_instruments(sr)
                        opt_starts.append(opt_sr)
                        _record_diag(diag_rows, opt_sr.result, stage="stage2_opt_iv",
                                     seed=sr.seed, label=label)   # logged only if not converged
                    except Exception as exc:
                        print(f"  [skip] stage-2 optimal IV failed for seed={sr.seed}: "
                              f"{type(exc).__name__}: {exc}")
                        _record_diag(diag_rows, exc, stage="stage2_opt_iv",
                                     seed=sr.seed, label=label, always=True)

                _flush_diag(diag_rows, DIAG_CSV, label)

                # Convergence counts for this spec (stage 1 = multistart, stage 2 = optimal IV).
                _s1_conv = sum(1 for sr in starts if sr.result.converged)
                _s1_ok = sum(1 for sr in starts if second_order_fields(sr.result)["valid_second_order"])
                _s2_conv = sum(1 for sr in opt_starts if sr.result.converged)
                _s2_ok = sum(1 for sr in opt_starts if second_order_fields(sr.result)["valid_second_order"])
                print(f"\n[counts] {label}\n"
                      f"  stage 1: {n_to_run} run(s): converged {_s1_conv}, not converged "
                      f"{len(starts) - _s1_conv}, errored {len(stage1_failures)}, valid {_s1_ok}\n"
                      f"  optimal IV: {len(opt_starts)} re-solve(s): converged {_s2_conv}, not "
                      f"converged {len(opt_starts) - _s2_conv}, valid {_s2_ok}")

                if not opt_starts:
                    print(f"All stage-2 solves failed for {label}; "
                          f"skipping downstream outputs.")
                    continue
                opt_starts = sorted(opt_starts, key=lambda sr: float(sr.result.objective))

                opt_detail = compare_multistart_results({label: opt_starts})
                print("\n=== All Starts ===")
                print(opt_detail.to_string(index=False))
                _append_csv(opt_detail, OPT_ALL_CSV, index=False, dedupe='all')

                opt_best = opt_detail[opt_detail['best']].drop(columns='best').set_index('spec')
                print("\n=== Best per Specification ===")
                print(opt_best.to_string())
                _append_csv(opt_best, OPT_BEST_CSV, dedupe='best')

                post = summarise_post_estimation({label: opt_starts}, product_data, include_supply=False)
                print("\n=== Post-Estimation: Elasticities & Diversion Ratios ===")
                print(post.to_string())
                _append_csv(post, POST_CSV)

                elast = export_elasticities({label: opt_starts}, product_data)
                _append_csv(elast, ELAST_CSV, index=False)

                print(f"Saved: multistart_all.csv, multistart_best.csv, "
                      f"post_estimation_summary.csv, elasticities_detail.csv  [{label}]")
            except Exception as exc:  # noqa: BLE001 — one bad spec must not kill the sweep
                print(f"  [spec failed] {label}: {type(exc).__name__}: {exc}")
                _record_diag(diag_rows, exc, stage="spec_fatal",
                             seed=None, label=label, always=True)
                _flush_diag(diag_rows, DIAG_CSV, label)


if __name__ == '__main__':
    import ast

    TARGET_SEEDS = 40

    # Resolve the same canonical csv/ directory main() writes to.
    _OAK_ROOT     = Path('/oak/stanford/groups/polinsky/blp_nevo')
    _LOCAL_ROOT   = Path(__file__).parent / RESULTS_DIRNAME
    _RESULTS_ROOT = _OAK_ROOT / RESULTS_DIRNAME if _OAK_ROOT.exists() else _LOCAL_ROOT
    # Progress = seeds attempted in stage 1 (raw CSV), matching main()'s counter.
    OPT_ALL_CSV   = _nevo_out_dir(_RESULTS_ROOT) / 'multistart_raw_all.csv'

    def _parse_spec(label: str) -> tuple[list[str], list[str]]:
        """Inverse of f"x2={x2} | demos={demos}"."""
        x2_part, demo_part = label.split(' | demos=')
        return (ast.literal_eval(x2_part.split('x2=', 1)[1]),
                ast.literal_eval(demo_part))

    if not OPT_ALL_CSV.exists():
        raise SystemExit(f"No results at {OPT_ALL_CSV}; run an initial grid first.")

    attempted = (pd.read_csv(OPT_ALL_CSV, usecols=['spec', 'seed'])
                   .groupby('spec')['seed'].nunique())
    short = attempted[attempted < TARGET_SEEDS].sort_values()

    if short.empty:
        print(f"All specs already have >= {TARGET_SEEDS} attempted seeds.")
    else:
        print(f"Topping up {len(short)} spec(s) below {TARGET_SEEDS} "
              f"attempted seeds:")
        for label, n in short.items():
            print(f"  {n:>3}/{TARGET_SEEDS}  {label}")
        for label in short.index:
            x2, demos = _parse_spec(label)
            main(x2_combos=[x2], demo_combos=[demos],
                 n_starts=None, target_seeds=TARGET_SEEDS)
