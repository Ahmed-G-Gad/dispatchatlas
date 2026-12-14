"""Statistical analysis of campaign results.

Read a campaign directory, compare its solvers, and write every table,
figure, and caveat to one reproducible bundle::

    from schedeval.analysis import AnalysisConfig, load_dataset, summarize, write_bundle

    dataset = load_dataset("results/my-campaign")
    summary = summarize(dataset, AnalysisConfig(correction="holm"))
    write_bundle("results/my-campaign", "analysis/my-campaign")

The modules, from data to reports:

- :mod:`~schedeval.analysis.dataset`: the planned runs of a campaign and
  what became of each; a run without a feasible result counts as a failure.
- :mod:`~schedeval.analysis.config`: the settings of an analysis.
- :mod:`~schedeval.analysis.summary`, :mod:`~schedeval.analysis.comparison`:
  ranks, omnibus and post-hoc tests, and paired comparisons with effect
  sizes and intervals; one solver against baselines.
- :mod:`~schedeval.analysis.deviation`, :mod:`~schedeval.analysis.indicators`:
  relative percentage deviation and multi-objective quality indicators.
- :mod:`~schedeval.analysis.stats`: the statistical kernels.
- :mod:`~schedeval.analysis.methods`: the catalog of implemented methods.
- :mod:`~schedeval.analysis.tables`, :mod:`~schedeval.analysis.manifest`,
  :mod:`~schedeval.analysis.bundle`: tables, the reproducibility manifest,
  and the bundle.
"""

from schedeval.analysis.bundle import write_bundle
from schedeval.analysis.comparison import compare_to_baselines
from schedeval.analysis.config import AnalysisConfig
from schedeval.analysis.dataset import Dataset, Run, load_dataset
from schedeval.analysis.deviation import DeviationRow, arpd, relative_deviation
from schedeval.analysis.indicators import (
    IndicatorReport,
    IndicatorRow,
    ReferencePoint,
    ensure_shared_reference_points,
    igd,
    igd_plus,
    indicator_report,
    reference_point,
)
from schedeval.analysis.methods import Method, implemented_methods, method
from schedeval.analysis.results import (
    BaselineComparison,
    CellSummary,
    CriticalDifference,
    Limitation,
    OmnibusResult,
    PairwiseComparison,
    SolverSummary,
    Summary,
)
from schedeval.analysis.stats import (
    BayesianResult,
    BootstrapInterval,
    FriedmanResult,
    ImanDavenportResult,
    MannWhitneyResult,
    PowerAssessment,
    WilcoxonResult,
    adjust_p_values,
    bayesian_sign_test,
    bayesian_signed_rank_test,
    bootstrap_interval,
    chi2_sf,
    cliffs_delta,
    cohens_d,
    cohens_dz,
    detectable_effect_size,
    f_sf,
    friedman_test,
    iman_davenport,
    mann_whitney_u,
    nemenyi_critical_difference,
    normal_cdf,
    normal_ppf,
    paired_win_share,
    required_paired_count,
    sign_test,
    vargha_delaney_a12,
    wilcoxon_signed_rank,
)
from schedeval.analysis.summary import summarize
from schedeval.analysis.tables import Table, to_csv, to_latex, to_markdown

__all__ = [
    "AnalysisConfig",
    "BaselineComparison",
    "BayesianResult",
    "BootstrapInterval",
    "CellSummary",
    "CriticalDifference",
    "Dataset",
    "DeviationRow",
    "FriedmanResult",
    "ImanDavenportResult",
    "IndicatorReport",
    "IndicatorRow",
    "Limitation",
    "MannWhitneyResult",
    "Method",
    "OmnibusResult",
    "PairwiseComparison",
    "PowerAssessment",
    "ReferencePoint",
    "Run",
    "SolverSummary",
    "Summary",
    "Table",
    "WilcoxonResult",
    "adjust_p_values",
    "arpd",
    "bayesian_sign_test",
    "bayesian_signed_rank_test",
    "bootstrap_interval",
    "chi2_sf",
    "cliffs_delta",
    "cohens_d",
    "cohens_dz",
    "compare_to_baselines",
    "detectable_effect_size",
    "ensure_shared_reference_points",
    "f_sf",
    "friedman_test",
    "igd",
    "igd_plus",
    "iman_davenport",
    "implemented_methods",
    "indicator_report",
    "load_dataset",
    "mann_whitney_u",
    "method",
    "nemenyi_critical_difference",
    "normal_cdf",
    "normal_ppf",
    "paired_win_share",
    "reference_point",
    "relative_deviation",
    "required_paired_count",
    "sign_test",
    "summarize",
    "to_csv",
    "to_latex",
    "to_markdown",
    "vargha_delaney_a12",
    "wilcoxon_signed_rank",
    "write_bundle",
]
