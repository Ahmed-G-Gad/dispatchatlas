"""Benchmark families, published instance suites, and instance-file readers.

Generate a problem from a registered family::

    from schedeval.benchmarks import generate
    problem = generate("job-shop", seed=1, jobs=10, machines=5)

Rebuild a published instance, or read one from a file::

    from schedeval.benchmarks import demirkol_job_shop, load_instance, taillard_flow_shop
    ta001 = taillard_flow_shop("ta001")
    dmu01 = demirkol_job_shop("dmu01")
    ft06 = load_instance("ft06.txt", format="orlib-job-shop")

The submodules hold the rest: :mod:`~schedeval.benchmarks.suites` (reference
suites and their known bounds), :mod:`~schedeval.benchmarks.bounds` (best known
bounds with every source's printed values),
:mod:`~schedeval.benchmarks.demirkol` (the job shops of Demirkol, Mehta and Uzsoy),
:mod:`~schedeval.benchmarks.compilations` (dated compilations of best known bounds and
the trivial lower bound), :mod:`~schedeval.benchmarks.catalog`
(named instance sets written to disk with checksums),
:mod:`~schedeval.benchmarks.characterize` (instance features),
:mod:`~schedeval.benchmarks.continuum` (edge-fog-cloud platforms), and the
readers that map published workloads onto such a platform:
:mod:`~schedeval.benchmarks.wfcommons` (WfCommons workflow instances),
:mod:`~schedeval.benchmarks.pegasus` (Pegasus DAX workflow files), and
:mod:`~schedeval.benchmarks.alibaba` (the batch jobs of the Alibaba 2018
cluster trace).
"""

from schedeval.benchmarks.alibaba import iter_alibaba_batch, parse_alibaba_task_name
from schedeval.benchmarks.catalog import build_catalog, catalogs, load_directory, materialize
from schedeval.benchmarks.characterize import features
from schedeval.benchmarks.continuum import three_tier_platform
from schedeval.benchmarks.demirkol import demirkol_job_shop
from schedeval.benchmarks.formats import load_instance
from schedeval.benchmarks.pegasus import read_pegasus_dax
from schedeval.benchmarks.registry import (
    PLUGIN_GROUP,
    FamilyInfo,
    FamilyRegistry,
    Generator,
    default_registry,
    generate,
    load_plugins,
)
from schedeval.benchmarks.taillard import (
    taillard_flow_shop,
    taillard_job_shop,
    taillard_job_shop_seeded,
    taillard_open_shop,
)
from schedeval.benchmarks.wfcommons import read_wfcommons

__all__ = [
    "PLUGIN_GROUP",
    "FamilyInfo",
    "FamilyRegistry",
    "Generator",
    "build_catalog",
    "catalogs",
    "default_registry",
    "demirkol_job_shop",
    "features",
    "generate",
    "iter_alibaba_batch",
    "load_directory",
    "load_instance",
    "load_plugins",
    "materialize",
    "parse_alibaba_task_name",
    "read_pegasus_dax",
    "read_wfcommons",
    "taillard_flow_shop",
    "taillard_job_shop",
    "taillard_job_shop_seeded",
    "taillard_open_shop",
    "three_tier_platform",
]
