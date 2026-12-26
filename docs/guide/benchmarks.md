# Benchmarks

DispatchAtlas provides problems in four ways: **families** generate them from
parameters and a seed, **published suites** rebuild or read the instances of
the literature, **file readers** load single instances, and **catalogs** write
named sets of generated instances to disk. The
[benchmark catalogue](../catalogue/benchmarks.md) lists everything that is
registered, with every parameter and source. The
[data sources](../catalogue/sources.md) page says where the benchmark data that the
library reads or restates come from, and which version and terms of use each source
states.

## Families

A benchmark family is a parameterised generator. Equal parameters and seed
give the same problem, identified by an id that records both:

```python
from dispatchatlas.benchmarks import default_registry, generate

problem = generate("flow-shop", seed=7, jobs=10, machines=5)
print(problem.id)  # flow-shop-10x5-7

registry = default_registry()
print(registry.ids())
print(dict(registry.info("rcpsp").parameters))
```

```bash
dispatchatlas benchmarks list
dispatchatlas benchmarks show rcpsp
dispatchatlas benchmarks generate rcpsp --seed 3 --set activities=30 --set resource_strength=0.3 --output rcpsp.json
```

The built-in families cover:

- **Shops**: `flow-shop`, `job-shop`, `open-shop`, `flexible-job-shop`, and
  `hybrid-flow-shop`. Processing times follow Taillard (1993), integers drawn
  uniformly from `[1, 99]` by default. Due dates and weights, when asked for,
  follow the weighted-tardiness benchmark of Singer and Pinedo (1998).
  `taillard-job-shop-seeded` draws job shops by Taillard's generator from
  seeds that he did not publish.
- **Parallel machines**: `parallel-machines`, unrelated machines with optional
  sequence-dependent setups, release dates, and due dates, after Vallada and
  Ruiz (2011).
- **Projects**: `rcpsp` and `multi-mode-rcpsp`, networks and resources drawn
  as ProGen draws them (Kolisch, Sprecher and Drexl 1995), from the network
  complexity, resource factor, and resource strength.
- **Task graphs**: `workflow`, the random task graphs on heterogeneous
  processors behind the HEFT experiments (Topcuoglu, Hariri and Wu 2002), with
  a set communication-to-computation ratio.
- **Continuum**: `continuum-offloading`, `continuum-workflow`, and
  `continuum-pipeline` place the tasks of applications issued by devices on
  device, edge, fog, and cloud nodes (see below).

Every family names its instances `<family>-<size>-<seed>`, with the
parameters that set the instance apart inserted before the seed, as in
`rcpsp-30x4-nc1.5-rf0.5-rs0.3-7`, and records its parameters and seed in the
problem's metadata. The docstring of each family
module states exactly what it draws and where it departs from its source.

### The edge-fog-cloud continuum

The continuum families model placement as a decision. A platform
(`three_tier_platform`) holds devices that issue work and edge, fog, and cloud
nodes of growing speed and distance. A node is a resource whose capacity is
its number of cores, and a network joins the tiers. Every compute task has one
mode per node it may run on, with duration `work / speed` on one core. Each
application starts and ends on its device, through zero-duration source and
sink tasks, so offloading pays the upload and the download. Nodes and links
carry power, price, latency, and bandwidth, so `makespan`,
`mean_response_time`, `energy`, and `cost` all measure consequences of
placement, and trade off against each other.

The default hardware and link parameters are illustrative orders of
magnitude, chosen so that no tier is best on every objective. They are not
measurements: override them (`NodeSpec`, `Link`) for any study that depends on
their values. The building blocks are public, so other workloads can use the
same model:

```python
from dispatchatlas.benchmarks.continuum import (
    Application,
    NodeSpec,
    build_problem,
    three_tier_platform,
)

fast_cloud = NodeSpec(cores=16, speed=6.0, idle_power=60.0, busy_power=300.0)
platform = three_tier_platform(devices=2, cloud=2, nodes={"cloud": fast_cloud})
request = Application("a0", "device-0", release=0.0, work=(2.0,), upload=(1.5,), download=(0.1,))
problem = build_problem("one-request", platform, [request], due_factor=2.0)
```

`azure_platform` builds a platform of any number of nodes from the share of
the nodes in each tier, with the cores and links of Azure machines that two
published testbeds report (Tuli, Casale and Jennings 2021 and Tuli et al. 2022).
The speed of a core doubles from tier to tier, which is a choice and not a
measurement, and the argument `hardware` takes other values. The reference states which values the sources print and which
follow from a rule. `balanced_node_count` gives the number of nodes at which the
throughput of a platform equals the average parallelism of a workflow, and
`restrict_eligibility` limits every task to a random part of the nodes:

```python
from dispatchatlas.benchmarks.continuum import azure_platform, tier_counts

shares = {"device": 0.6, "fog": 0.3, "cloud": 0.1}
print(tier_counts(20, shares))  # {'device': 12, 'fog': 6, 'cloud': 2}
platform = azure_platform(20, shares)
```

### Workloads read onto a platform

Three readers map workloads that others publish onto such a platform. Each
turns a task of the workload into a task with one mode per eligible node,
which holds one core of that node for `work / speed` seconds. `tiers` names
the tiers whose nodes are eligible, every tier except the devices by default.

The three readers check their arguments in one way. A source that is a path
is a string or an `os.PathLike` object whose path is text. `tiers` is a
sequence such as a list, never a single string, that names each tier once,
and every tier it names has a node. The problems have no due dates, so an
objective that needs them is refused. A value that is refused raises
`ConfigError`, the source included. A source whose content is refused raises
`SerializationError`: `read_wfcommons` and `read_pegasus_dax` name the file
in the message, and `iter_alibaba_batch` names the row.

A number in a DAX file or in the table of the trace is written in ASCII
digits with an optional minus sign, fraction, and exponent. A WfFormat file
holds JSON numbers, which have that form under two more rules: a digit
stands on both sides of the decimal point, and the whole part has no leading
zero. So `.5`, `5.`, and `007` are numbers to `read_pegasus_dax` and
`iter_alibaba_batch` and not to `read_wfcommons`, while `nan`, `inf`,
`1_000`, and `+1.5` are numbers to none of the three. White space around a
number follows each format: JSON and the attributes of a DAX file allow it,
and a field of the table does not.

`read_wfcommons` reads a recorded execution of a real scientific workflow in
the WfCommons format (Coleman et al. 2022). The recorded runtime of a task is
its work, and every parent-child pair becomes a dependency that carries the
bytes of the files the parent writes and the child reads. A problem read from
a file takes the file name without its extension as its id, and a parsed
document takes its instance `name`. Either way the `name` is kept in the
problem's metadata, and `problem_id` sets another id:

```python
from dispatchatlas.benchmarks import read_wfcommons, three_tier_platform

recorded = read_wfcommons("workflow-run-001.json", three_tier_platform())
print(recorded.id)  # workflow-run-001
```

Instances of one collection can share a `name`, and then only the file names
tell them apart. A document that contradicts itself is refused, for example
one that lists a task or an execution entry twice.

`read_pegasus_dax` reads a Pegasus DAX file (Deelman et al. 2015), the XML
format of the synthetic Montage, CyberShake, Epigenomics, LIGO Inspiral, and
SIPHT workflows of Bharathi et al. (2008) and Juve et al. (2013). Every job
becomes a task whose `runtime` is its work, and every parent-child pair
becomes a dependency that carries the sizes the parent gives the files it
writes and the child reads. The problem is named as `read_wfcommons` names
one read from a file: after the file, or else after the `name` of the
workflow, unless `problem_id` sets another id. A file that is not UTF-8 text,
or that has a document type or entity declaration, a negative runtime, or a
negative size, is refused:

```python
from dispatchatlas.benchmarks import read_pegasus_dax, three_tier_platform

montage = read_pegasus_dax("Montage_25.xml", three_tier_platform())
print(montage.id)  # Montage_25
```

`fetch_workflowsim` downloads such files from the public repository of WorkflowSim
(Chen and Deelman 2012) at one commit. It compares the size and the SHA-256 digest
of each file with a table in the library before the file takes its name, and keeps a
file that is already there and correct. `verify_workflowsim` checks a folder against
the same table and returns one sentence for every difference:

```python
from dispatchatlas.benchmarks import fetch_workflowsim, verify_workflowsim

names = ["Montage_25.xml", "CyberShake_30.xml"]
paths = fetch_workflowsim("workflowsim/config/dax", names)
print(verify_workflowsim("workflowsim/config/dax", names))  # []
```

Without names both functions take all 22 files, 13.8 megabytes. The package holds no
copy of a file. The [data sources](../catalogue/sources.md#workflowsim-files) page
lists the files and what the repository states about its licence. One of the files,
`Epigenomics_997.xml`, holds negative sizes, and `read_pegasus_dax` refuses it.

`iter_alibaba_batch` reads the batch jobs of the Alibaba 2018 cluster trace
(Alibaba Group 2018 and Guo et al. 2019), from the table `batch_task.csv` that
you download from the trace's repository. It reads the table as a stream, one
job at a time, so the table never has to fit in memory. It decodes the task
graph of each job from its task names (Tian, Zheng and Wang 2019) and yields
one problem per job:

```python
from collections import Counter

from dispatchatlas.benchmarks import iter_alibaba_batch, three_tier_platform

skipped = Counter()
jobs = iter_alibaba_batch(
    "batch_task.csv",
    three_tier_platform(),
    min_tasks=5,
    max_tasks=50,
    on_skip=lambda job, reason: skipped.update([reason]),
)
for problem in jobs:
    print(problem.id, problem.size, problem.metadata["arrival"])
print(skipped)
```

`work` chooses how the work of a task is derived from its recorded times. By
default it is the task's recorded span, `end_time - start_time`, and with
`work="core_seconds"` the core-seconds its instances request over that span.
The span is not a run time: the trace gives most dependent tasks the start
time of the tasks they depend on, so their span includes the time they
waited, and both rules overstate their work, twofold at the median along the
longest path of a job with dependencies. `work="after_dependencies"` takes
only the part of the span after the tasks a task depends on have ended, which
is an upper bound of its run time, and skips a job whose times contradict a
dependency:

```python
jobs = iter_alibaba_batch("batch_task.csv", three_tier_platform(), work="after_dependencies")
```

The trace records no data volumes, so every dependency carries the same
`edge_data`. A job is never completed with invented values: it is skipped
whole when one of its tasks did not terminate, lacks a start or end time, or
has a name whose dependencies cannot be decoded, and `on_skip` receives the
job name and a reason code, so the skipped jobs can be counted. A skipped job
arrived as well, and `on_start` receives the name and the first recorded task
start of every job that has one, read or skipped. The table has no submit time, so
these starts stand for the arrivals:

```python
from collections import deque

from dispatchatlas.online.arrival_gaps import arrival_gaps

starts = []
jobs = iter_alibaba_batch(
    "batch_task.csv",
    three_tier_platform(),
    on_start=lambda job, start: starts.append(start),
)
deque(jobs, maxlen=0)  # read the whole table and keep no problem
print(arrival_gaps(starts, windows=(300, 1800), grid=(0, 1, 2, 5)))
```

The reader relies on the rows of a job being consecutive, as they are in the
trace, and each problem takes the name of its job as its id. A path stays open
until the iteration ends or the returned generator is closed. The [reference of
the module](../api/benchmarks.md) states every rule.

### Generated workflow instances

`generate_workflow` generates a workflow instance of a requested size with a
WfChef recipe (Coleman, Casanova and Ferreira da Silva 2021), which repeats the
substructures of recorded executions of one application and draws runtimes and
file sizes from distributions fitted to them. It needs the `wfcommons` extra.
Equal arguments give equal bytes under equal versions of `wfcommons`, NumPy,
SciPy, and networkx, and `read_wfcommons` reads the document onto a platform:

```python
from dispatchatlas.benchmarks import generate_workflow, read_wfcommons
from dispatchatlas.benchmarks.continuum import AZURE_TIERS, azure_platform

generated = generate_workflow("Montage", 100, seed=1)
generated.save("instances/montage-100.json")
platform = azure_platform(20, {"device": 0.6, "fog": 0.3, "cloud": 0.1})
problem = read_wfcommons("instances/montage-100.json", platform, tiers=AZURE_TIERS)
```

## Taillard's instances

Taillard (1993) defined his 120 flow-shop, 80 job-shop, and 60 open-shop
instances by a portable random number generator and one or two seeds per
instance. DispatchAtlas implements that generator and carries the published
seed tables, so every instance is rebuilt offline and identical to the
published data:

```python
from dispatchatlas.benchmarks import taillard_flow_shop, taillard_job_shop, taillard_open_shop

ta001 = taillard_flow_shop("ta001")  # 20 jobs, 5 machines, permutation flow shop
ta01 = taillard_job_shop("ta01")  # 15 jobs, 15 machines
tai4x4 = taillard_open_shop("tai4x4-1")  # 4 jobs, 4 machines
```

The open-shop suite also records the bounds published with its seeds. With
the `exact` extra installed, CP-SAT proves the published optimum of
`tai4x4-1`:

```python
from dispatchatlas.benchmarks import suites
from dispatchatlas.solvers import solve

print(solve(ta001, "neh").value)  # 1286.0
result = solve(tai4x4, "cp-sat", time_limit=30)
print(result.status, result.value)  # optimal 193.0
bound = suites.suite("taillard-open-shop").bounds["tai4x4-1"]
print(bound.lower, bound.upper, bound.optimal)  # 186 193 True
```

## Demirkol's instances and dated bounds

Demirkol, Mehta and Uzsoy (1998) published 80 job shops, `dmu01` to `dmu80`, of 20 to 50
jobs on 15 or 20 machines. They are data, not generator output, so the package ships the
files, checks each instance against a stored route digest when it loads, and reads them
offline:

```python
from dispatchatlas.benchmarks import demirkol_job_shop, suites

dmu41 = demirkol_job_shop("dmu41")  # 20 jobs, 15 machines, two machine sets
same = suites.load("demirkol-job-shop", "dmu41")
```

`dispatchatlas.benchmarks.bound_lists` records two dated lists of best-known bounds for
`ta01` to `ta80` and `dmu01` to `dmu80`, each as it stood on its date. They stay separate:
`listed_bounds` returns the bounds of one list, and `best_known` returns the tighter upper
and lower bound of the two with the list that holds each, and the trivial lower bound of
the instance, the larger of the greatest machine load and the greatest job length:

```python
from dispatchatlas.benchmarks.bound_lists import best_known, upper_equals_trivial_lower_bound

known = best_known("taillard-job-shop")["ta73"]
print(known.upper, known.upper_sources, known.trivial_lower)
print(upper_equals_trivial_lower_bound("taillard-job-shop", "ta73"))
```

`dispatchatlas.benchmarks.published_results` holds the makespans that three articles print for
their own methods, two averages on `ta01` to `ta50` and one best makespan on `dmu66` to `dmu80`.
They were reached on other machines and under other stop rules, so they serve for orientation
and not for a test:

```python
from dispatchatlas.benchmarks.published_results import published_results

result = published_results("taillard-job-shop")["peng2015tabu"]
print(result.method, result.statistic, result.runs, result.makespans["ta21"])
```

## Published suites

`dispatchatlas.benchmarks.suites` describes each published instance set: its
instances, where they come from, the works that define them, and any bounds
published with them. Taillard's suites are **generated**, and Demirkol's are **bundled** with the package.
The OR-Library job
and flow shops, Brandimarte's flexible job shops, and the PSPLIB projects are
**file** suites: the library does not bundle their files, and reads them from
a directory where you downloaded them from the suite's source.

```python
from dispatchatlas.benchmarks import suites

ta002 = suites.load("taillard-flow-shop", "ta002")
ft06 = suites.load("orlib-job-shop", "ft06", directory="downloads/orlib")
```

```bash
dispatchatlas suites list
dispatchatlas suites show psplib-j30        # instances, source, and the files to download
dispatchatlas suites load orlib-job-shop ft06 --directory downloads/orlib --output ft06.json
```

The directory is searched recursively for the file each instance needs, so
the downloaded archives can be extracted as they are.

## File formats

`load_instance(path, format=...)` reads one instance file with the reader of
its format. The `.fjs`, `.sm`, and `.mm` extensions imply their format.
OR-Library files, usually `.txt`, need `format`, and files holding many
instances need `instance`:

```python
from dispatchatlas.benchmarks import load_instance

ft06 = load_instance("jobshop1.txt", format="orlib-job-shop", instance="ft06")
mk01 = load_instance("Mk01.fjs")
j301 = load_instance("j301_1.sm")
```

Every reader builds its problem with the same builders as the generated
families, so a read instance and a generated one have the same structure, and a
malformed file raises `SerializationError` naming the file and the offending
value. PSPLIB instances drop their dummy source and sink. A nonrenewable
resource that can constrain a schedule is refused, since the model has
renewable resources only.

## Catalogs

A catalog is a named, declarative list of family settings, each with an
instance count. `build_catalog` generates every instance, deriving each seed
from one root seed with `derive_seed` under the namespace
`<catalog>/<entry>` and the instance index, so an instance never depends on
the entries listed before it. `materialize` writes a set of problems as
`problems/<id>.json` with a `manifest.json` that records each file's SHA-256
digest, family, parameters, and seed. Nothing in either depends on the clock
or the machine, so writing the same problems twice gives identical bytes.
`load_directory` reads them back and checks every file against its digest.

```bash
dispatchatlas catalogs list
dispatchatlas catalogs build trial --output instances/trial --seed 1
```

```python
from dispatchatlas.benchmarks import build_catalog, load_directory, materialize

problems = build_catalog("continuum", seed=1)
materialize(problems, "instances/continuum")
again = load_directory("instances/continuum")
```

An experiment reads a written catalog as a `directory` source, or builds a
catalog itself as a `catalog` source (see [Experiments](experiments.md)).

An `ArtifactManifest` covers generated files of any other kind, such as
workflow documents and traces. It records the kind, parameters, seeds,
software versions, and SHA-256 digest of each file, and `verify_files` returns
one sentence for each file that is missing or differs. `generator_versions`
takes the names of further packages whose versions determine the files:

```python
from dispatchatlas.benchmarks import ArtifactManifest, verify_files
from dispatchatlas.benchmarks.manifest import generator_versions

manifest = ArtifactManifest(generator_versions(["wfcommons", "scipy", "networkx"]))
manifest.add(
    "montage-100",
    "workflow",
    file="montage-100.json",
    sha256=generated.digest,
    parameters={"recipe": "Montage", "size": 100},
    seeds={"workflow": 1},
)
manifest.write("instances/manifest.json")
assert verify_files(manifest, "instances") == []
```

## Instance features

`features(problem)` summarises a problem as numbers that describe its size,
structure, flexibility, resources, communication, and timing, so instance sets
can be compared, stratified, and related to solver performance. Each feature
is a deterministic function of the problem alone, and the
[catalogue](../catalogue/benchmarks.md#instance-features) defines every one.

```python
from dispatchatlas.benchmarks import features, taillard_flow_shop

values = features(taillard_flow_shop("ta001"))
print(values["critical_path"], values["parallelism"], values["area_bound"])
```

## Adding families

A family is a dataclass whose fields are its parameters and whose
`generate(seed)` method returns a problem. Other packages register families
through the `dispatchatlas.benchmarks` entry-point group, as
[Extending](../extending.md#a-benchmark-family) shows.
