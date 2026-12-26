# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Python 3.15 joins the tested versions. The tests with the `exact` extra run
  on Python 3.14, the newest version for which OR-Tools 9.15 has wheels.
- `EventHeft`, a planner of the online loop: HEFT re-run on every uncommitted
  task at every decision point. On one arrival with free planning it commits
  where the `heft` solver plans. `PlanningContext.upward_ranks` gives a planner
  the ranks, computed before the first pass.
- `semi-greedy-genetic-algorithm`, the genetic search of SG-NSGA-II (Karami,
  Azizi and Ahmadizar 2024) for one objective: task orders listed by precedence
  level, a first population drawn by a roulette wheel on upward ranks, and the
  mode left to the schedule builder. Its description lists what the source
  leaves open and how it is settled.
- `generate_workflow` generates WfCommons workflow instances of a requested size
  from the WfChef recipes and a seed. Equal arguments give equal bytes under
  equal versions of `wfcommons`, NumPy, SciPy and networkx. The new extra
  `wfcommons` installs the recipes.
- `azure_platform` builds a continuum platform of any number of nodes with the
  cores and links of Azure machines from two published testbeds, and with
  speeds per core that double from tier to tier unless the caller gives other
  hardware. `tier_counts`, `equivalent_cores`, `average_parallelism`,
  `balanced_node_count` and `restrict_eligibility` size a platform for a
  workflow and limit where its tasks may run.
- `ArtifactManifest` records generated files of any kind with their parameters,
  seeds, software versions and SHA-256 digests, and `verify_files` checks them.
- `dispatchatlas.online.failures` draws failures and repairs from one
  availability model per tier, with every node in its long-run state at time
  zero. `failure_intensity` sets the expected number of failures in a window,
  `inject_failures` adds failures at given times, and `failure_prone_trace`
  combines them with Poisson arrivals. `FAILURE_TRACE_ARCHIVE` holds four
  published pairs of laws.
- `poisson_arrivals_at_load`, `submitted_arrivals_at_load` and `times_at_rate`
  bring generated and recorded arrivals to an offered load, and `as_workflow`
  keeps all tasks of a problem in one workflow. `Exponential`, `Weibull` and
  `LogNormal` draw from their equilibrium laws with `sample_equilibrium`.
- `down_intervals` gives the outages of each node of a trace, and
  `is_initial_outage` tells a node that starts down from a failure of the run.
- `PassRule`, an option of `run_online` that opens a pass only at arrivals, at
  failures of nodes that run or hold planned tasks, and at repairs outside given
  tiers. Without it every event opens a pass, and records are unchanged.
- `makespan_bounds`, three lower bounds on the makespan from the critical path
  and the platform's throughput, `platform_throughput`, and
  `attainable_improvement`, in `dispatchatlas.solvers.lower_bounds`.
- `response_bounds`, two lower bounds on the mean response time of chosen
  workflows of a trace, and `clairvoyant_heft`, HEFT on a trace whose arrivals
  and outages are all known.
- `dispatchatlas.online.trace_analysis`, measures of a trace from one run:
  decision points, the plans that fit in a planning window, starts, failures,
  down time, and utilisation. `RecordingPlanner` keeps the plans of any planner.
- `event_mix`, `work_shares` and `realised_ccr`, in
  `dispatchatlas.online.trace_analysis`, read a run: the events by kind and tier
  with those that open a pass, the share of the finished work of each tier, and
  the communication-to-computation ratio on the placement of the run, split into
  a data part and a latency part.
- `arrival_gaps`, in the new module `dispatchatlas.online.arrival_gaps`, gives the
  dispersion index of the arrivals in windows of given lengths and the discrete
  hazard of the gaps between them, each beside its value for a Poisson process
  whose times are cut to whole units.
- `iter_alibaba_batch` takes `on_start`, which receives the name and the first
  recorded task start of every job that has one, read or skipped. Calls without
  it are unchanged.
- `dispatchatlas.online.readings` reads finished runs of the online loop:
  `over_budget_passes`, `answered_starts`, `reference_recovery` with
  `restricted_mean_recovery` and `restricted_mean_recovery_difference`,
  `pass_costs` and `pass_cost_share`.
- `paired_contrast` and `contrast_family`, in the new module
  `dispatchatlas.analysis.stats.contrasts`, read paired differences from their
  signed-rank interval against a margin as above-margin, direction, equivalence,
  opposite or inconclusive. The intervals of a family share its level by
  Bonferroni's inequality, and p-values adjusted by Holm's correction stand
  beside them. `group_median_interval` does the same over one median per
  problem instance.
- `fetch_workflowsim` downloads the Pegasus DAX files of the WorkflowSim
  repository at one commit and checks the size and SHA-256 digest of each before
  it is written, and `verify_workflowsim` checks a folder of them. The new module
  `dispatchatlas.benchmarks.workflowsim` holds the table of the 22 files and what
  the repository states about its licence. The package holds no copy of a file.
- `published_results`, in the new module `dispatchatlas.benchmarks.published_results`,
  gives the makespans that three articles print for their own methods on ta01 to ta50
  and dmu66 to dmu80, each with the statistic, the number of runs and the table.
- The documentation has a page on data sources: the benchmark data that the
  library reads or restates, where they come from, and the version and terms of
  use that each source states.

### Changed

- `upward_ranks` and the validation of a problem's network count the links that
  join two tasks' locations instead of visiting every pair of locations. A
  workflow of 5,000 tasks on 500 nodes is read in under a minute, and its ranks
  take under a second. Values are unchanged.
- What the library called a campaign is now called an experiment, in code, in files,
  in keys and in messages. The module of the machine's processes is
  `dispatchatlas.processes.snapshot` and its function is `list_processes`. Other names
  follow the terms of the field in the same way. A dated compilation of bounds is a
  bound list. The shape that a solver requires of a problem is a structure. A planning
  pass that an event overtook is interrupted. The size of a swarm is `swarm_size`. The
  ledger of a result folder is its inventory, and the verdict of a replay is its
  outcome. A key that takes a new uniform value is resampled. The repeat calls that keep
  idle processors busy are a background load, and the state of the learning dispatchers
  has bins. Code and pickles that use an old name, and the result folders of version
  0.1.0, do not work with this version. Experiment files, problems, schedules and
  results of version 0.1.0 that hold none of the old words stay valid. The table gives
  the old and the new names.

  | Version 0.1.0 | New name |
  | --- | --- |
  | the package `dispatchatlas.campaigns` and its modules | `dispatchatlas.experiments`, with the same module names |
  | the module `dispatchatlas.cli.campaign` | `dispatchatlas.cli.experiment` |
  | the module `dispatchatlas.processes.snapshots` | `dispatchatlas.processes.snapshot` |
  | the class `Campaign` | `Experiment` |
  | the class `CampaignPower` | `ExperimentPower` |
  | `load_campaign`, `loads_campaign` | `load_experiment`, `loads_experiment` |
  | `campaign_from_dict`, `campaign_to_dict` | `experiment_from_dict`, `experiment_to_dict` |
  | `check_campaign`, `read_campaign` | `check_experiment`, `read_experiment` |
  | `campaign_directory` | `experiment_directory` |
  | `paired_campaign_power` | `paired_experiment_power` |
  | the function `snapshot` | `list_processes` |
  | the constants `CAMPAIGN_FILE`, `CAMPAIGN_SCHEMA` | `EXPERIMENT_FILE`, `EXPERIMENT_SCHEMA` |
  | the keyword `campaign` of `plan`, `prepare`, `check_compatibility`, `estimate`, `run`, `replay`, `campaign_to_dict` and `Store.open` | `experiment` |
  | the keyword `campaign_id` of `campaign_directory` | `experiment_id` |
  | the keyword `campaign_directory` of `write_bundle` | `experiment_directory` |
  | the attribute `campaign` of `Dataset` | `experiment` |
  | the field `campaign` of `Plan`, `Prepared`, `RunRecord`, `FailureRecord`, `SessionRecord`, `RunSummary`, `CheckReport`, `ReplayReport` and `Summary` | `experiment` |
  | the method id `paired-campaign-power` | `paired-experiment-power` |
  | the command `dispatchatlas campaign` | `dispatchatlas experiment` |
  | the file `campaign.json` of a result folder | `experiment.json` |
  | the schema `dispatchatlas.campaign/1` | `dispatchatlas.experiment/1` |
  | the key `campaign` in every written file and in the output with `--json` | `experiment` |
  | the limitation topic `campaign` of an analysis | `experiment` |
  | the loggers `dispatchatlas.campaigns` and below | `dispatchatlas.experiments` and below |
  | `examples/campaigns/`, `examples/campaign_analysis.py` | `examples/experiments/`, `examples/experiment_analysis.py` |
  | the bibliography file `campaigns.toml` in the package | `experiments.toml` |
  | the documentation pages `guide/campaigns` and `api/campaigns` | `guide/experiments` and `api/experiments` |
  | the module `dispatchatlas.benchmarks.compilations` | `dispatchatlas.benchmarks.bound_lists` |
  | the classes `Compilation`, `CompiledBound` | `BoundList`, `ListedBound` |
  | the functions `compilations`, `compilation_bounds` | `bound_lists`, `listed_bounds` |
  | the keyword `compilation` of `compilation_bounds`, the field `compilation` of `CompiledBound` | `bound_list` |
  | the data folder `bounds/compilations` in the package, the table `compilation` of its files | `bounds/lists`, `bound_list` |
  | the constant `SHAPES` | `PROBLEM_STRUCTURES` |
  | the attribute `shapes` of `Problem`, the field `shape` of `SolverInfo` | `structures`, `structure` |
  | the keys `shape`, `shape_description` in the output of `solvers` with `--json` | `structure`, `structure_description` |
  | `PassOutcome.OVERTAKEN`, the outcome `overtaken` of a pass row | `PassOutcome.INTERRUPTED`, `interrupted` |
  | the parameter `population_size` of the swarm methods, `particle-swarm-optimization` and `clpso` | `swarm_size` |
  | the attribute `minimum_population` of `SwarmMethod` | `minimum_size` |
  | the function `initial_population` of `dispatchatlas.solvers.continuous.core` | `initial_points` |
  | the class `Member` of `dispatchatlas.solvers.learning.hyper_heuristic` | `Individual` |
  | the extras `elite_members`, `mutant_members` of `shop-brkga` | `elite_individuals`, `mutant_individuals` |
  | the extra `decode_share` of the job-shop solvers | `decoding_share` |
  | the finding code `records-set-aside`, the count `set_aside` of a check | `records-out-of-place`, `out_of_place` |
  | the class `Ledger`, the method `ledger` of `Store`, the keyword `ledger` of its methods | `Inventory`, `inventory`, `inventory` |
  | the class `Verdict` | `ReplayOutcome` |
  | the field `verdict` of `ReplayEntry`, the keyword `verdict` of `ReplayReport.count` | `outcome` |
  | the key `verdict` in the output of `experiment replay` with `--json` | `outcome` |
  | the lines `verdicts` of `experiment replay` and `verdict` of `check` | `outcomes`, `outcome` |
  | the key move `"redraw"`, a value of `KEY_MOVES` and of the parameter `key_move` | `"resample"` |
  | the parameter `stage_buckets` of `q-learning-dispatching` and `sarsa-dispatching`, and of `Agent` and `observe` in their module | `stage_bins` |
  | the constant `READY_BUCKETS` of `dispatchatlas.solvers.learning.temporal_difference` | `READY_BINS` |
  | the keyword `replan` of `check_campaign` | `compare_plan` |
  | the option `--no-replan` of `campaign check` | `--no-compare-plan` |
  | the finding codes `recipe-missing`, `recipe-unreadable`, `recipe-altered` | `experiment-missing`, `experiment-unreadable`, `experiment-altered` |
  | the keywords `ballast`, `ballast_seed` of `run_calls` and `process_run_batch` | `background_load`, `background_seed` |
  | the field `ballast` of `CallFacts`, with its key in a row and in an error record | `background` |
  | the fields `ballast_runs`, `ballast` of `CallReport`, with their keys in `<rows stem>.report.json` | `background_runs`, `background` |
  | the file `<rows stem>.ballast.jsonl` | `<rows stem>.background.jsonl` |

  The other finding codes that remain keep their names. The schema numbers of plans and
  records, and the versions of a bundle manifest and of the record of an online run, stay
  as they are, so a number does not tell a file of version 0.1.0 from one of this
  version. Seeds do not depend on the changed names. Config hashes and run ids do not
  either, unless an experiment gives a swarm method its size or gives `key_move` or
  `stage_bins`, because the name and the value of a given parameter are part of the
  configuration. The digest of a whole plan or record depends on the names, because the
  key is part of the document. A rows file that `run_calls` of version 0.1.0 wrote can
  be resumed. Its finished rows keep the key `ballast`, and the new rows have
  `background`. `dispatchatlas.tuning.Experiment`, one run of a race, is another class
  and keeps its name.
- The readers of plans, run records, failure records and session records require
  every field they read, and refuse a file that lacks one. The two fields that the
  library writes only when they apply stay optional: `bounds` of an outcome and
  `time_cap` of a provenance block. `RunRecord.identity_hash`,
  `FailureRecord.solve_started` and `SessionRecord.plan_digest` have no default. The
  comparison of two sessions counts an entry that only one of them states as a
  difference, and `experiment check` lists an entry that `plan.json` lacks under
  `plan-entries-differ`. Two finding codes, `records-without-identity-hash` and
  `sessions-fields-unstated`, and the limitation topic `clock` of an analysis named
  records that lack a field, and are removed.
- `run` and `experiment run` refuse a directory that holds results and gives no
  configuration that can be read. The config hash of `plan.json` decides when
  `experiment.json` is missing or cannot be read. A result folder of version 0.1.0 is
  such a directory. It needs another output directory, or `--fresh`, which discards its
  results and leaves its file `campaign.json` in place.

### Fixed

- The package ships the notices of the data it holds. The notice of OR-Library is
  `LICENSES/OR-Library.txt`. The notes beside the job shops of Demirkol, Mehta and
  Uzsoy and beside the bounds of the ScheduleOpt collection link the text of their
  licence, CC BY-SA 4.0.
- `upward_ranks` averages the communication cost of an edge over pairs of modes
  at two different locations, as HEFT's source defines it. It also averaged the
  zero cost of pairs on one resource, which understated communication. `heft`
  now reproduces the ranks, order and schedule of the paper's 10-task example.
  Every solver that reads upward ranks may return other schedules on problems
  with a network. This change leaves problems without a network as they were.
- `upward_ranks` rounds to nine decimals, so ranks that are equal but reached by
  different sums tie, and the task index decides as documented.
- In the online loop a pass that takes no time is adopted at its decision point,
  before any answer. Under free planning the dispatcher used to start some ready
  tasks first, so a planner's runs were not purely its own.
- `ensure_shared_reference_points` refuses reports whose objectives are normalised
  by different ideal and nadir points, as documented. It accepted them when the
  reference point was fixed, although their hypervolumes are on different scales.
- A run's progress reports leave at most once per interval, as documented. The
  reporting thread could send one right after the search had sent its own.
- The record of a call that passes its time limit says in `last_line` whether the
  child wrote its reply. It always said yes.
- `experiment check` and the `budget` limitation of an analysis compare a run
  under a time cap with its cap. They compared it with the time limit of its
  protocol only, so a run that passed its cap was not reported.
- The index page of an analysis bundle states how a run killed at its hard limit
  is scored under `timeout_score = "incumbent"`. It named the worst value only.
- A convergence curve ends at the largest budget any run spent. Rounding could
  place its last point just below, so what a run found at its last evaluation
  was missing.

## [0.1.0] - 2026-12-16

### Added

- `exact_relative_deviation(value, reference)` gives the relative percentage
  deviation of an integer value from a positive integer reference as an exact
  `Fraction`, and `exact_median(values)` the exact median of such fractions,
  so paired differences of medians carry no rounding and equal medians differ
  by exactly zero.
- `spearman_correlation(first, second)`, in the new module
  `dispatchatlas.analysis.stats.correlation`, gives Spearman's rank
  correlation with midranks, or `None` when either sample is constant.
- `median_range(values)` gives the median, minimum and maximum of a sequence
  of values, and `pooled_median(samples)` the median of several samples
  pooled into one (`dispatchatlas.analysis.stats.location`).
- `paired_campaign_power(references, shift, sd, margin=..., runs=...)`
  simulates a paired campaign on the integer grid of its references and
  returns the shares of families whose exact one-sided signed-rank test with
  Pratt's zeros rejects, unadjusted and after Holm's correction over the
  families, that support a difference of at least the margin, and whose
  two one-sided signed-rank tests find equivalence within it.
- Every pass row of an online run records `over_budget`, whether the pass
  exceeded its budget (its charge is then the budget's seconds, or its own
  charge under a budget without seconds, its measured `wall` beside it), and
  the summary counts them in `over_budget`. An overrun that a later event
  overtakes is relabelled `overtaken`, and its `over_budget` keeps the
  verdict.
- `exact=True` on `wilcoxon_signed_rank`, `signed_rank_interval` and
  `tost_signed_rank` keeps the exact (or exact conditional) null above
  `WILCOXON_EXACT_LIMIT` non-zero pairs, computed in floating-point
  probabilities. The default is `exact=False`.
- `PlanningContext.decode(plan)` builds a plan as `evaluate` does, at the
  same cost, and returns the plan as built: the serial scheme's placement
  order and the node each negative mode took, for a planner that holds the
  builder's choices as named nodes.
- `run_online(..., start="plan")`, the static start: the first pass is
  computed before any answer and adopted at its decision time whatever its
  charge, which is recorded. `config["start"]` records the start of every run.
- `PlanningContext.evaluate` records an evaluation that improves the pass's
  best in `context.anytime`, so an anytime curve holds every improvement of
  the pass.
- A scheduling data model: tasks with alternative modes, renewable resources
  of any capacity, dependencies with time lags and network transfers, release
  times, due dates, hard deadlines, sequence-dependent setups, and permutation
  schedules. Problems are validated when built, and `check_schedule` checks
  any schedule against every constraint.
- An objective registry with makespan, completion, flow, response, tardiness,
  lateness, energy, and cost objectives, open to plugins.
- Benchmark families for shop, parallel-machine, project, task-graph, and
  edge-fog-cloud continuum problems. Taillard's suites are rebuilt from their
  published seeds. Readers cover OR-Library, FJS, PSPLIB, WfCommons, and Pegasus
  DAX files. A streaming reader for the batch jobs of the Alibaba 2018 cluster
  trace decodes each job's task graph and reports every job it skips with a
  reason. Instance catalogs come with SHA-256 manifests, among them the built-in
  catalog `trial` (`dispatchatlas catalogs build trial`, `catalog = "trial"` in a
  campaign file), whose instances' seeds derive from the catalog's name.
  Descriptive instance features are computed for every instance.
- Three of the readers map a workload onto a continuum platform:
  `read_wfcommons` for WfFormat 1.4, 1.5, and 1.6 instances,
  `read_pegasus_dax` for Pegasus DAX files, and `iter_alibaba_batch` for the
  Alibaba trace. They choose nodes from the same `tiers` argument and refuse
  the same values of it, refuse an objective that needs due dates, and report
  every refused argument as a `ConfigError`, a source that is not a usable
  path included. A number in a DAX file or in the table of the trace is
  written in ASCII digits with an optional minus sign, fraction, and exponent. A
  WfFormat file holds JSON numbers, which also need a digit on both sides of the
  decimal point and a whole part without a leading zero. A problem read from one
  file is named after the file, without its extension, an empty `problem_id` is
  refused, and an error in the content of the file names the file.
- `read_wfcommons` names a parsed document after its instance name and keeps
  the instance name in the problem's metadata. A document that contradicts
  itself is refused: a task or an execution entry listed twice, an execution
  entry for a task the specification does not list, or a file in which a JSON
  object repeats a key.
- Solvers from dispatching rules, list scheduling, and constructive
  heuristics to local search, population and swarm methods, multi-objective
  evolutionary algorithms, learning methods, hyper-heuristics, exact CP-SAT,
  MILP, and enumeration solvers, and a matheuristic, all under one contract
  that enforces stop criteria and counts evaluations exactly. Solver and
  benchmark plugins are discovered through entry points.
- Campaigns described in TOML or JSON, with paired seeds, verified fair
  comparisons, worker processes with hard time limits and retries, one record
  per run, resumption, estimates, and replay.
- Campaigns count the processors their process is allowed to use, on Linux
  and on Windows, for `workers = "auto"`, for the warning about shared
  processors, and in the session record, which lists their indices. The
  execution key `affinity` pins each worker to a processor of its own, and
  `threads_per_worker` limits the threads of numerical libraries in every
  worker from the moment its process is created. A run record states the
  processor its worker was pinned to and how many runs were executing when
  it was handed over, and a plan notes a time limit that compares solvers
  with different thread counts, which it reads from the `threads` every
  solver holds and keeps in its solver entries. A pinned worker is created
  on its processor and reports it. A campaign that cannot be pinned is refused
  before it discards a record or creates its directory. `campaign run` and
  `campaign replay` take `--affinity`. The sequential backend, which has no
  workers, accepts neither a pinning nor a `threads_per_worker` other than 1.
- The hard limit of a run counts from the instant its worker states as the
  start of the solve. Until then the run is under the execution key
  `startup_limit`, 120 seconds by default, counted from the hand-over of the
  run, before a fresh worker exists. The expiry of this start-up limit is a
  recoverable failure of the kind `startup`, and the provenance of an attempt
  states the wait as `waited_seconds`. The supervisor never waits for a worker
  to start, so it enforces the limits of the other runs meanwhile. A run killed
  at its hard limit keeps, in its failure record, the last incumbent its search
  reported (`last_incumbent`) and the last one it found within its time limit
  (`limit_incumbent`). The record also says whether the solve had begun
  (`solve_started`). The analysis setting `timeout_score` scores such a run as
  the worst value or by the incumbent it held at its time limit, never by one
  found after it. The runs table says what every run is scored by, and the
  limitations count the killed runs, those that reported an incumbent after
  their time limit, and the runs that ended at the start-up limit. The reports
  of a run end with its solve and never hold back its result. A kill ends every
  process the solver started, on Windows through a job object for each worker,
  and a worker ends itself when its supervising process is gone.
- One clock per run: `dispatchatlas.core.clock` holds the origin of solver
  clocks, and the engine sets it at the start of every attempt, so the
  elapsed time and the time limit of every solver in a campaign cover what
  the solver does before its search starts, such as building an evaluator
  or a model. The same instant is the start of the hard limit and of the
  wall time, and the provenance of an attempt states it in the optional
  field `shared_clock`. What a solver does once in a process, such as
  importing a backend, the engine has it do before that instant, through
  the solver's optional `warm_up` method, so that it shortens the search of
  no run. A solver called outside a campaign counts from the instant it
  creates its clock.
- The engine compares what every completed attempt took with its budget and
  keeps what it notices in the optional field `notes` of the run record: a
  wall time beyond the time limit, a stop for the time limit well before
  it, an elapsed time its own clock contradicts, a trace whose times or
  evaluation counts are out of order or that ends at another value than the
  outcome, and an iterative solver that returns no trace, beside the claims
  of a solver that the checks of its result contradict. A result whose
  times are not finite numbers fails its attempt. The CPU seconds of an
  attempt include, on POSIX systems, the child processes the solver waited
  for. The runs table holds `time_limit`, `wall_seconds`,
  `overrun_seconds`, `cpu_share`, `concurrent`, `cpu`, and `attempts`. The
  limitations name the solvers whose completed runs passed their time limit by
  more than the analysis setting `overrun_tolerance` (`budget`). The limitations
  state the processor share and the concurrency the runs of a timed protocol
  executed under (`timing`). The limitations report records that do not all
  state a shared clock (`clock`). The limitations also count the failed runs by
  solver and kind of error, with what each kind means. A run of an iterative
  solver under a protocol whose only bound is its time limit is not replayed,
  whatever stopped it.
- Plans replicate what depends on the clock. The campaign key
  `replicate_timed` gives a solver declared deterministic every replicate
  under a protocol that sets a time limit, and a solver entry may carry its
  own `replicates`. Without the key, the plan notes the iterative solvers
  declared deterministic that run once under a time limit, and states those
  that are not iterative, which the clock ends only if they honour the time
  limit, in a conditional note that the planner logs as information. The
  campaign key
  `seed_namespace` separates the run seeds of campaigns that share a seed.
  The stop criteria state in the field `schedule` which clock a parameter
  schedule follows, `"deterministic"` or `"binding"`, and a solver that
  follows one, the swarm family included, records `schedule_clock` and
  `schedule_progress` in the extras of its result. Under a time limit with
  `"binding"`, a run of an iterative solver is not replayed. Each of these
  settings enters the config hash only when it is set to other than its
  default, so writing out a default changes no config hash, seed, or run id.
- `dispatchatlas.campaigns.fairness.assess_outcomes` compares the completed
  runs of a campaign with its plan: for each protocol, the stop reasons of
  the iterative solvers' runs, whether they diverge, the solvers whose runs
  took more wall time than the time limit allows, and the solvers of a
  conditional note whose runs the time limit ended. It counts an overrun by
  the rule of the engine's note on a run
  (`dispatchatlas.campaigns.execution.overran`), which the `budget`
  limitation of the analysis follows too. The analysis reports divergent
  stop reasons (`stop-reasons`), the notes of the plan on the analysed
  protocol, and the conditional notes that the outcomes confirm (`plan`) as
  limitations.
- `campaign validate --runs` lists every planned run with its id and seed
  before anything runs. A plan written over one of the same config hash
  names, in a warning, the runs that left it, the runs that entered it, the
  runs whose seed changed, and the fields of the solver entries that
  changed, and the session record keeps them (`plan_left`, `plan_entered`,
  `plan_reseeded`, `plan_solvers`) with the digest of the plan's run ids and
  seeds (`plan_digest`), which `plan.json` states as `runs_digest`. The
  session record is written before `plan.json` is replaced
  (`Store.plan_change`, then `Store.write_plan`). The manifest of an
  analysis bundle states the `runs_digest` of the analysed plan and, when
  the campaign sets them, `seed_namespace`, `replicate_timed`, and the
  solvers' own replicate counts (`solver_replicates`).
- A `processes` package for runs of caller-defined functions outside a
  campaign. `run_calls` runs every `Call` of a list in a child process of its
  own, started with the running interpreter on a processor of its own from an
  allowed set given as indices, a mask, or ranges, and appends the mapping
  each call returns as one JSON line to a rows file: UTF-8 without a
  byte-order mark, line feeds only, one `fsync` per row, one writer. A call is
  identified by a caller-defined key, which the rows file gives back through
  the caller's key function. A second invocation therefore skips the calls that
  have a row and refuses a torn last line with its line number and byte offset.
  `repair_rows` and `dispatchatlas processes rows-repair` move the torn bytes
  aside. A lock file held for the run refuses a second runner on the same rows
  file, a file holding a key twice is refused (`duplicate_keys`), and a resume
  whose stamp, worker count, or processors differ from the file's first
  invocation, recorded in a runs sidecar, is refused unless the caller allows
  it. A row holding a NaN, an infinity, or a value JSON has no form for is a
  failure that names the field. Every row carries the processor, the affinity
  mask the child read back after pinning itself and the one it inherited, the
  process id, and the thread limits. Every row also carries the peak working
  set, the times, the number of worker slots, and how many slots were busy when
  the call started and at the least during its life. An optional ballast mode
  keeps every slot busy with discarded repeat calls until the last real call
  ends. A call that raises, dies, returns something that is not a row, or passes
  its time limit is recorded in a sidecar file and never in the rows file. The
  record has a message cleared of file paths (with or without spaces) and a
  message and type cleared of caller-named words. Such a call is retried on the
  next invocation unless skipped. After a given number of failures the run stops
  at once, ends every child through its process group, writes its report,
  and raises `CallsStoppedError`. `interleaved` orders calls by a seeded
  shuffle, optionally class by class.
- Each child pins itself to its slot's processor first thing and refuses to
  run when the mask it reads back differs, which matters where the
  environment's `python` executable is a launcher that starts the real
  interpreter. Each slot has a kill-on-close process group, a Windows job
  object that a child enters before its first instruction and also joins by
  name, or a session on POSIX systems, so a dead runner takes its children
  with it and the end of a call ends what it started. The child sends its
  reply on a private copy of its standard output and points standard output
  at the children's log for good, so nothing the call or a helper prints,
  before or after the reply, can take the reply's place. The child entry,
  `python -m dispatchatlas.processes.child`, loads neither NumPy nor the
  solvers.
- Process tools without extra dependencies. They include a process snapshot with
  parent, executable, affinity mask, and start time (Toolhelp on Windows,
  `/proc` on Linux), and the descendants of a process. They also include the
  Python interpreters running on given processors (told by name or executable,
  so that a console script counts on Linux), `is_running`, and `end_process`.
  `launch_detached` serves a command that must outlive its shell (no window, its
  own process group, out of the caller's job where allowed). `watch` reports
  once per interval whether a runner is alive, its live children, other
  interpreters on its processors, the rows file's line count, and the available
  memory, and never restarts anything. On the command line these tools are
  `dispatchatlas processes launch | watch | list | end | rows-check | rows-repair`.
  The campaign engine's affinity, job-object, and memory primitives are the
  same ones.
- Provenance helpers: `git_state` can judge dirtiness within one folder of a
  checkout, `compare_trees` tells whether an installed package holds the
  same files with the same SHA-256 digests as a source tree (CRLF read as LF
  unless `normalize_newlines=False`, and the result records which), and
  `peak_memory_bytes` reads the peak memory of the process (the peak working
  set on Windows, `VmHWM` on Linux, `ru_maxrss` on macOS), and
  `available_memory_bytes` reads the available memory of the machine on
  Windows and Linux and returns `None` on macOS.
- Analysis of campaigns: rank tests, post-hoc tests, corrections, effect sizes
  with bootstrap intervals, Bayesian tests, power, relative deviation, and
  multi-objective indicators. The analysis gives tables in Markdown, CSV, and
  LaTeX, figures in SVG and TikZ, and a byte-reproducible bundle with a
  manifest.
- `dispatchatlas campaign check DIR` and
  `dispatchatlas.campaigns.check_campaign` check a campaign directory before
  its results are used, and write nothing. The report lists findings, each
  with a code, a severity (`blocking`, `limitation`, or `note`), a message,
  the items concerned, and the protocol when it concerns one. The findings
  include a campaign file that is missing or no longer matches its config hash,
  and a plan whose runs name a problem, a solver, or a protocol it does not
  list. They also include a plan of another config hash and a plan that differs
  from the plan the last session executed. A plan that differs in any field from
  the plan the stored campaign gives when it is planned again is a finding, with
  each difference naming its field. Derived entries of the plan file that its
  own plan does not give are listed as a note. Further findings are planned runs
  without a record and without a failed attempt, runs whose failures the retries
  do not settle, and runs settled by failures by solver and kind of error. So
  are cells with records for only some of their runs, and solvers without a
  record, with the pairs the plan excludes listed apart. The report also covers
  files at the paths of planned runs that are no valid records, valid records
  under `superseded/`, records of runs the plan does not hold, and unreadable
  files. A file that the operating system does not let read is a blocking
  finding and no error. Traces that cannot be read against time or that end at
  another value than the outcome are findings, as are records of iterative
  solvers without a trace. So are wall times beyond the time limit by solver
  with the largest ratio, hard limits that differ within a protocol, and
  divergent stop reasons. The report names sessions that executed counted
  attempts on other code, plugins, execution settings, or machines, with each
  differing field named once with its values and their sessions. A protocol with
  a time limit whose sessions differ in the processor, the allowed processors,
  or the thread settings gets a limitation. Session records that state less of
  the environment than another's get a note. Finally, the findings include cells
  below a replicate floor and a seed that serves two replicates of one problem.
  The command exits with 0 when no finding is blocking, with 1 when a finding is
  blocking or the path is no directory, and with 2 for a command line that is
  not valid, and `--json` prints the whole report. A directory whose records
  lack optional fields, such as `identity_hash` or the `plan_digest` of a
  session, is checked as far as its files allow, with a note for each comparison
  that cannot be made. `dispatchatlas.campaigns.execution.observations` returns
  the facts of a completed attempt's time and trace with a kind each, from which
  the check derives them again for any record. `Store.holdings` returns the
  ledger of a plan with the valid records it counts. The ledger lists the
  failure files that cannot be read.
- `load_dataset` runs the same check, without planning the campaign again
  and before it reads the records itself, keeps the report in
  `Dataset.check`, and logs a blocking finding as a warning.
  `load_dataset(directory, check=False)` skips the check. The analysis states
  each blocking finding and limitation of the check for the analysed protocol as
  a limitation under the code of the finding, and leaves out the five that
  it states itself, the partial cells that its `campaign` limitation names,
  and the solvers without a record whose runs its `failures` limitation
  counts. Its `campaign` limitation names the cells of solver and problem
  whose runs have no record.
- The Wilcoxon signed-rank test is exact up to 50 pairs with tied
  magnitudes too: the p-value comes from the distribution of the rank sum
  over every assignment of signs to the midranks, and the result names the
  method `exact-conditional`. The normal approximation is left to larger
  samples. The tie term of its variance, and of the Mann-Whitney and
  Friedman variances, counts the groups that share a midrank, so values
  equal within the tolerance of the ranks tie there too. `tie_sum` takes the
  `sense` in which the ranks are formed. The power analysis uses the exact
  rejection region up to the same 50 pairs.
- A bibliography of every implemented method, exported as text or BibTeX.
- The `dispatchatlas` command line, documentation, and runnable examples.
- The environment of a session identifies the code and the machine further:
  where the library's distribution was installed from and at which
  revision, for a checkout and for an installed copy (`library`), a digest
  of the library's source files (`library.source_digest`), every plugin
  distribution with its version and revision (`plugins`), a git state that
  counts untracked files and digests the uncommitted changes (`dirty`,
  `untracked`, `digest`), and the processor's model name, sockets, and
  cores, on Windows from the registry. A package that the installed
  distribution does not provide, such as a copy first on the module search
  path, is recorded with the origin `path`. The git states of the working
  directory, of the library's checkout, and of every editable plugin leave
  the campaign's directory out, are read without writing git's index, and
  read at most 16 MiB of untracked files. A session record holds two samples
  of the machine's load, before its first run and after its last (`load`).
- A session compares its execution settings and environment with those of
  the last recorded session of its directory, warns with each difference,
  and stores them in its record (`changes`). The execution key
  `on_changed_code`, `"warn"` by default, refuses a session on other code
  when it is `"refuse"`. A worker process that starts on other library
  source than its session is warned about, and its runs carry a note.
- A file at the path of a planned run that is no valid record of the run
  is never replaced: a record made on another version of its problem, one
  that fails a hash or differs from the plan, or an unreadable file. It
  moves under `superseded/` when the new record of its run is written, so
  a session that repeats no run moves nothing and a restored problem needs
  no rerun. The record of a failed attempt is kept the same way. A record under
  `superseded/` that is valid for a planned run again moves back when a session
  starts. The execution key `on_changed_problem`, `"rerun"` by default, refuses
  a directory with a record of another problem version when it is `"refuse"`.
  `read_runs` warns about the other files under `runs/`, which `read_strays`
  lists, among them files that cannot be read.
- A run record holds `identity_hash`, a hash of the problem digest, the
  solver and its parameters, the protocol, the replicate, and the seed,
  which `RunRecord.verify` checks beside the result hash. The store and
  `read_runs` also compare every record with what the plan states for its
  run, which needs no hash.
- Every session writes `logs/session-<n>.log` in its campaign directory,
  with UTC time stamps (`dispatchatlas.core.logs.SessionLog`): the engine's
  records from `INFO`, and what the other loggers of the library let
  through, in the calling process and in the worker processes. The
  execution key `log_level`, `"inherit"` by default, lowers the library's
  loggers to `"info"` or `"debug"` for a session
  (`dispatchatlas.core.logs.Lowered`). The handlers of the application
  show the same lines with and without the file. A worker hands its
  records over without waiting, the file is buffered and limited in size,
  and dropped records are counted in it.
- A solver can require a structural shape of its problems. `Problem.shapes`
  lists the shapes a problem has, named in `SHAPES`: `"job-shop"` when its
  dependencies join the tasks into disjoint chains and every task has one
  mode that holds one machine whole. `SolverInfo.shape` names the shape a
  solver requires, and `Search` and a campaign's exclusions refuse a problem
  without it as they refuse a feature the solver does not model.
  `Search.assess_built` counts and scores a schedule the solver builds
  itself, after the budget check, so a run at its evaluation limit never
  builds a schedule it cannot count, and `Decoder.repairs` counts the decodes
  that pass an order through the precedence repair. The new built-in module
  `dispatchatlas.solvers.shop` holds the job-shop solvers, and the
  bibliography gains their sources and those of iterated racing and of
  equivalence testing.
- A job-shop view of the problems with the job-shop shape, which refuses every
  feature its builders do not model. Semi-active, active (Giffler and Thompson)
  and non-delay builders decode job sequences without repair, and
  `sequence_from_keys` sorts random keys into a job sequence. Also added is the
  disjunctive graph of a schedule: machine orders, heads and tails, and
  critical blocks.
- Equivalence statistics, including `t_sf` and `t_ppf`. `wilcoxon_signed_rank`
  takes `alternative`, two-sided by default, and `zero_method`, Wilcoxon's or
  Pratt's treatment of zeros. `tost_paired_t`,
  `tost_signed_rank` and `equivalence_report` test equivalence within a
  margin by two one-sided tests.
- The reference bounds of Taillard's job shops ta01 to ta50, each with the
  values that two published tables print and where (`load_bounds`,
  `reference_values`, `Bound.upper_sources` and `Bound.lower_sources`). Also
  added is `taillard_job_shop_seeded` with the family
  `taillard-job-shop-seeded`, job shops drawn by Taillard's generator from
  derived seeds that are never a published pair.
- A solver entry may cap the time of its runs with `time_caps`, in seconds by
  protocol name and problem id. A capped run stops at its time limit, its
  record states the cap, `Run.censored` reads it, and `estimate` counts the
  run as timed. The caps enter the configuration hash, the documents and the
  records only when they are set.
- `dispatchatlas.campaigns.costs`: `CostModel`, the mean seconds per
  evaluation of each group of run records with the count of runs behind it. Also
  added are `first_fitting`, the first of a sequence of candidate configurations
  whose projected cost fits a limit, and `largest_budget`. `estimate(costs=)`
  gives `projected_seconds`.
- Random keys and job sequences as the two representations of a job-shop
  search family. Both draw the same random solutions, and every move changes
  the genotype: one redrawn key answers an insert, and two perturbed keys
  answer a swap by a step that `calibrate_step` sets within (0, 1].
  Recombination takes each gene or key from the first parent with probability
  `inheritance`, by the precedence preservative crossover (or the job-based
  order crossover) and the parameterised uniform crossover. A job sequence can
  be written back into keys. `ShopRun` decodes through `Search.assess_built`
  with one builder, holds control and operator streams derived from the run's
  seed, refuses a run that repaired an order, and records the first schedule's
  digest and the decode, observer and calibration times. `TrajectoryObserver`
  measures revisited schedules, unchanged moves and the Kendall tau distance of
  machine orders per move.
- Bounds over time: `BoundPoint` and `SolveResult.bounds` hold the best
  proven bound at each improvement. `cp-sat` records them from the bound
  callback of OR-Tools where it has one, and otherwise from the bound it holds
  with each solution, and states which in `extras["bound_callback"]`. A
  result document and a run record hold them under `bounds` only when there
  are some. The result hash covers the values of the bounds, not their times.
- Job-shop random sampling (`shop-random-sampling`) and simulated annealing
  (`shop-simulated-annealing`), each one solver whose control logic runs
  unchanged on random keys or job sequences, with one builder. The two variants
  of random sampling decode the same schedules. Annealing cools geometrically
  on the evaluation clock, between temperatures that target acceptance
  probabilities on moves of random solutions.
  `dispatchatlas.solvers.shop.family` names, builds and checks the
  representations.
- `dispatchatlas.tuning`: parameter spaces (`Real`, `Integer`, `Ordinal`,
  `Categorical`, `ParameterSpace`). `race` eliminates configurations by the
  Friedman test and Conover's comparisons with the best.
  `IteratedRacing(space, budget, seed=).tune(instances, run_batch)` is elitist
  iterated racing with its budget counted in runs and its published defaults,
  and returns every experiment as a record.
- A job-shop steady-state genetic algorithm (`shop-steady-state-ga`), one
  solver whose control logic runs unchanged on random keys or job sequences,
  with one builder: parents by tournament, the fitter first, and a child that
  replaces the worst member when it is no worse than it.
- A job-shop particle swarm (`shop-particle-swarm`): one swarm whose size,
  topology (global or a ring), memory of personal and leader bests, loop and
  stop are the same code on random keys and job sequences. Its update rule
  differs by necessity, a constriction swarm reflected into [0, 1] on keys and
  the discrete swarm of Pan, Tasgetiren and Liang (2007) on job sequences, so
  the pair is a weaker match than the other families.
- Job-shop dispatching rules `gt-shortest-processing-time` and
  `gt-most-work-remaining`, run by the Giffler and Thompson procedure from one
  rank per operation (`giffler_thompson_ranked`), and
  `werner-winkler-insertion`, the basic insertion heuristic of Werner and
  Winkler (1995) without beam search or iterative phase, with
  `insertion_costs`.
- The four job-shop families take `distance_every` (1 by default), which
  measures the phenotype distance on the first move and on every n-th move
  after it, while the digest-based measures stay per evaluation.
- `shop-steady-state-ga` takes `local_search` (off by default), which makes it
  a Baldwinian memetic algorithm. The N5 critical-block descent improves the
  schedule each genotype decodes to, and the genotype is left unchanged. Every
  neighbour that the descent evaluates counts toward the budget. To count them,
  `critical_block_descent` takes `count_neighbours`.
- Where `flock` is not implemented, as on a file system mounted without it, a
  campaign directory is locked by the exclusive creation of `.lock.excl`. A
  stale lock file of a dead process on the same host is reported, never removed.
- The route digests of Taillard's job shops ta01 to ta80 are stored in the
  library, and `check_taillard_job_shop` checks a rebuilt instance against
  them, so a study can confirm from an installed wheel that it rebuilds the
  instances the library was tested on.
- The 80 job shops of Demirkol, Mehta and Uzsoy (1998), `dmu01` to `dmu80`,
  ship with the package as the suite `demirkol-job-shop` (`demirkol_job_shop`,
  `check_demirkol_job_shop`). Each file is checked for its shape and against a
  stored route digest when it loads. A suite has the new flags `bundled` and
  `offline`, and `suites list` and `suites show` report them.
- `dispatchatlas.benchmarks.compilations` records two dated compilations of best
  known bounds for ta01 to ta80 and dmu01 to dmu80, ScheduleOpt's `bks.json`
  (commit af68a647, 2026-11-21) and Optimizizer's tables (update of 2026-11-08),
  kept separate. `best_known` returns the tighter upper and lower bound with the
  compilation that lists each, and the trivial lower bound of every instance,
  the larger of the greatest machine load and the greatest job length.
  `upper_equals_trivial_lower_bound` says whether the upper bound reaches the
  trivial lower bound.
- The Hodges-Lehmann shift and its exact signed-rank interval
  (`hodges_lehmann_shift`, `signed_rank_interval`): the shifts that neither
  one-sided signed-rank test rejects, with the coverage attained. With Pratt's
  zeros the interval lies inside a margin exactly when `tost_signed_rank`
  finds equivalence, except at a margin equal to an endpoint. The
  bibliography gains Hodges and Lehmann (1963).
- A job-shop tabu search (`shop-tabu-search`) over machine orders: N5 swaps at
  the ends of critical blocks priced by a head-and-tail estimate, N7
  insertions scored exactly, a tabu list of reversed arcs with aspiration,
  and restarts. `critical_block_descent` gives the same neighbourhood as a local
  search for other methods.
- `tuning.batch.process_run_batch` runs the experiments of iterated racing
  in worker processes through `run_calls`, one row per experiment keyed by
  its configuration's digest, its instance and its seed. A rerun after a kill
  replays the recorded costs and runs only the rest, so a deterministic
  `IteratedRacing` reaches the same result.
- A campaign session may be given a deadline (`deadline_seconds`,
  `--deadline-seconds`): no run starts whose time limit cannot end before it,
  and the held-back runs stay pending for the next session.
- `run_calls` locks its rows file by the exclusive creation of a lock file
  where `flock` is not implemented, as the campaign store does.
- A job-shop biased random-key genetic algorithm (`shop-brkga`): random-key
  chromosomes are decoded by a builder, the active one by default, and each
  schedule is improved by `critical_block_descent`. `adjust_keys` rearranges the
  keys to sort into the improved schedule's job sequence (`start_sequence`), so
  that the semi-active builder rebuilds that schedule exactly. A chromosome's
  value is its improved schedule's, since the active builder may rebuild a
  longer one.
- `solvers list`, `solvers show` with its JSON document, and the solver
  catalogue state the shape that a solver requires (`SolverInfo.shape`), such as
  `job-shop`, when it has one.
- `cp-sat` documents and tests its model of workflow placement on the edge-fog-cloud
  continuum as the exact baseline: node choice as modes, node capacities above one
  as cumulative resources, communication delays that depend on the pair of chosen
  nodes and are zero when co-located, releases, and the mean response time of several
  workflows. Its result's `extras` hold `transfer_pairs`,
  `unlocated_transfers`, `model_variables`, and `model_constraints`. The default
  is one worker.
- An `online` package that runs an online scheduling loop as a deterministic
  discrete-event simulation. A `Trace` holds the sorted, immutable arrivals of
  workflows and the failures and repairs of nodes, with a SHA-256 content
  digest. Seeded generators draw Poisson arrivals at a rate or an offered load
  (`rate_for_load`), arrivals at given submit times, and outages from an
  alternating renewal of exponential, Weibull or log-normal up and down times.
  Each of these draws comes from a stream of its own, so methods compared on a
  trace meet the same events. A task commits when it starts and its reservation
  never moves. A failure loses the attempts running on the node, whose tasks
  restart from scratch, and the node takes nothing until its repair. A `Planner`
  returns an order and a node for every uncommitted task at each decision point,
  within a `Budget` of placements and seconds, charged in simulated time by a
  `PlanningClock`: `counted` at a stated rate of placements per second, for
  reproducible runs, or `measured` wall time. A plan takes effect only once its
  charge has elapsed. An event withdraws the plan in force and overtakes the
  pass in progress, and a pass that exceeds its budget loses its window. Until a
  fresh plan is adopted, the ready tasks are answered one by one by the
  earliest-finish rule, ahead of the pass. `OnlineEft`, the greedy reference,
  and `WarmRestart` of a registered static solver on the residual problem are
  built in. `run_online` keeps every raw record: events, passes with their
  placements, charge, outcome, estimates, and anytime curve, answers, attempts,
  workflow response times, forecasts, and the recovery after each event, its
  time and integrated degradation (`recovery`). `RecordWriter`, `write_records`,
  and `read_records` keep one gzip-compressed JSON-lines file per job, written
  atomically and read strictly, and `check_run` checks an executed schedule
  independently of the runner. A `Trace` holds its times as floats rounded to
  microseconds, so equal times give equal digests, whether given as `0` or
  `0.0`. `LogNormal` refuses a `mu + sigma**2 / 2` of 709 or more, whose mean
  overflows. `WarmRestart` raises `ConfigError` when nothing bounds its search
  (`evaluations`, a placement cap, or in `measured` mode seconds). The recovery
  matches forecasts to events within the 1e-9 tolerance the runner batches them
  by, and `RecordWriter` removes its temporary file when the header cannot be
  written.
- `Builder.earliest` and `Builder.best` take a `not_before` time below which
  no task is placed.
