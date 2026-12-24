# Online scheduling

A static solver sees every task at once and has as long as its budget
allows. An online scheduler sees each workflow only when it arrives, cannot
move a task that has started, loses the work running on a node that fails,
and pays for its own computation in the time it schedules.
`dispatchatlas.online` runs that loop as a deterministic discrete-event
simulation and keeps every raw record of it.

```python
from dispatchatlas.benchmarks import generate
from dispatchatlas.online import (
    AlternatingRenewal,
    Budget,
    Exponential,
    OnlineEft,
    PlanningClock,
    WarmRestart,
    availability_events,
    check_run,
    online_problem,
    poisson_arrivals,
    rate_for_load,
    run_online,
    workflows_from_problem,
    write_records,
)

static = generate("continuum-workflow", seed=3, applications=8, tasks=5)
workflows = [workflow for workflow, _ in workflows_from_problem(static)]
arrivals = poisson_arrivals(workflows, rate_for_load(workflows, static.resources, 0.7), seed=1)
span = arrivals.events[-1].time
nodes = [node.id for node in static.resources if node.tier != "device"]
outages = AlternatingRenewal(Exponential(span), Exponential(span / 5))
trace = arrivals.merged(availability_events(nodes, outages, seed=1, horizon=10 * span))

clock = PlanningClock("counted", rate=1e4)  # 10,000 placements per second
runs = [
    run_online(static, trace, OnlineEft(), clock=clock, seed=1),
    run_online(static, trace, WarmRestart("tabu-search"), clock=clock, budget=Budget(2000), seed=1),
]
for run in runs:
    assert check_run(online_problem(static, trace), trace, run) == ()
    print(run.config["planner"]["planner"], run.summary["mean_response"])
write_records("results/loop.jsonl.gz", runs, {"trace": trace.digest})
```

## Traces

A `Trace` is the sorted, immutable list of a run's events: `Arrival` of a
`Workflow` (a graph of tasks whose modes name the platform's nodes, with
release, due, and deadline offsets from the arrival), `Failure` of a node,
and `Repair`. At one instant repairs come before failures and failures
before arrivals. A trace is built before any method runs, so every method on
it meets the same events, and its `digest`, the SHA-256 digest of its
canonical JSON, identifies it in the records. `trace.save(path)` and
`Trace.load(path)` keep it beside the results.

The generators draw from streams derived from one seed, one per purpose, so
the arrivals do not change with the availability model and one node's
outages do not change with the others:

- `poisson_arrivals(workflows, rate, seed)`, with `rate_for_load` giving the
  rate of an offered load: the rate times the mean work of the workflows
  (each task on its cheapest mode) over the capacity of the nodes they use.
- `poisson_arrivals_at_load(workflows, resources, load, seed)`, which returns
  that rate and the arrivals in one step.
- `submitted_arrivals(workflows, times)` for recorded submit times, and
  `workflows_from_problem` to cut a static problem, such as one read from
  WfCommons or the Alibaba trace, into workflows and submit times.
  `as_workflow(problem, workflow_id)` keeps all tasks of a problem in one
  workflow.
- `submitted_arrivals_at_load(workflows, resources, load, times, seed)` for
  recorded submit times brought to an offered load. `times_at_rate` thins the
  record when its rate is too high, which preserves its bursts, and compresses
  its time axis when the rate is too low.
- `availability_events(nodes, model, seed, horizon)` with an
  `AlternatingRenewal` of time-to-failure and time-to-repair distributions,
  `Exponential`, `Weibull` and `LogNormal` (the parameters of the underlying
  normal, as the Failure Trace Archive fits them) provided. Another published
  model plugs in as any object with `sample` and `describe`.

`availability_events` starts every node up. `dispatchatlas.online.failures`
takes one availability model per tier and starts each node in its long-run
state, so some nodes can be down at time zero. `failure_prone_trace` combines
Poisson arrivals at an offered load with such failures. It sets the time axis
of the failures so that a window of a given number of arrivals holds a given
expected number of them, and it can inject failures at given times, so that
every trace has them. `FAILURE_TRACE_ARCHIVE` holds the laws that Kondo et al.
(2010) fit to four published traces:

```python
from dispatchatlas.online import FAILURE_TRACE_ARCHIVE, failure_prone_trace

generated = failure_prone_trace(
    workflows,
    static.resources,
    {node.id: node.tier for node in static.resources if node.tier != "device"},
    {
        "edge": FAILURE_TRACE_ARCHIVE["ldns04"],
        "fog": FAILURE_TRACE_ARCHIVE["nd07cpu"],
        "cloud": FAILURE_TRACE_ARCHIVE["pl05"],
    },
    load=0.7,
    window_arrivals=8,
    target_failures=4,
    counted_tiers=("edge", "fog"),
    failure_span=5,
    arrival_seed=1,
    availability_seed=2,
    injection_seed=3,
    injections=[("cloud", 0.5)],  # one cloud node fails halfway through the arrivals
)
print(generated.trace.digest, generated.nodes_down_at_start)
```

## The rules of the loop

A task **commits** when it starts. Its node, start, and finish are then a
reservation nothing moves. A failure of its node ends it early, the attempt
is **lost**, and the task restarts from scratch. Finished work is never
lost.

One scheduler thread does two kinds of work, both charged in simulated time:

- a **pass** calls the planner at each decision point, which is every event
  or set of events at one instant. Its plan is adopted only when its charged
  time has elapsed. The runner then places the plan's tasks, in its order and
  on its nodes, on the committed schedule.
- an **answer** decides one ready task by the earliest-finish rule, at one
  placement per allowed mode, a mode of the task whose resources are all up.

The runner's rules, each stated in `dispatchatlas.online.runner`:

1. **Freshness**: an event withdraws the current plan, so no task starts on
   a plan that a pass began before the last event.
2. **Answering comes first**: while no fresh plan is current, ready tasks
   are answered as they fall due, before the pass in progress, which finishes
   that much later. Without a planner (`planner=None`) every task is decided
   this way.
3. **Every uncommitted task is planned again** at each event.
4. **Interruption**: an event before a pass is adopted, or at the same instant,
   interrupts it, and it adopts nothing.
5. **Overrun**: a pass that exceeds its `Budget` is discarded and adopts
   nothing. Its charge is recorded as the whole budget, and answers continue
   as they do during any pass.

By default every event opens a pass. `run_online(..., pass_rule=PassRule(quiet_repairs={"edge"}))`
opens one only at an arrival, at a failure of a node that runs a task or on
which the current plan places one, and at a repair of a node outside the tiers
in `quiet_repairs`. Any other event neither withdraws the plan nor interrupts
the pass in progress. A node whose failure opens no pass takes no task until it
is repaired, and a node whose repair opens no pass joins at the next pass. The
run's configuration records the rule.

## Planners and the clock

A planner has a `name`, a `describe()` for the records, and a
`plan(context)` that returns a `Plan`, an order of `context.tasks` and a mode
for each (a negative mode lets the builder choose the earliest-finishing
one), or `None` to leave the tasks to the dispatcher. The `PlanningContext`
gives the state, the allowed modes, the plan that was current before the
event, a seeded random generator, and four ways to spend placements: `seed_plan()`
(the greedy plan), `evaluate(plan)`, `decode(plan)`, which also returns the
plan as the builder built it (its placement order, and the node each negative
mode took), and `charge(n)` for work done outside, such as a static solver's.
A `BudgetExhausted` exception refuses what the budget cannot pay, and
`context.remaining` tells what is left. `context.anytime` lists the
placements and the value of every evaluation that improved the pass's best.

A run starts answers first by default. `run_online(..., start="plan")`
instead computes the first pass before any answer and adopts its plan at its
decision time whatever its charge, which is recorded: the static start, so
that a planner's schedule of one workflow at time zero is its own and not a
hybrid with the dispatcher's answers. A first pass that overruns or declines
leaves the start to the answers.

The `PlanningClock` turns placements into time. `counted`, the work-based clock,
charges a pass `placements / rate` seconds, so runs reproduce exactly on any
machine and in unit tests. `measured` charges the planner's wall time, for runs on
the machine the results describe. An infinite rate makes planning free: each plan
is adopted at its event, before the dispatcher answers any task.

`OnlineEft` is the greedy reference: at every event it ranks every task again
in the order the tasks fall due, each on the node that finishes it earliest.
A planner that seeds with the greedy plan and never searches commits exactly
where it does. On a trace of arrivals with free planning, both commit where
the dispatcher alone would. `EventHeft` re-runs HEFT at every event on every
uncommitted task, by upward rank instead of due time. On one arrival with free
planning it commits where the `heft` solver plans. `WarmRestart(solver)` re-runs a registered static
solver at every event on the residual problem, the uncommitted tasks with the
running tasks and finished predecessors frozen, and adopts its plan only
when it beats the better of the greedy plan and the current plan.

## Records and recovery

`run_online` returns an `OnlineResult`: the configuration, the seed, the
digests of the trace and of the run's problem, every event, every pass with
its placements, charge, outcome, estimate before and after, and its anytime
curve, every answer, every attempt with its outcome, every workflow's
response time, the forecasts at each decision point, the recovery after each
event, and a summary. The summary's `charged` is the sum of the charges of
the passes and answers, counting the unelapsed part of a pass that the next
event interrupted.
A pass that exceeds its budget is charged the budget's seconds, or its own
charge under a budget without a seconds bound, and keeps its measured `wall`
beside that charge. Its row's `over_budget` stays true when a later event
relabels it `interrupted`, and the summary's `over_budget` counts those
passes, while `overrun` counts the outcomes. `write_records` and
`RecordWriter` write one gzip-compressed JSON-lines file per job, a header
line then one line per run, atomically. `read_records` refuses a torn line.

Recovery is measured on the forecasts: for each event, the cohort of
workflows open just before it, the time until the cohort's mean planned
response returns within a tolerance of its value just before the event, and
the excess response integrated over that time. `dispatchatlas.online.metrics`
defines both precisely, including the censored case, whose recovery time runs
to `summary["end"]`, the time of the last step of the loop and not the horizon
of the trace. `recovery(run, tolerance)` recomputes them for any
tolerance from the raw records.

`dispatchatlas.online.readings` reads finished runs for an analysis.
`reference_recovery` measures recovery against the response that a reference
run on the same trace plans just after each event, so that several planners
share one level, and `restricted_mean_recovery` averages the times up to a
horizon. `over_budget_passes` lists the passes that exceeded their budget,
`answered_starts` counts the starts that the dispatcher's answers decided, and
`pass_costs` summarizes the fields of the pass records.

## Bounds and measures of a trace

Two references tell how good a mean response time is.
`response_bounds(platform, trace)` gives two lower bounds that no online
scheduler can beat, one from the critical paths of the workflows and one from
the throughput of the platform. `clairvoyant_heft(platform, trace)` schedules
the trace with every arrival and outage known from the start. It is a
heuristic schedule and not a bound, so an online run can do better:

```python
from dispatchatlas.online import clairvoyant_heft, response_bounds

print(response_bounds(static, trace).best, clairvoyant_heft(static, trace).mean_response())
```

The mean response time of a run covers its finished workflows. When a run
leaves workflows unfinished, compare its mean with the bounds over the finished
ones: `response_bounds(platform, trace, workflows=finished)`, where `finished`
holds their ids.

`dispatchatlas.online.trace_analysis` describes a trace from one run on it: the
decision points, the greedy plans and evaluations that fit in the planning
window after each of them, the share of the starts within these windows, the
failures and the down time of each tier, the failures that hit a running or
planned task, and the load offered and served.
`RecordingPlanner` wraps any planner and keeps its plans, which `failure_hits`
needs. Three more functions of the module read what happened in a run and where:

```python
from dispatchatlas.online.trace_analysis import event_mix, realised_ccr, work_shares

run, problem = runs[0], online_problem(static, trace)
tiers = {node.id: node.tier for node in static.resources}
print(event_mix(run, trace, tiers, end=run.summary["end"]))
print(work_shares(run, problem))
print(realised_ccr(run, problem))
```

`event_mix` counts the arrivals, and the failures and repairs of each tier, up to
a given time, and how many of them open a pass. A failure at time zero says that
its node starts down, and it is left out. `work_shares` gives the share of the
finished work that each tier has done. It takes the speeds from the nodes unless
the caller gives a speed per tier. `realised_ccr` gives the
communication-to-computation ratio on the nodes where the tasks finished, and
splits it into the part that grows with the data volumes and the part of the
latencies. A task that fails and runs again counts once, on the node where it
finishes.

## Gaps between arrivals

`dispatchatlas.online.arrival_gaps` compares recorded arrival times with a Poisson
process of the same rate. It needs no run. The times are whole numbers of a time
unit, such as seconds, and the caller chooses the counting windows and the gaps to
look at:

```python
from dispatchatlas.online.arrival_gaps import arrival_gaps

seconds = [0, 2, 2, 3, 9, 10, 10, 17, 24, 25, 31]
measured = arrival_gaps(seconds, windows=(5, 10), grid=(0, 1, 2))
print(measured["dispersion"])
print(measured["hazard"])
```

The dispersion index is the variance of the number of arrivals in a window over
its mean, and it is 1 for a Poisson process (Rajdl, Lansky and Kostal 2020). The
hazard at a gap is the share of the gaps at least that long which last exactly
that long. It estimates the discrete hazard that Berger and Schmid (2018) define,
as the complement of the conditional probability of surviving longer in Wang, Li
and Reddy (2019, Eq. 6 of arXiv:1708.04649). Each estimate stands beside the value
of a Poisson process whose times are cut to whole units, since the cut can put
several arrivals into one unit. The [reference of the module](../api/online.md)
derives these values.
[Workloads read onto a platform](benchmarks.md#workloads-read-onto-a-platform)
shows how to take the arrival times of the Alibaba trace.
