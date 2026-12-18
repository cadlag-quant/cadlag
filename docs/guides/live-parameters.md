# Live Parameters



A strategy version carries **parameters**: the values its adapter reads on each bar, such as the thresholds of a signal. You can change them while sessions trade the version. This guide shows how you change them, how you tell the platform which values a session should trade, and what the platform tells you back. It continues the [ML trading guide](ml-trading-development-and-deployment.md): the examples use `strategy`, `dataset_version` and `tensorflow_feature_set_version_id` as that guide's script leaves them once `strategy` is `VALIDATED`, before its paper deployment: the Starter sample, hourly, on `PHANTOM_EURUSD`. They also use `other_strategy`, a second version validated the same way, in one block that needs Cadlag Pro.

The code blocks run as they are on Cadlag CE, except the block of section 2 that adds a chain: it needs Cadlag Pro, and is refused on CE. They run in one notebook session from top to bottom: a later block uses the names that an earlier block defines. A block that shows its output needs no platform. A block that calls `client` needs a running platform and shows no output, because the data you get back is yours. The first block opens the connection.

```python
from cadlag_sdk import CadlagClient

client = CadlagClient(base_url="http://127.0.0.1:8000")
```

## 1. Parameters and revisions

You can update a version's parameters in any status, and the platform never refuses an update because of the version's status. Each version has a `params_revision`, a whole number. It starts at 0 when you register the version. You update the parameters, and when the new values differ from the stored ones, the platform stores them and adds 1 to the revision. When the new values equal the stored ones, the platform changes nothing and the revision stays. Reverting a change is another update, so it adds 1 too.

The version also has a `parameter_status`. It tells you how its current values compare with the **validated run**, the promotion-grade backtest that the version was validated on: `not_validated` when it has no validated run, `matches_validated`, or `differs_from_validated`. You read both fields when you read the version:

```python
current = client.strategies.get(strategy.id)
```

For `strategy`, `current.params_revision` is 0 and `current.parameter_status` is `matches_validated`: you validated it on the values it holds.

You give parameters as a mapping, or as the path of a JSON file. The SDK reads the file and sends its values, so the platform never receives a path. A relative path is read from the working directory of your notebook, the file is UTF-8 text, and its top level is an object. This block writes a file and registers a new version from it. The platform stores the version as `REGISTERED`, with the file's values, and `strategy` stays the validated version you started with:

```python
import json

with open("variant_params.json", "w", encoding="utf-8") as handle:
    json.dump({"buy_threshold": 0.02, "sell_threshold": -0.02, "quantity": 1.0}, handle, indent=2)

variant = client.strategies.register(
    strategy_name=strategy.strategy_name,
    version_tag="variant-1",
    model_versions=strategy.model_versions,
    symbol=strategy.symbol,
    timeframes=strategy.timeframes,
    risk_profile_id=strategy.risk_profile_id,
    adapter_class=strategy.adapter_class,
    expected_output_schema=strategy.expected_output_schema,
    selected_params="variant_params.json",
)
```

`update_params()` takes the same forms, and so do `start_training()` and `start_validation()` for the `selected_params` they pass on to the strategy they register.

A file that cannot be read, is not valid JSON, or holds something other than an object raises a `ValidationError` from the SDK before it sends anything. Its message names the file and the cause, and `status_code` is `None`. This block asks for a file that does not exist:

```python
from cadlag_sdk.client.exceptions import ValidationError

try:
    client.strategies.update_params(strategy.id, "missing.json")
except ValidationError as exc:
    print(exc)
```

It prints `selected_params file missing.json cannot be read:` and the operating system's reason.

## 2. Starting on values that differ from the validated run

A start trades the version's current revision. When those values differ from the validated run's, you must name the revision in the start request. Naming it tells the platform that you mean to trade those values. When they equal the validated run's, you need not name it, and when you name a revision anyway, the platform checks that it is the current one.

You update the values first. This block writes the new values to a file and updates the version from it. The platform answers with a warning, because the version is validated and now differs from its validated run. The warning names the revision a paper or live start must send. The SDK raises each warning as a `UserWarning`, and the block records them so that it can print them:

```python
import warnings

with open("params.json", "w", encoding="utf-8") as handle:
    json.dump({"buy_threshold": 0.03, "sell_threshold": -0.03, "quantity": 1.0}, handle, indent=2)

with warnings.catch_warnings(record=True) as update_warnings:
    warnings.simplefilter("always")
    updated = client.strategies.update_params(strategy.id, "params.json")

for warning in update_warnings:
    print(warning.message)
```

The warning ends `a paper or live start that trades them must name params_revision 1`, and `updated.params_revision` is that revision. A start that does not name it is refused with 422 (`ValidationError`). The refusal names the current revision, the validated run and the keys whose values differ, and the platform starts nothing. You start with the revision:

```python
with warnings.catch_warnings(record=True) as start_warnings:
    warnings.simplefilter("always")
    deployment = client.deployments.create(
        strategy_version_id=strategy.id,
        mode="paper",
        params_revision=updated.params_revision,
    )

for warning in start_warnings:
    print(warning.message)

session_id = deployment.chains[0].session_id
```

The platform starts the session on those values and records the revision, the values and the validated run on the session. Because the session's values differ from the validated run's, its chain carries a warning, and the SDK raises it as a `UserWarning` worded `chain <chain id>: <warning>`. The start also promotes the version from `VALIDATED` to `PAPER_TRADING`, as every paper start does. If you update the version again while the platform prepares the start, it refuses the start with 409 (`ConflictError`): you read the version again and retry.

To start several chains in one request, you name `params_revision` in each item of `chains`, for example `chains=[{"strategy_version_id": strategy.id, "params_revision": 1}, ...]`, and you leave it off the request itself. You add a chain to a running deployment the same way. Several chains need Cadlag Pro. This block adds a chain for `other_strategy`, which is validated on the values it holds, so it names the revision you read:

```python
with warnings.catch_warnings(record=True) as chain_warnings:
    warnings.simplefilter("always")
    grown = client.deployments.add_chain(
        deployment.id,
        strategy_version_id=other_strategy.id,
        params_revision=other_strategy.params_revision,
    )
```

## 3. Changing the parameters of a running session

You never change a running session's values by updating the version: the session keeps trading the values it started on. You change a session's values in three steps. You update the version's parameters, you pause the session, and you resume it naming the new revision. The platform switches the session to those values and records the revision on it before the session trades its next bar:

```python
with warnings.catch_warnings(record=True) as change_warnings:
    warnings.simplefilter("always")
    changed = client.strategies.update_params(
        strategy.id, {"buy_threshold": 0.04, "sell_threshold": -0.04, "quantity": 1.0}
    )

client.live.pause(session_id)

with warnings.catch_warnings(record=True) as switch_warnings:
    warnings.simplefilter("always")
    switched = client.live.resume(session_id, params_revision=changed.params_revision)

for warning in switch_warnings:
    print(warning.message)
```

The revision you name must be the version's current one. Any other revision is refused with 409 (`ConflictError`), the session's own included, and the session stays paused. Naming 0 is naming a revision, so `params_revision=0` is checked like any other.

Your adapter takes the new values only if it reads its parameters on every bar, through the parameter timeline of its context (`resolve()` or `context.get_params(timestamp)`). The platform swaps the values inside the timeline your adapter already holds. An adapter that keeps a resolved value between bars goes on trading the old value, and the platform cannot see that.

## 4. Resuming after a pause, yours or an automatic one

A session pauses when you pause it, and it can pause itself, for example after repeated bar failures. You resume it with `resume()` and no revision. The platform then resumes the session on the revision and values it holds, whichever revision the version has now, so resuming after an automatic pause never makes you decide about parameters. The response's `warnings` say where the session's values differ from the validated run's, and where the version has been validated on another run since the session started.

`params_update_pending` on the session tells you that the version's current values differ from the session's. This block updates the version again, pauses the session, resumes it with no revision, and reads it back:

```python
with warnings.catch_warnings(record=True) as pending_warnings:
    warnings.simplefilter("always")
    later = client.strategies.update_params(
        strategy.id, {"buy_threshold": 0.05, "sell_threshold": -0.05, "quantity": 1.0}
    )

client.live.pause(session_id)

with warnings.catch_warnings(record=True) as resume_warnings:
    warnings.simplefilter("always")
    resumed = client.live.resume(session_id)

session = client.live.get_session(session_id)
print(session.params_revision, session.params_update_pending)
```

The session still trades the revision it switched to in section 3, and `later` is waiting: you decide when to switch to it, with a pause and a resume that names it. A resume of a session that is not paused is refused with 409 (`ConflictError`), and its message names the session's status. A resume of a session with no running chain, one that was stopped or failed, is refused with 404 (`NotFoundError`): you start a new deployment.

A resume can also rebuild the session's chain. The platform compares what the chain was built from with what the version and its validated run bind now: the models, features, dataset, risk profile and the other settings of the version. If something changed, the platform rebuilds the chain from the current ones, keeps the session, its book and its open orders, and your adapter starts afresh, with no memory of its earlier bars. If nothing changed, the platform keeps the chain. A resume that cannot rebuild is refused, as a start would be, with 422 (`ValidationError`), for example for a retired version or an artifact file that fails its check, and the session stays paused on its old chain.

## 5. Re-validating a version that sessions trade

Your sessions trade the validated run the version had when they started. When you run a new promotion-grade backtest on the version's current values, you give the version a new validated run, and you make it the baseline with a **re-baseline**: `update_status()` with the version's own status and the run's ID. The platform changes no status. This block runs the new backtest, reads the version again so that it passes the status it has now, and re-baselines. After the start in section 2 the status is `PAPER_TRADING`, and the call keeps it:

```python
revalidation = client.backtest.run(
    mode="simulation",
    promotion_grade=True,
    use_ml=True,
    use_platform_portfolio=True,
    strategy_version_id=strategy.id,
    symbol="PHANTOM_EURUSD",
    interval="H1",
    start_date="2025-07-01T00:00:00+00:00",
    end_date="2025-07-30T23:59:59+00:00",
    dataset_version_id=dataset_version.id,
    feature_set_version_id=tensorflow_feature_set_version_id,
    initial_cash=5000.0,
)

current = client.strategies.get(strategy.id)
rebaselined = client.strategies.update_status(
    current.id, current.status, validated_bindings_id=revalidation.run_id
)
```

The run must be a promotion-grade run of this version, on its current values, with the data and models the platform holds now. Otherwise the platform refuses the re-baseline (section 9) and the version keeps its status and its old run.

The re-baseline touches no running session. Each session takes the new run at its next resume, or at the next start of the platform that is not a safe start (a safe start recovers nothing), and keeps its book. A session whose chain was built from artifacts that changed rebuilds its chain at that point, and its adapter starts afresh. Until then, the session's warnings tell you that the version is validated on another run and that the session takes it at its next resume, or at the next start of the platform that is not a safe start. The resume that takes the new run adds one entry to its response's warnings that names the run left and the run taken.

## 6. Rule strategies

A rule strategy's rules come from `metadata.rule_config` on the version, or from the rule config of the feature definition the version is bound to. They never come from the parameters. When you update parameters, the values your adapter reads change, and the rule engine does not. A rule config in the version's metadata is fixed for that version, so you change it by registering a new version. A rule config in the feature definition changes only when you validate the version on a feature set of another definition, and a running session takes it at its next resume, or at the next start of the platform that is not a safe start.

## 7. Dated schedules

A parameter mapping can be a **dated schedule**: its keys are dates, and each value is a mapping of parameters that holds from that date on. A mapping is a schedule when any key starts with four digits and a hyphen (`2026-…`), or is eight digits, alone or followed by `T`. You then give every key one of these forms, and every value must be a mapping:

- `YYYY-MM-DD`, `YYYY-MM-DDTHH:MM` or `YYYY-MM-DDTHH:MM:SS`, each with an optional `Z` or `±HH:MM` offset.
- A key without an offset is UTC, and a date alone is 00:00 UTC that day.

The platform refuses other forms (`20260101`, a week date, `2026-01` or a space between date and time) with 422 (`ValidationError`) that names the key, and it refuses a schedule in which two keys name the same instant. You get the refusal when you register, when you update, and when a training or validation request carries the schedule. The platform stores each key as `YYYY-MM-DDTHH:MM:SS+00:00`, so `2026-01-05` comes back as `2026-01-05T00:00:00+00:00`.

You extend a schedule for the coming weeks by sending the whole schedule again with the new keys, which is an update like any other: it adds 1 to the revision. This block builds four weekly keys from a fixed date and prints them:

```python
from datetime import date, timedelta


def weekly_keys(first, weeks):
    return [(first + timedelta(weeks=week)).isoformat() for week in range(weeks)]


keys = weekly_keys(date(2026, 1, 5), 4)
print(keys)
```

```text
['2026-01-05', '2026-01-12', '2026-01-19', '2026-01-26']
```

This block writes a schedule over those keys to a file and sends it. A session picks it up the way it picks up any other revision, with a pause and a resume that names it:

```python
schedule = {
    key: {"buy_threshold": round(0.01 * (week + 1), 3), "sell_threshold": -0.01, "quantity": 1.0}
    for week, key in enumerate(keys)
}
with open("schedule.json", "w", encoding="utf-8") as handle:
    json.dump(schedule, handle, indent=2)

with warnings.catch_warnings(record=True) as schedule_warnings:
    warnings.simplefilter("always")
    scheduled = client.strategies.update_params(strategy.id, "schedule.json")
```

## 8. What a restart does

When the platform shuts down cleanly, it detaches your sessions: it stops their bar loops and saves their state, and it leaves each session and deployment in the status it had and cancels nothing at the broker. When the platform starts, it recovers each session that was starting, running or paused. You do nothing for this, and the platform does it for every restart, clean or not, except a start in safe start, which recovers nothing and leaves every session as it is.

Recovery runs each session it recovers on the version's current validated run, with the revision and values the session itself recorded. It never names a revision, and it never refuses a session because its values differ from the validated run's. A session that was paused comes back paused. A later revision that you have not switched to shows as `params_update_pending`, as it did before the restart. If the version is retired, or anything else refuses a start (for example a file check), recovery brings nothing back: it sets the deployment and its sessions to `ERROR` and raises an alert, and the positions stay at the broker, untracked.

Before the restart, a session whose version you re-baselined on another run has a warning that it takes the new run at its next resume, or at the next start of the platform that is not a safe start. At that start, the platform moves the session to that run, records the move in the audit log and raises an alert that names both runs. From then on, the session's warnings no longer mention the move: only the response of a resume names a move, so after that start you read the audit log or the alert.

A session that never traded because its start stopped before it published has no record, and recovery sets it to `ERROR`: you start the chain again.

## 9. Every refusal and warning

| What you did | Status and exception | What the message names | What you do next |
|---|---|---|---|
| Sent a schedule that breaks the key rule, in a registration, a params update or a training or validation request | 422, `ValidationError` | The refused key (both keys, for two that name one instant) | Correct the key and send again. The platform stored nothing. |
| Gave a parameter file that cannot be read, is not JSON or holds no object | `ValidationError` with no status code, raised by the SDK before any request | The file and the cause | Correct the file. The SDK sent nothing. |
| Started, or added a chain, on values that differ from the validated run without naming the revision | 422, `ValidationError` | The current revision, the validated run and the differing keys | Send again with that revision, or revert the values. The platform started nothing. |
| Named a revision that is not current, at a start, an added chain or a resume (the session's own revision included) | 409, `ConflictError` | The current revision | Read the strategy again, decide, and send the revision it holds now. |
| Updated the version between a start's or an added chain's request and its publication | 409, `ConflictError` | The current revision | Read the strategy again and retry. |
| Resumed a session whose chain runs and is not paused | 409, `ConflictError` | The session's status | Pause it first, or leave it running. |
| Resumed a session with no running chain | 404, `NotFoundError` | "Resource not found" | Start a new deployment. |
| Resumed a session that a start would refuse (a retired version, a failed file check during a rebuild) | 422, `ValidationError` | What the start check refused | The session stays paused. Correct the cause and resume again. |
| Resumed while an input of the resume changed | 422, `ValidationError`, or 409, `ConflictError` when the revision you named is no longer current | What changed, or the current revision | The session stays paused. Read the strategy again and retry. |
| Re-baselined with a run that fails the validated gate | 409, `ConflictError` | The failed check | Run a new promotion-grade backtest on the version's current values and re-baseline on it. The version keeps its status. |

A 404 carries the fixed message "Resource not found", and its facts are in `exc.response`. A 422 from request validation, a field the schema refuses, carries the message "Validation error", with its fields in `exc.response`. Every other 422, and every 409, carries the platform's message.

The warnings are not refusals: the SDK raises each as a `UserWarning` and the call still succeeds.

- `update_params()` raises the params warning, when the version is validated, paper trading or live and its values differ from the validated run's. It names the revision to send.
- `create()`, `add_chain()` and `resume()` raise the session warnings, one for each condition that holds: the session's values differ from the validated run's; the version is validated on another run, which the session takes at its next resume, or at the next start of the platform that is not a safe start; and, in a Pro deployment, the session's validated run binds a risk profile or fill settings other than the deployment's. A chain's warnings are worded `chain <chain id>: <warning>`.
- `resume()` also raises the move entry when that resume moved the session to another validated run.
- `get_session()`, `list_sessions()`, `pause()` and the deployment reads raise none. The warnings are in the response, and you read them there.
