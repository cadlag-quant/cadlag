# CLI

Help text for every command the public packages install. On the Docker bundle you start, stop, back up and restore the instance with its `./cadlag` launcher, which the [Install page](../getting-started/install.md#commands) describes; `cadlag instance start` is the command the Cadlag container runs itself, not one you type.

## `cadlag`

```text
usage: cadlag [-h] <command> ...

Cadlag SDK command-line interface.

positional arguments:
  <command>
    test       Run the tests that installed Cadlag packages ship, with pytest.
    health     Show the platform's status and version.
    get        Read one record, or a list of records.
    lineage    Show what a record rests on.
    register   Add a record: a dataset, feature set, model, strategy version and more.
    data       Add market data.
    conform    Run an optional look-ahead check of a builder on this machine.
    train      Start a training run.
    validate   Start a validation run.
    predictions
               Start a run that computes and stores a model's predictions.
    runs       Act on pipeline runs.
    backtest   Run a research or promotion-grade backtest.
    params     Change a strategy version's parameters.
    strategy   Change a strategy version's status.
    deploy     Act on paper deployments; the ID of a live one is refused.
    session    Act on paper sessions; the ID of a live one is refused.
    live       Commands a person runs on a live session.
    mcp        Start an MCP server that offers these research commands to an agent.
    instance   Run the persistent runtime instance.
    maintenance
               Run manual data-retention and housekeeping tasks.

options:
  -h, --help   show this help message and exit
```

## `cadlag test`

```text
usage: cadlag test [-h] [-v] [-m MARKERS]

options:
  -h, --help            show this help message and exit
  -v, --verbose         Verbose pytest output.
  -m MARKERS, --markers MARKERS
                        pytest marker expression.
```

## `cadlag health`

```text
usage: cadlag health [-h] [--url URL] [--json] [--read-timeout SECONDS]

Show the platform's status and version.

Exit code 0 means the platform answered: read "status" (healthy or degraded)
and "dependencies" in the answer.
Exit code 1 means it answered with an HTTP error, as it does (503) while it
cannot reach its database.

options:
  -h, --help            show this help message and exit
  --url URL             The platform's address (default: the CADLAG_BASE_URL variable,
                        else http://localhost:8000).
  --json                Write the result as one JSON object.
  --read-timeout SECONDS
                        How long each request waits for the platform's answer, above 0
                        and at most 3600 seconds (default: 30).
```

## `cadlag get`

```text
usage: cadlag get [-h] [--filter KEY=VALUE] [--url URL] [--json]
                  [--read-timeout SECONDS]
                  KIND [ID]

Read one record by its ID, or a kind's list when no ID is given.

The deployment and session kinds show paper deployments and sessions only:
their lists hold no others, and the ID of a live one is refused.

Kinds, with what ID names and the --filter keys of the list:

  strategy
      ID: strategy version ID
      list filters: status, symbol, limit, offset
  strategy-bindings
      ID: strategy version ID (required)
  model
      ID: model ID
      list filters: status, framework, limit, offset
  model-config
      ID: model ID (required)
  dataset
      ID: dataset ID
      list filters: symbol, data_type, limit, offset
  dataset-version
      ID: dataset version ID
      list filters: dataset_id (required), status
  feature-set
      ID: feature set ID
      list filters: limit, offset
  feature-set-version
      ID: feature-set version ID
      list filters: definition_id, status
  label-set
      ID: label set ID
      list filters: limit, offset
  label-set-version
      ID: label-set version ID
      list filters: definition_id, feature_set_version_id, status, limit, offset
  validation-report
      ID: report ID
      list filters: report_type, strategy_version_id, model_version_id, limit
  promotion-status
      ID: strategy version ID (required)
  backtest-result
      ID: backtest run ID
      list filters: strategy_version_id, limit, offset
  backtest-sweep
      ID: the sweep's parent run ID
      list filters: strategy_version_id, limit, offset
  backtest-comparison
      ID: backtest run IDs joined by commas (required)
  pipeline-run
      ID: pipeline run ID
      list filters: status, pipeline_type, limit, offset
  experiment
      ID: experiment ID
      list filters: status, model_version, limit, offset
  risk-profile
      ID: risk profile ID
      list filters: active_only
  config
      ID: dotted configuration key
      list filters: none
  catalog
      list filters: none
  deployment
      ID: paper deployment ID
      list filters: status, limit, offset
  session
      ID: paper session ID
      list filters: deployment_id, status, limit, offset
  session-positions
      ID: paper session ID (required)
  session-orders
      ID: paper session ID (required)
  session-fills
      ID: paper session ID (required)
  session-metrics
      ID: paper session ID (required)

positional arguments:
  KIND                  The kind of record, from the list above.
  ID                    The record to read; without it, the kind's list.

options:
  -h, --help            show this help message and exit
  --filter KEY=VALUE    Narrow a list by one of its filters; repeat it for more than
                        one.
  --url URL             The platform's address (default: the CADLAG_BASE_URL variable,
                        else http://localhost:8000).
  --json                Write the result as one JSON object.
  --read-timeout SECONDS
                        How long each request waits for the platform's answer, above 0
                        and at most 3600 seconds (default: 30).
```

## `cadlag lineage`

```text
usage: cadlag lineage [-h] <subcommand> ...

Show what a record rests on.

positional arguments:
  <subcommand>
    inspect     Walk a record to every record it rests on.

options:
  -h, --help    show this help message and exit
```

## `cadlag lineage inspect`

```text
usage: cadlag lineage inspect [-h] [--url URL] [--json] [--read-timeout SECONDS]
                              KIND ID

Walk a record to every record it rests on, and show them as one tree.

It follows the IDs each record holds: strategy version, validated backtest run,
models, dataset, feature-set and label-set versions, and risk profile. A strategy
version also shows its validation reports and promotion status, and a model its
PREDICTIVE reports (the newest 1000 of each). Deployments and sessions are
never read.

Each node holds "kind", "id", "via" (the link that led to it), "record" and
"children". A record reached again is a node with "repeat" true and no record.

positional arguments:
  KIND                  One of validation-report, backtest-result, pipeline-run,
                        strategy, model.
  ID                    The record to start from.

options:
  -h, --help            show this help message and exit
  --url URL             The platform's address (default: the CADLAG_BASE_URL variable,
                        else http://localhost:8000).
  --json                Write the result as one JSON object.
  --read-timeout SECONDS
                        How long each request waits for the platform's answer, above 0
                        and at most 3600 seconds (default: 30).
```

## `cadlag register`

```text
usage: cadlag register [-h] [--url URL] [--json] [--read-timeout SECONDS]
                       [--file PATH]
                       KIND [ID]

Add one record.

The body is one JSON object, sent as it is to the kind's route. The platform
answers a wrong or missing key with an error that names it. The ID of a parent
record is an argument, not a key of the body.

Kinds, with the route that takes the body and what ID names:

  dataset
      body: POST /api/v1/datasets/
  dataset-version
      body: POST /api/v1/datasets/{id}/freeze
      ID: the dataset to freeze (required)
  feature-set
      body: POST /api/v1/feature-sets/
  feature-set-version
      body: POST /api/v1/feature-sets/{id}/versions
      ID: the feature set (required)
  model
      body: POST /api/v1/models/
  strategy
      body: POST /api/v1/strategies/
  risk-profile
      body: POST /api/v1/risk/profiles
  experiment
      body: POST /api/v1/experiments
  experiment-metric
      body: POST /api/v1/experiments/{id}/metrics
      ID: the experiment (required)

positional arguments:
  KIND                  The kind of record, from the list above.
  ID                    The parent record, for the kinds that name one.

options:
  -h, --help            show this help message and exit
  --url URL             The platform's address (default: the CADLAG_BASE_URL variable,
                        else http://localhost:8000).
  --json                Write the result as one JSON object.
  --read-timeout SECONDS
                        How long each request waits for the platform's answer, above 0
                        and at most 3600 seconds (default: 30).
  --file PATH           The file that holds the body, one JSON object (the body of the
                        kind's register route). Without it the body is read from
                        standard input.
```

## `cadlag data`

```text
usage: cadlag data [-h] <subcommand> ...

Add market data.

positional arguments:
  <subcommand>
    ingest      Ingest bars, keeping the stored ones.

options:
  -h, --help    show this help message and exit
```

## `cadlag data ingest`

```text
usage: cadlag data ingest [-h] [--url URL] [--json] [--read-timeout SECONDS]
                          [--file PATH]

Ingest bars of one symbol and interval.

A stored bar is kept as it is, and only times not yet stored are added. A body
that sets on_existing to anything but "keep" is refused.

An ingest answers when its work is done, and can first wait for another one of
the same bars, by default for up to 300 seconds. Pass a longer --read-timeout
when it may take more than the default. After a timeout or an HTTP 500, bars may
have been stored; the same ingest is safe to repeat.

options:
  -h, --help            show this help message and exit
  --url URL             The platform's address (default: the CADLAG_BASE_URL variable,
                        else http://localhost:8000).
  --json                Write the result as one JSON object.
  --read-timeout SECONDS
                        How long each request waits for the platform's answer, above 0
                        and at most 3600 seconds (default: 30).
  --file PATH           The file that holds the body, one JSON object (POST
                        /api/v1/data/ingest). Without it the body is read from
                        standard input.
```

## `cadlag conform`

```text
usage: cadlag conform [-h] <subcommand> ...

Run an optional look-ahead check of a builder on this machine.

positional arguments:
  <subcommand>
    feature     Check a feature builder for look-ahead, on this machine.
    label       Check a label builder's look-ahead bound, on this machine.

options:
  -h, --help    show this help message and exit
```

## `cadlag conform feature`

```text
usage: cadlag conform feature [-h] --builder IMPORT_PATH --group-key KEY --data PATH
                              [--cut-points N,...] [--tolerance X] [--timeout SECONDS]
                              [--url URL] [--json] [--file PATH]

Run an optional check of a feature builder on this machine.

The check computes one feature group on the whole input and again on some of its
leading rows. A value that changes when later rows are added is look-ahead. It
samples the rows, so it can find look-ahead but cannot prove there is none.

The body is the group's configuration, for example
{"settings": [{"name": ["rsi_14"], "timeperiod": 14}]}. A time without an offset
is read as UTC. The builder runs in a process of its own, started in the working
directory, and what it prints is part of the result. Nothing is sent to the
platform.

options:
  -h, --help            show this help message and exit
  --builder IMPORT_PATH
                        The builder's class, as package.module:ClassName; it is
                        created with no arguments.
  --group-key KEY       The feature group's key.
  --data PATH           A .parquet or .csv file of bars: timestamp, open, high, low,
                        close, volume and any other column.
  --cut-points N,...    The numbers of leading rows to recompute on (default: about
                        24, spread over the input).
  --tolerance X         How far a recomputed value may differ, absolute and relative
                        (default: 1e-09).
  --timeout SECONDS     Stop the check after this long, at most 3600 seconds (default:
                        300).
  --url URL             The platform's address (default: the CADLAG_BASE_URL variable,
                        else http://localhost:8000).
  --json                Write the result as one JSON object.
  --file PATH           The file that holds the body, one JSON object
                        (FeatureGroupDef). Without it the body is read from standard
                        input.
```

## `cadlag conform label`

```text
usage: cadlag conform label [-h] --data PATH [--check-rows N] [--timeout SECONDS]
                            [--url URL] [--json] [--file PATH]

Run an optional check of a label builder on this machine.

The check computes the labels on the whole input, and some of them again without
the rows beyond the label's horizon. A label that changes reads further ahead than
it says. It samples the rows, so it can find such a label but cannot prove there is
none.

The body is the label spec, in the form of a training request's "label":
{"name": ..., "builder": "package.module:ClassName", "params": {...}}. A time
without an offset is read as UTC. The builder runs in a process of its own,
started in the working directory, and what it prints is part of the result.
Nothing is sent to the platform.

options:
  -h, --help         show this help message and exit
  --data PATH        A .parquet or .csv file of a feature frame: timestamp and numeric
                     columns.
  --check-rows N     How many rows to recompute, at least 2 (default: 5).
  --timeout SECONDS  Stop the check after this long, at most 3600 seconds (default:
                     300).
  --url URL          The platform's address (default: the CADLAG_BASE_URL variable,
                     else http://localhost:8000).
  --json             Write the result as one JSON object.
  --file PATH        The file that holds the body, one JSON object (LabelSpec).
                     Without it the body is read from standard input.
```

## `cadlag train`

```text
usage: cadlag train [-h] [--wait] [--wait-timeout SECONDS] [--url URL] [--json]
                    [--read-timeout SECONDS] [--file PATH]

Start a training run and show it.

The run is shown as it starts; "cadlag get pipeline-run" reads it later. With
"chain_validation" true in the body, the run validates its model when training
ends. A body with a key starting "chained_" is refused.

options:
  -h, --help            show this help message and exit
  --wait                Read the run every 5 seconds until it ends. Exit code 1 means
                        it failed or was cancelled.
  --wait-timeout SECONDS
                        With --wait, how long to wait before leaving the run going,
                        with exit code 3 (default: 3600).
  --url URL             The platform's address (default: the CADLAG_BASE_URL variable,
                        else http://localhost:8000).
  --json                Write the result as one JSON object.
  --read-timeout SECONDS
                        How long each request waits for the platform's answer, above 0
                        and at most 3600 seconds (default: 30).
  --file PATH           The file that holds the body, one JSON object (POST
                        /api/v1/pipeline/training). Without it the body is read from
                        standard input.
```

## `cadlag validate`

```text
usage: cadlag validate [-h] [--wait] [--wait-timeout SECONDS] [--url URL] [--json]
                       [--read-timeout SECONDS] [--file PATH]

Start a validation run and show it.

The run is shown as it starts; "cadlag get pipeline-run" reads it later. It
writes the TRADING report only: the PREDICTIVE evidence of a model comes from a
training run with "chain_validation". A body with a key starting "chained_" is
refused.

options:
  -h, --help            show this help message and exit
  --wait                Read the run every 5 seconds until it ends. Exit code 1 means
                        it failed or was cancelled.
  --wait-timeout SECONDS
                        With --wait, how long to wait before leaving the run going,
                        with exit code 3 (default: 3600).
  --url URL             The platform's address (default: the CADLAG_BASE_URL variable,
                        else http://localhost:8000).
  --json                Write the result as one JSON object.
  --read-timeout SECONDS
                        How long each request waits for the platform's answer, above 0
                        and at most 3600 seconds (default: 30).
  --file PATH           The file that holds the body, one JSON object (POST
                        /api/v1/pipeline/validation). Without it the body is read from
                        standard input.
```

## `cadlag predictions`

```text
usage: cadlag predictions [-h] [--wait] [--wait-timeout SECONDS] [--url URL] [--json]
                          [--read-timeout SECONDS] [--file PATH]

Start a run that computes and stores a model's predictions, and show it.

The run is shown as it starts; "cadlag get pipeline-run" reads it later. The
body can leave out "feature_set_version_id": the run then picks a version that
fits, or builds one.

options:
  -h, --help            show this help message and exit
  --wait                Read the run every 5 seconds until it ends. Exit code 1 means
                        it failed or was cancelled.
  --wait-timeout SECONDS
                        With --wait, how long to wait before leaving the run going,
                        with exit code 3 (default: 3600).
  --url URL             The platform's address (default: the CADLAG_BASE_URL variable,
                        else http://localhost:8000).
  --json                Write the result as one JSON object.
  --read-timeout SECONDS
                        How long each request waits for the platform's answer, above 0
                        and at most 3600 seconds (default: 30).
  --file PATH           The file that holds the body, one JSON object (POST
                        /api/v1/pipeline/predictions/materialize). Without it the body
                        is read from standard input.
```

## `cadlag runs`

```text
usage: cadlag runs [-h] <subcommand> ...

Act on pipeline runs.

positional arguments:
  <subcommand>
    cancel      Ask the platform to cancel a pipeline run.

options:
  -h, --help    show this help message and exit
```

## `cadlag runs cancel`

```text
usage: cadlag runs cancel [-h] [--url URL] [--json] [--read-timeout SECONDS] ID

Ask the platform to cancel a pipeline run.

The answer is the run as it is when the request is read, which can be before it
ends: read its end with "cadlag get pipeline-run". A feature build that a
predictions run has started finishes first.

positional arguments:
  ID                    The pipeline run's ID.

options:
  -h, --help            show this help message and exit
  --url URL             The platform's address (default: the CADLAG_BASE_URL variable,
                        else http://localhost:8000).
  --json                Write the result as one JSON object.
  --read-timeout SECONDS
                        How long each request waits for the platform's answer, above 0
                        and at most 3600 seconds (default: 30).
```

## `cadlag backtest`

```text
usage: cadlag backtest [-h] [--promotion-grade] [--url URL] [--json]
                       [--read-timeout SECONDS] [--file PATH]
                       MODE

Run one backtest and show its result.

MODE sets the body's "mode", and --promotion-grade sets "promotion_grade" to
true; each replaces the same key of the body.

A backtest answers when it is done. Pass a longer --read-timeout when it may
take more than the default. After a timeout the run may still finish; read it
with "cadlag get backtest-result".

positional arguments:
  MODE                  The backtest's mode: research or simulation.

options:
  -h, --help            show this help message and exit
  --promotion-grade     Ask for a promotion-grade run.
  --url URL             The platform's address (default: the CADLAG_BASE_URL variable,
                        else http://localhost:8000).
  --json                Write the result as one JSON object.
  --read-timeout SECONDS
                        How long each request waits for the platform's answer, above 0
                        and at most 3600 seconds (default: 30).
  --file PATH           The file that holds the body, one JSON object (POST
                        /api/v1/backtest/run). Without it the body is read from
                        standard input.
```

## `cadlag params`

```text
usage: cadlag params [-h] <subcommand> ...

Change a strategy version's parameters.

positional arguments:
  <subcommand>
    stage       Write a strategy version's next parameter revision.

options:
  -h, --help    show this help message and exit
```

## `cadlag params stage`

```text
usage: cadlag params stage [-h] [--url URL] [--json] [--read-timeout SECONDS]
                           [--file PATH]
                           STRATEGY

Write the next parameter revision of a strategy version.

The body is {"selected_params": <object or null>}: the parameter values
themselves, not the path of a file. A running session keeps the values it
started with until it is resumed on a named revision.

positional arguments:
  STRATEGY              The strategy version's ID.

options:
  -h, --help            show this help message and exit
  --url URL             The platform's address (default: the CADLAG_BASE_URL variable,
                        else http://localhost:8000).
  --json                Write the result as one JSON object.
  --read-timeout SECONDS
                        How long each request waits for the platform's answer, above 0
                        and at most 3600 seconds (default: 30).
  --file PATH           The file that holds the body, one JSON object (PUT
                        /api/v1/strategies/{id}/params). Without it the body is read
                        from standard input.
```

## `cadlag strategy`

```text
usage: cadlag strategy [-h] <subcommand> ...

Change a strategy version's status.

positional arguments:
  <subcommand>
    status      Move a strategy version between statuses.

options:
  -h, --help    show this help message and exit
```

## `cadlag strategy status`

```text
usage: cadlag strategy status [-h] [--run RUN] [--reason TEXT] [--url URL] [--json]
                              [--read-timeout SECONDS]
                              ID STATUS

Move a strategy version to another status and show the version.

STATUS is REGISTERED, TESTING, VALIDATED or PAPER_TRADING. Naming the status the
version already has, with --run, re-baselines it on that run. The platform
checks each move and answers one it does not allow with an error.

The command refuses a move to LIVE or RETIRED, any change of a LIVE version, and
any change of a version that has a live session that is not STOPPED or ERROR. A
person makes those changes through the SDK.

positional arguments:
  ID                    The strategy version's ID.
  STATUS                The status to move to, in capitals.

options:
  -h, --help            show this help message and exit
  --run RUN             The promotion-grade backtest run that a move to VALIDATED or a
                        re-baseline rests on.
  --reason TEXT         Why the status changes, kept with the change.
  --url URL             The platform's address (default: the CADLAG_BASE_URL variable,
                        else http://localhost:8000).
  --json                Write the result as one JSON object.
  --read-timeout SECONDS
                        How long each request waits for the platform's answer, above 0
                        and at most 3600 seconds (default: 30).
```

## `cadlag deploy`

```text
usage: cadlag deploy [-h] <subcommand> ...

Act on paper deployments; the ID of a live one is refused.

positional arguments:
  <subcommand>
    paper       Start a paper deployment.
    stop        Stop a paper deployment.
    add-chain   Add a chain to a paper deployment.
    remove-chain
                Remove a chain from a paper deployment.

options:
  -h, --help    show this help message and exit
```

## `cadlag deploy paper`

```text
usage: cadlag deploy paper [-h] [--url URL] [--json] [--read-timeout SECONDS]
                           [--file PATH]

Start a paper deployment and show it.

The command sets the body's "mode" to paper itself, and refuses a body that
holds that key.

options:
  -h, --help            show this help message and exit
  --url URL             The platform's address (default: the CADLAG_BASE_URL variable,
                        else http://localhost:8000).
  --json                Write the result as one JSON object.
  --read-timeout SECONDS
                        How long each request waits for the platform's answer, above 0
                        and at most 3600 seconds (default: 30).
  --file PATH           The file that holds the body, one JSON object (POST
                        /api/v1/deployments/, without its mode). Without it the body
                        is read from standard input.
```

## `cadlag deploy stop`

```text
usage: cadlag deploy stop [-h] [--url URL] [--json] [--read-timeout SECONDS] ID

Stop a paper deployment, closing out its sessions first.

The ID of a live deployment is refused. The platform can wait up to 10 seconds
for each session: pass a longer --read-timeout for a deployment of several
chains. After a timeout, read the deployment again before repeating the stop.

positional arguments:
  ID                    The paper deployment's ID.

options:
  -h, --help            show this help message and exit
  --url URL             The platform's address (default: the CADLAG_BASE_URL variable,
                        else http://localhost:8000).
  --json                Write the result as one JSON object.
  --read-timeout SECONDS
                        How long each request waits for the platform's answer, above 0
                        and at most 3600 seconds (default: 30).
```

## `cadlag deploy add-chain`

```text
usage: cadlag deploy add-chain [-h] [--url URL] [--json] [--read-timeout SECONDS]
                               [--file PATH]
                               ID

Add a chain to a paper deployment and show the deployment.

The ID of a live deployment is refused.

positional arguments:
  ID                    The paper deployment's ID.

options:
  -h, --help            show this help message and exit
  --url URL             The platform's address (default: the CADLAG_BASE_URL variable,
                        else http://localhost:8000).
  --json                Write the result as one JSON object.
  --read-timeout SECONDS
                        How long each request waits for the platform's answer, above 0
                        and at most 3600 seconds (default: 30).
  --file PATH           The file that holds the body, one JSON object (POST
                        /api/v1/deployments/{id}/chains). Without it the body is read
                        from standard input.
```

## `cadlag deploy remove-chain`

```text
usage: cadlag deploy remove-chain [-h] [--url URL] [--json] [--read-timeout SECONDS]
                                  ID CHAIN

Remove a chain from a paper deployment, closing out its session first.

The ID of a live deployment is refused. Repeating a removal that completed
changes nothing.

positional arguments:
  ID                    The paper deployment's ID.
  CHAIN                 The chain's ID, as the deployment shows it.

options:
  -h, --help            show this help message and exit
  --url URL             The platform's address (default: the CADLAG_BASE_URL variable,
                        else http://localhost:8000).
  --json                Write the result as one JSON object.
  --read-timeout SECONDS
                        How long each request waits for the platform's answer, above 0
                        and at most 3600 seconds (default: 30).
```

## `cadlag session`

```text
usage: cadlag session [-h] <subcommand> ...

Act on paper sessions; the ID of a live one is refused.

positional arguments:
  <subcommand>
    pause       Pause a paper session.
    resume      Resume a paused paper session.

options:
  -h, --help    show this help message and exit
```

## `cadlag session pause`

```text
usage: cadlag session pause [-h] [--url URL] [--json] [--read-timeout SECONDS] ID

Pause a paper session and show it.

The ID of a live session is refused.

positional arguments:
  ID                    The paper session's ID.

options:
  -h, --help            show this help message and exit
  --url URL             The platform's address (default: the CADLAG_BASE_URL variable,
                        else http://localhost:8000).
  --json                Write the result as one JSON object.
  --read-timeout SECONDS
                        How long each request waits for the platform's answer, above 0
                        and at most 3600 seconds (default: 30).
```

## `cadlag session resume`

```text
usage: cadlag session resume [-h] [--revision N] [--url URL] [--json]
                             [--read-timeout SECONDS]
                             ID

Resume a paused paper session and show it.

Without --revision the session keeps its own parameter revision and values. The
ID of a live session is refused.

positional arguments:
  ID                    The paper session's ID.

options:
  -h, --help            show this help message and exit
  --revision N          Move the session to this parameter revision, the strategy
                        version's current one.
  --url URL             The platform's address (default: the CADLAG_BASE_URL variable,
                        else http://localhost:8000).
  --json                Write the result as one JSON object.
  --read-timeout SECONDS
                        How long each request waits for the platform's answer, above 0
                        and at most 3600 seconds (default: 30).
```

## `cadlag live`

```text
usage: cadlag live [-h] <subcommand> ...

Commands a person runs on a live session.

positional arguments:
  <subcommand>
    confirm-params
                  Resume a live session on a parameter revision, after showing what
                  changes.

options:
  -h, --help      show this help message and exit
```

## `cadlag live confirm-params`

```text
usage: cadlag live confirm-params [-h] --session ID --revision N [--url URL]
                                  [--read-timeout SECONDS]

Resume a live session on a parameter revision, after showing what changes.

The command shows, key by key, the values the session trades and the values of
the revision, and asks you to type the revision number. Any other answer changes
nothing. On a match it pauses a RUNNING session and resumes it on the revision.

It runs only on a terminal, for a live session that is RUNNING or PAUSED, and for
the strategy version's current revision. If the pause fails, it does not resume;
if either step fails, it reads the session and shows its status.

options:
  -h, --help            show this help message and exit
  --session ID          The live session's ID.
  --revision N          The parameter revision: the strategy version's current one.
  --url URL             The platform's address (default: the CADLAG_BASE_URL variable,
                        else http://localhost:8000).
  --read-timeout SECONDS
                        How long each request waits for the platform's answer, above 0
                        and at most 3600 seconds (default: 30).
```

## `cadlag mcp`

```text
usage: cadlag mcp [-h] [--url URL]

Start an MCP server that offers the research commands as tools.

An agent's MCP client starts this command and talks to it over standard input
and output. The server opens no network port, and it offers no live tools.

It needs the optional mcp extra: pip install "cadlag-sdk[mcp]".

options:
  -h, --help  show this help message and exit
  --url URL   The platform's address (default: the CADLAG_BASE_URL variable, else
              http://localhost:8000).
```

## `cadlag instance`

```text
usage: cadlag instance [-h] <command> ...

positional arguments:
  <command>
    start     Check the instance's database and lakehouse, then start the server.

options:
  -h, --help  show this help message and exit
```

## `cadlag instance start`

```text
usage: cadlag instance start [-h] [--upgrade] [--check-only] [--requirements FILE]
                             [--constraints FILE] [--overlay DIR]

options:
  -h, --help           show this help message and exit
  --upgrade            Migrate a database that is behind the platform's schema to the
                       current one before serving (default: on when
                       CADLAG_INSTANCE_UPGRADE is 1 or true).
  --check-only         Check the instance, with the migration that --upgrade permits,
                       print the outcome and exit without preparing the overlay or
                       starting the server.
  --requirements FILE  Install this requirements file into the overlay of user
                       packages before serving; needs --constraints and --overlay
                       (default: CADLAG_INSTANCE_REQUIREMENTS; none skips the
                       overlay).
  --constraints FILE   The constraints file the overlay installs under (default:
                       CADLAG_INSTANCE_CONSTRAINTS).
  --overlay DIR        The directory that holds the overlay (default:
                       CADLAG_INSTANCE_OVERLAY).
```

## `cadlag maintenance`

```text
usage: cadlag maintenance [-h] <command> ...

positional arguments:
  <command>
    purge-questdb    Delete expired rows from QuestDB WAL tables. Refuses an age below
                     retention.questdb_hot_days.
    purge-registry   Hard-delete expired terminal registry entities.
    purge-predictions
                     Delete expired PostgreSQL prediction-cache rows.
    compact-ohlcv    Merge each month's OHLCV Parquet files into one file.
    purge-replaced   Delete the prior-content files of OHLCV replaces older than DAYS.
    resync-questdb   Bring QuestDB into step with Parquet for pending ranges.

options:
  -h, --help         show this help message and exit
```

## `cadlag maintenance purge-questdb`

```text
usage: cadlag maintenance purge-questdb [-h] [--older-than DAYS] [--dry-run]

options:
  -h, --help         show this help message and exit
  --older-than DAYS  Retention threshold.
  --dry-run          Report rows without deleting them.
```

## `cadlag maintenance purge-registry`

```text
usage: cadlag maintenance purge-registry [-h] [--older-than DAYS]
                                         [--entity-type {all,models,strategies,datasets,features,labels,pipelines,sessions,predictions}]
                                         [--dry-run] [--yes]

options:
  -h, --help            show this help message and exit
  --older-than DAYS     Retention threshold.
  --entity-type {all,models,strategies,datasets,features,labels,pipelines,sessions,predictions}
                        Limit the purge to one entity family (default: all).
  --dry-run             Report candidates without deleting them.
  --yes                 Skip the irreversible-action confirmation.
```

## `cadlag maintenance purge-predictions`

```text
usage: cadlag maintenance purge-predictions [-h] [--older-than DAYS] [--dry-run]
                                            [--yes]

options:
  -h, --help         show this help message and exit
  --older-than DAYS  Retention threshold.
  --dry-run          Report rows without deleting them.
  --yes              Skip the irreversible-action confirmation.
```

## `cadlag maintenance compact-ohlcv`

```text
usage: cadlag maintenance compact-ohlcv [-h] [--symbol S] [--interval I]
                                        [--month YYYY-MM] [--dry-run]

options:
  -h, --help       show this help message and exit
  --symbol S       Compact only this symbol.
  --interval I     Compact only this interval.
  --month YYYY-MM  Compact only this month.
  --dry-run        Print the months that would be compacted without writing.
```

## `cadlag maintenance purge-replaced`

```text
usage: cadlag maintenance purge-replaced [-h] --older-than DAYS [--dry-run] [--yes]

options:
  -h, --help         show this help message and exit
  --older-than DAYS  Remove files whose ingestion is older than DAYS days.
  --dry-run          Report files without deleting them.
  --yes              Skip the irreversible-action confirmation.
```

## `cadlag maintenance resync-questdb`

```text
usage: cadlag maintenance resync-questdb [-h] [--symbol S] [--interval I] [--dry-run]

options:
  -h, --help    show this help message and exit
  --symbol S    Resync only this symbol.
  --interval I  Resync only this interval.
  --dry-run     List the pending ranges without writing.
```

## `cadlag-starter-ingest-mt5`

```text
usage: cadlag-starter-ingest-mt5 [-h] [--base-url BASE_URL]
                                 [--source {broker,csv,parquet,api}]
                                 [--source-id SOURCE_ID] --symbol SYMBOL --interval
                                 INTERVAL --start-date START_DATE --end-date END_DATE
                                 [--dataset-id DATASET_ID]
                                 [--dataset-name DATASET_NAME] [--file-path FILE_PATH]
                                 [--verify-readback]
                                 [--readback-source READBACK_SOURCE]

Ingest OHLCV data from an MT5 broker registration.

options:
  -h, --help            show this help message and exit
  --base-url BASE_URL   Cadlag API base URL.
  --source {broker,csv,parquet,api}
  --source-id SOURCE_ID
                        Broker registration key or source routing handle.
  --symbol SYMBOL       Trading symbol to ingest.
  --interval INTERVAL   Bar interval such as H1 or D1.
  --start-date START_DATE
                        Inclusive start date, ISO format.
  --end-date END_DATE   Inclusive end date, ISO format.
  --dataset-id DATASET_ID
                        Existing dataset family ID.
  --dataset-name DATASET_NAME
                        Dataset family name to resolve or create.
  --file-path FILE_PATH
                        CSV or Parquet path when using file-backed sources.
  --verify-readback     Query OHLCV rows after ingest.
  --readback-source READBACK_SOURCE
                        Readback source selector for the SDK data query.
```
