# Coding agents: the command line and the MCP server



A coding agent can do research on your Cadlag instance in two ways:

- **On the command line**, with the `cadlag` command that `cadlag-sdk` installs. Each research command can write its result as JSON.
- **Through MCP**, the Model Context Protocol, with `cadlag mcp`. Your agent's client starts this server, which offers the same commands as tools.

Both act on paper deployments and paper sessions only, and the MCP server offers no live tools.

**The tool list is not a security boundary.** It limits what an agent is offered. The platform's API has no authentication, so an agent that has a shell, or whose code the server runs (a trainer, a strategy, a builder), can reach every route. Give an agent the access you would give a person at your keyboard.

## 1. Install

You need a running Cadlag instance, and Python 3.11 or 3.12 on the machine where the agent runs. Install the SDK with its `mcp` extra there, in a virtual environment, and not in the Docker instance:

```bash
python -m pip install "cadlag-sdk[mcp]==1.2.0"
```

The extra is needed for `cadlag mcp` only. Every other command works without it.

The commands and the server call `http://localhost:8000` unless you name another address, with `--url` or with the environment variable `CADLAG_BASE_URL`. Check the connection first:

```bash
cadlag health
cadlag health --url http://127.0.0.1:8000 --json
```

## 2. Connect an agent to the MCP server

You do not start the server yourself. You tell your agent's client how to, and the client starts `cadlag mcp` beside the agent and talks to it over standard input and output. The server opens no network port.

Most clients read a JSON configuration of this form; your client's documentation says where it goes:

```json
{
  "mcpServers": {
    "cadlag": {
      "command": "cadlag",
      "args": ["mcp", "--url", "http://127.0.0.1:8000"]
    }
  }
}
```

A client often starts without your virtual environment. If it does not find `cadlag`, give the full path of the command as `command`, which `which cadlag` prints in the environment.

The server exits at once with code 2 when it cannot start, and its message on standard error says why: the extra is not installed, or the address does not start with `http://` or `https://`, or holds a `?` or a `#`. Your client's log shows the message.

## 3. The commands and their tools

| Command | Tool | What it does |
|---|---|---|
| `cadlag health` | `health` | Shows the platform's status and version |
| `cadlag get KIND [ID]` | `get` | Reads one record, or a kind's list |
| `cadlag lineage inspect KIND ID` | `lineage` | Shows every record that a record rests on |
| `cadlag register KIND [ID]` | `register` | Adds a record |
| `cadlag data ingest` | `ingest` | Ingests bars, and keeps the stored ones |
| `cadlag conform feature` | `conform_feature` | Checks a feature builder for look-ahead, on this machine |
| `cadlag conform label` | `conform_label` | Checks a label builder's look-ahead bound, on this machine |
| `cadlag train` | `train` | Starts a training run |
| `cadlag validate` | `validate` | Starts a validation run |
| `cadlag predictions` | `materialize_predictions` | Starts a run that computes and stores a model's predictions |
| `cadlag runs cancel ID` | `cancel_run` | Asks the platform to cancel a run |
| `cadlag backtest research` or `simulation` | `backtest` | Runs a backtest |
| `cadlag params stage STRATEGY` | `stage_params` | Writes a strategy version's next parameter revision |
| `cadlag strategy status ID STATUS` | `set_strategy_status` | Moves a strategy version between statuses |
| `cadlag deploy paper` | `paper_deploy` | Starts a paper deployment |
| `cadlag deploy stop ID` | `paper_stop` | Stops a paper deployment |
| `cadlag deploy add-chain ID` | `paper_add_chain` | Adds a chain to a paper deployment |
| `cadlag deploy remove-chain ID CHAIN` | `paper_remove_chain` | Removes a chain from a paper deployment |
| `cadlag session pause ID` | `paper_pause` | Pauses a paper session |
| `cadlag session resume ID` | `paper_resume` | Resumes a paper session |

`--help` on a command describes it. The help of `get` lists every kind of record with its filters, and the help of `register` every kind with its route.

**Arguments.** A tool's arguments have its command's names, with underscores: `--group-key` is `group_key`. A filter is a `KEY=VALUE` text in both. These two read the same list:

```bash
cadlag get pipeline-run --filter status=COMPLETED --filter limit=20 --json
```

```json
{"name": "get", "arguments": {"kind": "pipeline-run", "filter": ["status=COMPLETED", "limit=20"]}}
```

**Bodies.** A command that sends a request takes its body as one JSON object, from a file or from standard input. A tool takes it as its `body` argument. The body is sent as it is, so its keys are those of the platform's REST API, which your instance describes on its `/docs` page. A wrong or missing key comes back as the platform's error 422, which names it.

```bash
cadlag train --file training.json --json
cadlag backtest simulation --promotion-grade --file backtest.json --json
```

## 4. What comes back

With `--json` a command writes exactly one JSON object to standard output. A tool returns the same object as its result.

```json
{
  "ok": true,
  "command": "health",
  "data": {"status": "healthy", "version": "<version>", "dependencies": {"postgresql": "healthy", "questdb": "healthy"}},
  "warnings": []
}
```

`data` is the platform's answer. `warnings` holds each warning of the call, such as one that a validation run gives, with its type and message. Log lines go to standard error.

A call that is refused or fails holds `error` in place of `data`, and a tool's result is then marked as an error:

```json
{
  "ok": false,
  "command": "session pause",
  "error": {
    "type": "CommandRefused",
    "status_code": null,
    "message": "Session 0190a000-0000-7000-8000-000000000001 is not a paper session. This command serves paper deployments and sessions only.",
    "detail": null
  },
  "warnings": []
}
```

When the platform answered with an error, `status_code` is its HTTP status and `detail` its whole answer. Otherwise `type` says what happened:

| Type | Meaning |
|---|---|
| `CommandRefused` | The command does not serve this call; it changed nothing |
| `UsageError` | A tool's argument is wrong; no request was sent |
| `RunNotCompleted` | A run that a command waited for failed or was cancelled |
| `WaitTimeout` | A wait reached its limit; the run keeps going |
| `CheckNotCompleted` | A conformance check ended without a result |

On the command line, a wrong argument is an ordinary usage message on standard error instead, with nothing on standard output. A tool's `UsageError` says what to correct:

```json
{
  "ok": false,
  "command": "session pause",
  "error": {"type": "UsageError", "status_code": null, "message": "the argument 'id' is required", "detail": null},
  "warnings": []
}
```

**Exit codes** tell a script the same:

| Code | Meaning |
|---|---|
| 0 | Success |
| 1 | The platform answered with an error, the command refused, a check found a problem or did not complete, or a run that was waited for did not complete |
| 2 | A usage error |
| 3 | The platform could not be reached, a request timed out, or a wait reached its limit |

## 5. Runs and long calls

`train`, `validate` and `predictions` return at once, with the run as it starts. On the command line, `--wait` reads the run every 5 seconds until it ends, for at most an hour unless `--wait-timeout` says otherwise:

```bash
cadlag train --file training.json --wait --wait-timeout 1800 --json
```

A tool never waits. The agent reads the run with `get` until its status is `COMPLETED`, `FAILED` or `CANCELLED`:

```json
{"name": "get", "arguments": {"kind": "pipeline-run", "id": "0190a000-0000-7000-8000-000000000002"}}
```

Each request waits up to 30 seconds for the platform's answer. A backtest, an ingest, and a stop of a deployment answer only when their work is done, so pass a longer read timeout, up to 3600 seconds, when one may take longer. It applies to that call only.

```bash
cadlag backtest research --file backtest.json --read-timeout 600 --json
```

```json
{
  "name": "backtest",
  "arguments": {
    "mode": "research",
    "body": {"strategy_version_id": "0190a000-0000-7000-8000-000000000003"},
    "read_timeout_seconds": 600
  }
}
```

After a timeout the work may still finish on the platform. Read the record before you repeat the call.

The MCP server runs one tool call at a time, so a long call holds the calls after it. A call that has started runs to its end, even when the client cancels it.

## 6. What an agent is offered

**Paper only.** The deployment and session commands and tools serve paper deployments and paper sessions. Lists hold no others, and the ID of a live one is refused. "Paper" is Cadlag's own `paper` mode, which simulates fills. A live deployment on a broker's demo account is a live deployment.

**Adding, not replacing.** An agent can add records, ingest bars, start and cancel runs, run backtests, write parameter revisions, and act on paper deployments and sessions. These commands do not replace stored bars, update a risk profile, delete a backtest, or change the status of a model, a dataset version, a feature-set version or a label-set version.

**Strategy status.** An agent can move a strategy version between `REGISTERED`, `TESTING`, `VALIDATED` and `PAPER_TRADING`, within the platform's own rules. The command refuses:

- a move to `LIVE` or `RETIRED`, and any change of a `LIVE` version;
- any change of a version that has a live session that is not `STOPPED` or `ERROR`.

A person makes these changes with the SDK, through `client.strategies.update_status(...)`.

## 7. Validation evidence

A model's `PREDICTIVE` evidence comes from training: a training run with `"chain_validation": true` in its body also validates the model that it trained. `validate` writes the `TRADING` report only.

No command files a validation report, and every command refuses a body with a key that starts with `chained_`. A training run that chains its validation sets those keys itself.

A pass is only as strict as the criteria of the request. The validation reports record the criteria they applied, in `gate_details`. Read them, with the metrics, before you trust a `VALIDATED` status, above all when an agent wrote the request:

```bash
cadlag get validation-report --filter strategy_version_id=0190a000-0000-7000-8000-000000000003 --json
```

## 8. Checks and lineage

**Look-ahead checks.** `conform` runs the SDK's conformance check of a feature builder or a label builder on the machine where the command or the server runs. It is optional. It computes the builder's output again on parts of the input, and a value that changes shows look-ahead. It samples the rows, so it can find look-ahead but cannot prove that there is none.

```bash
cadlag conform feature --builder my_package.builders:MyBuilder --group-key my_group --data bars.csv --file group.json --json
```

The builder's package must be importable there, and a relative data path is read from the working directory. The builder runs in a process of its own, which is stopped after 300 seconds unless you pass another limit. The checks run on Linux and macOS, WSL2 included. [Write your own builder](write-your-own-builder.md) shows a builder and its check in a notebook.

**Lineage.** `lineage` shows what a result rests on: from a validation report, a backtest, a run, a strategy version or a model to the strategy version, backtest, models, dataset, feature-set and label-set versions and risk profile behind it.

```bash
cadlag lineage inspect strategy 0190a000-0000-7000-8000-000000000003 --json
```

A backtest in the tree holds its orders, fills and equity curve, so the output can be large. Start from the narrowest record that answers your question.

## 9. A research loop

This is one loop of an agent through the tools. The script of the [ML trading guide](ml-trading-development-and-deployment.md) holds a training request on sample data that you can start from. To chain a validation to it, add `chain_validation` and, for the strategy version that the run registers, `strategy_name`, `adapter_class` and `selected_params`. That guide has no validation request. The `/docs` page of your instance lists every field of both requests, `POST /api/v1/pipeline/training` and `POST /api/v1/pipeline/validation`.

1. Check the feature builder with `conform_feature`.
2. Start a training run with `train`, with `"chain_validation": true` in the body. Read the run with `get` until it ends. Its result names `chained_validation_run_id`: read that run until it ends too.
3. Validate the model once more with `validate`, on data that it was not trained on. Read the strategy version with `get`, kind `strategy`, and go on only if its status is `VALIDATED`.
4. Start a paper deployment. The tool sets the mode to paper itself, so the body has no `mode`:

    ```json
    {
      "name": "paper_deploy",
      "arguments": {"body": {"strategy_version_id": "0190a000-0000-7000-8000-000000000003", "initial_cash": 5000}}
    }
    ```

5. Write new parameter values as the version's next revision, then move the paper session to it with a pause and a resume. The answer to the first call holds the new `params_revision`:

    ```json
    {
      "name": "stage_params",
      "arguments": {
        "strategy": "0190a000-0000-7000-8000-000000000003",
        "body": {"selected_params": {"buy_threshold": 0.012, "sell_threshold": -0.012, "quantity": 1.0}}
      }
    }
    ```

    ```json
    {"name": "paper_pause", "arguments": {"id": "0190a000-0000-7000-8000-000000000004"}}
    ```

    ```json
    {"name": "paper_resume", "arguments": {"id": "0190a000-0000-7000-8000-000000000004", "revision": 1}}
    ```

[Live parameters](live-parameters.md) explains revisions, and what a session does with them.

## 10. The person's command

One command is for you and has no tool. After a strategy version's parameters have changed, a live session trades the new values only when you name their revision:

```bash
cadlag live confirm-params --session 0190a000-0000-7000-8000-000000000005 --revision 3
```

It runs in a terminal. It shows the session's values beside those of the revision, and asks you to type the revision number. It then pauses the session if it is running, and resumes it on that revision. Any other answer changes nothing.
