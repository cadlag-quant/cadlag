# Troubleshooting


The situations below are grouped by where you meet them on the end-to-end workflow. Each message is quoted as Cadlag gives it. The `…` stands for a part that differs, such as a name, a path or a number. In `… ./cadlag`, it stands for `CADLAG_HOME=…` if the instance is outside `~/cadlag`. If the instance has no `.env`, supply the same `CADLAG_HOME`, `CADLAG_INSTANCE` and `CADLAG_PORT` you used for that instance.

- The launcher, `./cadlag`, prints a refusal on one line after `cadlag:` and exits with status 1. A refusal from a check before the start changes nothing. A start that fails, with `the instance did not start` or an upgrade that does not pass its check, leaves the instance installed, with its Cadlag container stopped.
- A refusal at the start of the server is on a line that starts with `cadlag instance start:` in the Cadlag log.
- A refused API request raises an exception from `cadlag_sdk.client.exceptions` whose message is the server's. Send it again unchanged only where its entry below says so, as for a busy lock; otherwise change what the message names first.

## Starting the bundle

### The host or Docker does not meet the requirements

```text
this host is … …; ./cadlag runs on x86-64 Linux, including WSL2 with Docker Desktop
bash 4.3 or later is required (this is …)
Docker is not installed or not on PATH; install Docker Engine 20.10 or later with the Compose v2 plugin
cannot reach the Docker daemon; start Docker and try again
rootless Docker is not supported: the Cadlag container must write the workspace as your user
```

Each message names what to install, start or change. The Install page, https://docs.cadlag-quant.com/1.2.0/getting-started/install/, lists the requirements.

### The port is in use

```text
port … on 127.0.0.1 is in use; free it, or choose another API port (CADLAG_PORT at a fresh install, or in …)
```

Another program holds the port. Stop it, or choose another port: at a fresh install, `CADLAG_PORT=8100 ./cadlag up`; for an instance that exists, `CADLAG_PORT` in its `.env`, then `./cadlag up`. A client then needs `CADLAG_BASE_URL=http://127.0.0.1:8100`.

### The instance name is in use, or `.env` was lost

```text
cannot install instance …: … already exist, so another instance holds the name or this one lost its .env; restore … from a backup or a copy, run ./cadlag up --adopt to keep the data under a new .env, or run ./cadlag destroy to remove it
```

Put `.env` back from a copy, or run `./cadlag up --adopt`, which keeps the data, writes a new `.env` and starts the instance in safe start. `./cadlag destroy` removes the data instead. To run a second instance beside the first, give it its own `CADLAG_HOME`, `CADLAG_INSTANCE` and `CADLAG_PORT`.

### The instance does not start

```text
the instance did not start: …; the Cadlag container is stopped (see its log above)
```

The launcher prints the last 40 lines of the Cadlag log above this message. Find the line that starts with `cadlag instance start:`: it names the refusal, and the sections below give the common ones. `./cadlag logs cadlag` shows the whole log.

### The disk fills during the first build

Cadlag gives no message of its own: Docker or pip reports that no space is left on the device. The first `./cadlag up` builds an image of about 850 MB. Free the space, then run `./cadlag up` again.

## Instance checks

These refusals come when the server starts, on its `cadlag instance start:` line, except those about a newer bundle, which the launcher gives.

### The data-epoch marker

```text
the data-epoch marker … names data epoch …, and this platform serves data epoch …
the data-epoch marker … cannot be read (…); it belongs to another data epoch or the lakehouse is damaged
```

The instance's stored files were written by a build that keeps its data in another form, or they are damaged. Restore a backup that this bundle took, with `./cadlag restore DIR`, or [reset the instance](#a-message-says-to-reset-the-database).

### An empty database beside stored files

```text
the database is empty beside a lakehouse that holds data (a data-epoch marker or files); restore a backup, or remove the lakehouse for a fresh start
```

Restore a backup. For a fresh start, [reset the instance](#a-message-says-to-reset-the-database), which removes the stored files with the rest of the data.

### A database revision the platform does not know

```text
the database is at revision …, which this platform's migration tree does not know (the database may be older, ahead of …, or from another build)
```

This build cannot tell whether the database is older or newer from the revision alone. Start the instance with the build that wrote the database, or restore a backup that this bundle took. For a fresh start, [reset the instance](#a-message-says-to-reset-the-database), which removes all data.

### A newer bundle

```text
this bundle is version … and instance … last ran version …, so it will migrate the instance's data. Back it up first with a backup newer than the last start: run … ./cadlag down, … ./cadlag backup, then … ./cadlag up again (or … ./cadlag up --skip-backup to go on without one)
the upgrade did not pass its check (see its line above); the instance's data is as it was and no server was started
```

Follow the first message. After the second, the data is unchanged: run the instance with the bundle it last ran, and report the problem.

## Safe start and restore

### A deployment or session change in safe start

```text
The server runs in safe start, which refuses deployment and session writes. Restart it without safe start to change a deployment or a session.
```

`./cadlag restart` or `./cadlag up --allow-live` leaves safe start. After a restore, only `./cadlag up --allow-live` leaves it.

### A restart after a restore

```text
instance … is in the safe start that a restore put it in, which only … ./cadlag up --allow-live leaves; run that to resume its deployments and to start new ones, or … ./cadlag restart --safe to restart and stay in safe start
```

### A backup while a deployment runs

```text
… deployment(s) are RUNNING, and a backup holds none unless --force; stop them, or run … ./cadlag backup --force (a restore of that backup resumes them at ./cadlag up --allow-live)
```

### A restore is refused

```text
the manifest of … does not match its checksum; the backup is damaged
the typed name does not match …; nothing was replaced
a restore is in progress in …; run the same ./cadlag restore command again to complete it, or ./cadlag destroy to abandon it
```

A damaged backup cannot be restored; use another one. The typed name must be the instance's name exactly. An interrupted restore completes when you run the same command again.

### The restored instance has none of your files

There is no message. A restore brings back the instance's data and its `.env`, not `work/`. Copy `work/` from the old instance, with your packages, notebooks and files, then run `./cadlag restart` so that the packages install.

## Deployments

### A paper start on a symbol the broker does not list

```text
paper deployment refused: broker '…' lists no symbol '…', so it cannot give the strategy's bars; start on a broker that lists the symbol
```

The built-in broker, Phantom, lists `PHANTOM_EURUSD`, `PHANTOM_AAPL` and `PHANTOM_ES`. Register the strategy on one of them, or start on a broker that lists the symbol.

### A broker that is not configured

```text
paper deployment refused: broker '…' is not configured (configured brokers: …)
```

Name one of the brokers the message lists.

### Parameters that differ from the validated run

```text
strategy version … trades values that differ from validated run … (differing keys: …); send its current revision as params_revision … to trade them
params_revision … of strategy version … is not current; the current revision is …. Read the strategy again and retry
```

The [Live parameters](live-parameters.md) guide explains revisions and how to start on changed values.

### A start after you edited your code

```text
user code module '…' changed after the server loaded it. Run ./cadlag restart, then start again; the restart brings running sessions back on the files as they are then, except that when a strategy file whose SHA-256 a session's validated run recorded has changed, that session's deployment goes to ERROR with all its sessions.
validated run … cannot start: strategy module '…'… has SHA-256 …, which differs from the validated run's recorded SHA-256 …. Restore the strategy file, or validate the edited code with a new promotion-grade backtest.
```

The first message means the server holds an older copy of a module whose file you changed. After `./cadlag restart`, a running session runs the edited files, except that when a strategy file whose SHA-256 a session's validated run recorded has changed, that session's deployment goes to `ERROR` with all its sessions. Do not edit a strategy file that a session trades.

The second message means the strategy file on disk no longer matches the SHA-256 recorded by its validated run. Restore the strategy file to the validated version, or validate the edited code with a new promotion-grade backtest.

### A session in `ERROR` after a restart

The `status_reason` of the session and of its deployment says why. When the server starts, it rebuilds each running session; if that fails, the deployment and its sessions go to `ERROR` and store the error as their `status_reason`. Common reasons are a symbol that the broker no longer lists, or an edited strategy file whose SHA-256 differs from the validated run's recorded digest. Start a new deployment on a symbol the broker lists, or restore the strategy file (or validate the edited code with a new promotion-grade backtest) before starting a new deployment.

A live session in `ERROR` can still hold positions and open orders at the broker, and Cadlag no longer manages them. Close them before you start a new live deployment on that symbol, because a live start is refused while the broker account holds a position there that no active session owns. List the live sessions in `ERROR`, then close each one's positions by its ID:

```python
import os

from cadlag_sdk import CadlagClient

client = CadlagClient(base_url=os.environ["CADLAG_BASE_URL"])
for session in client.live.list_sessions(status="ERROR", mode="live"):
    print(session.id, session.deployment_id, session.status_reason)

client.live.close_positions("the session ID")
```

The REST route is `POST /api/v1/live/sessions/{id}/close-positions`. It cancels the session's open orders at the broker and closes its positions with market orders. The session stays in `ERROR`. If the call times out, its outcome is unknown: check the positions at the broker before you send it again.

```text
cannot close out session … on …: …
session … recorded broker account …, but the deployment's broker is on account …
session … has a running chain; stop the deployment or remove the chain, either closes its positions
```

The first message ends with the broker's answer, such as a rejected order while the market is closed, or says that an order was not filled within 10 seconds. Send the request again when the broker can fill the order. For the second, connect the broker to the account the session recorded. The third means the session still runs. An instance in safe start refuses the request too; see [A deployment or session change in safe start](#a-deployment-or-session-change-in-safe-start).

A stop can also fail after it has closed a session's positions, and leave the session `STOPPING`. The next start that is not a safe start sets it to `STOPPED` and sends the broker nothing. That status does not prove that nothing is left at the broker, because an order can still arrive late: check the account's open orders and positions there.

### A session the platform paused

```text
no bar for … seconds, past the stale-bar limit of … seconds
… bars in a row failed; the last error was …
the paper market orders failed: …
order … is unresolved: …
order … on … stayed unresolved at the restart
the broker's net position on … is … on account …, and the sessions' total is …
the broker is on account …, and the session recorded …
the broker is on account …, not the declared account …
```

The platform pauses a session itself when it cannot go on safely, and the session's `status_reason` says why. A session that you paused has none. The pause closed nothing: the session keeps its positions, and its open orders stay at the broker.

- **Bars.** The first message means that no bar arrived for longer than the session allows, for example over a weekend or while the broker's connection is down. The second and third mean that bars or a paper order failed, and they end with the last error. Fix that cause first.
- **An order whose outcome the broker cannot tell.** Each resume asks the broker about it again.
- **A position difference.** The broker holds another quantity on the symbol than the sessions together, for example after a trade by hand in the same account. Bring the two together at the broker.
- **Another broker account.** Connect the broker to the account that the message says the session recorded, or that the configuration declares.

Then resume the session. This lists the paused sessions with their reasons, and resumes one by its ID:

```python
import os

from cadlag_sdk import CadlagClient

client = CadlagClient(base_url=os.environ["CADLAG_BASE_URL"])
for session in client.live.list_sessions(status="PAUSED"):
    print(session.id, session.status_reason)

client.live.resume("the session ID")
```

A resume that succeeds clears the reason. A refused resume keeps it, and its error says what is still in the way. No session resumes by itself.

### A message says to reset the database

```text
the run has no recorded artifact hashes. Register a new version, or reset the database, which removes all data.
… has no stored hash. Register a new version, or reset the database, which removes all data.
Cannot … with run '…': the run has no recorded settings. Validate a new promotion-grade run, or reset the database, which removes all data.
validated run … has no recorded settings. Validate a new promotion-grade run, or reset the database, which removes all data.
```

A promotion or a start needs a record that the named dataset, feature set, model or run lacks. First take the remedy that keeps your data:

- **Register a new version** of the dataset, feature set or model that the message names, and validate the strategy on it.
- **Validate a new promotion-grade run** of the strategy, and use that run.

Reset the instance only if neither works. A reset removes all data: every dataset, feature set, label set, model, strategy, run and deployment, and the database and stored files with them. It keeps `.env`, `work/` and `backups/`. Take a backup first, with `./cadlag backup`, if you may want the data again. From the release's `cadlag-docker/` directory:

```bash
./cadlag destroy
./cadlag up
```

`destroy` asks you to type the instance name. `up` then builds the image again, which needs network access, and starts an empty instance under the same `.env`, port and workspace.

## Data ingest

### The file is not found

```text
No file at file_path '…' for source='…'
```

The server reads files from the instance's workspace. Put the file under `work/` and name its path there; a path under `work/` is the same on your machine and in the instance.

### A value that is missing or not a number

```text
Row … has no … value
Row … has … …, which is not a finite number
```

Each open, high, low, close and volume value must be a finite number. Fix the row the message names and ingest again.

### A second provider for one series

```text
The … … series holds provider '…', and the data to ingest is from …. A series holds one provider: to correct its bars from a file, name '…' as the request provider
```

### The OHLCV lock is busy

```text
OHLCV lock busy: … of … could not take its lock …. Retry later, or raise ohlcv.lock_wait_seconds.
```

Another ingest of the same symbol and interval holds the lock. Send the request again when it has ended.

## Your packages

### A requirement does not install

```text
the workspace requirements could not be installed under the image's pinned versions; the previous overlay is kept
```

The server does not start, and pip's report above this line names the package. A package may not pin another version of a package that the image holds, and may not require `tensorflow`: the image's TensorFlow is the CPU build, `tensorflow-cpu`. Fix `work/requirements.txt`, then run `./cadlag restart`.

### A label builder changed

```text
Builder '…' version '…' is already bound to different source text (stored SHA-256 …, request SHA-256 …); a changed builder module needs a new builder version.
label builder module '…' changed while this run was using it; a changed builder module needs a new builder version and a new label set name
Label set '…' already exists with a different specification; differing fields: …. A changed specification needs a new label set name.
```

When you change a label builder's module, raise its `version`. When a label set's builder, version or parameters change, give it a new name. This holds too for a builder edited while a run used it: the run has already bound the text from before the edit to that version. [Write your own builder](write-your-own-builder.md) describes edits to your own code.

### A feature or label set version is `FAILED`

The version's `status_reason` gives the error that failed its build, and it stays on the version when you archive it. In the SDK it is `version.status_reason`, on the version that `client.feature_sets.resolve_version(version_id)` or `client.label_sets.get_version(version_id)` returns. Fix the cause, then create a new feature set version, or run the training again for a label set. A version that failed before the platform began to store this reason has none: its `status_reason` is `None`.

`The server stopped before the build ended` means that the server ended while it built the version, for example because it crashed, was killed or ran out of memory. The next start marked the version `FAILED`. Create the version again, or run the training again. If the server ends again at the same build, look at the memory that the build needs. While a failed version exists, its dataset version cannot be archived, so archive the failed one first.

### A pipeline run is `CANCELLED` and you did not cancel it

```text
Pipeline run cancelled at server shutdown
Pipeline run cancelled: the server stopped before the run ended
```

The first message means that the server was shut down while the run was in progress. The second means that the server ended before it could end the run, for example because it crashed or was killed, and that the next start ended it. Nothing continues by itself: start the run again.

The start that ends a training run also looks at the experiment that the run was writing to:

- An experiment that had already ended keeps its status, so a cancelled run can have a `COMPLETED` experiment.
- An experiment that was still `RUNNING` becomes `FAILED`.
- If the run's `warnings` hold a line that starts with `The experiment's end`, the server had tried to save how the experiment ended and could not confirm it. Its status stays as it is, which can be `RUNNING`.
- If the run was started on an earlier release that did not record a run's experiment, the experiment stays as it is.

A start in safe start changes none of this. Until you leave safe start, a run or a version that a crash interrupted still shows as in progress.

### A missing extra outside the bundle

A Starter builder or trainer that needs an optional library raises an error that names the extra to install, such as `cadlag-starter[ta]`. The bundle's server has every extra; the error comes from a client or a server you installed yourself.

## Client errors and versions

The examples below read the instance's address from `CADLAG_BASE_URL`. Set it, in the shell that starts Python, to the address that `./cadlag up` prints, such as `export CADLAG_BASE_URL=http://127.0.0.1:8000`.

### The client and the server are different versions

```text
Cadlag server … and cadlag-sdk … are different releases; to use the SDK of the server's release, run: pip install "cadlag-sdk==….*"
```

On its first request, a client compares its major and minor version with the server's. When they differ it gives this warning once, as a `ServerVersionWarning`, and the call goes on. It makes no comparison when either version is a development build. To compare the full versions yourself:

```python
import os

import cadlag_sdk
from cadlag_sdk import CadlagClient

client = CadlagClient(base_url=os.environ["CADLAG_BASE_URL"])
print(client.health()["version"], cadlag_sdk.__version__)
```

Install the client of the server's version, `cadlag-sdk==1.2.0` and `cadlag-starter==1.2.0`. To turn the comparison off, pass `ClientConfig(check_server_version=False)`, with your `base_url`, as the client's `config`.

### A bad request answers with a server error

A few bad requests still answer with a server error (500) instead of a refusal of the request. Nothing was stored. Check the request against the REST reference and send it again.

### A request times out

The SDK waits 30 seconds for an answer by default. A long ingest or backtest may need more:

```python
import os

from cadlag_sdk import CadlagClient
from cadlag_sdk.client.config import ClientConfig

client = CadlagClient(config=ClientConfig(base_url=os.environ["CADLAG_BASE_URL"], read_timeout=300.0))
```

## Where to look

- `./cadlag status` shows the instance, the versions of the bundle and of the running image, its state and its workspace.
- `./cadlag logs cadlag` shows the Cadlag log; the arguments go to `docker compose logs`, so `./cadlag logs --tail 200 cadlag` shows its last 200 lines.
- [Beta status and known issues](beta-status.md) lists what this release does not do yet, and how to report a problem.
