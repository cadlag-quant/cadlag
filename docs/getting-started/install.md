# Cadlag 1.1.1 Docker runtime

This bundle runs one persistent, single-user instance of the public Cadlag
1.1.1 release (Cadlag CE) in Docker. Cadlag 1.1.1 is a
public beta. The bundle contains no Cadlag Pro source and no private-repository
mounts. You run it with the `cadlag` launcher in this directory, and use it from
your own machine with the Python client. The instance keeps its data across
restarts until you destroy it.

## Requirements

- x86-64 Linux, including WSL2 with Docker Desktop.
- Docker Engine 20.10 or later with BuildKit and the Docker Compose v2 plugin or later.
- bash 4.3 or later and GNU coreutils.
- Docker must not be rootless. The Cadlag container writes your workspace as
  your own user, which rootless Docker does not allow, so the launcher refuses
  it.
- Tested with Docker Desktop on WSL2: Engine 28.4 and Compose 2.39.
- The first `./cadlag up` builds the image, about 850 MB, so it needs network
  access to PyPI and to the PyTorch CPU wheel page. Each start builds again and can
  reuse cached layers. `wheels.lock` pins the versions and SHA-256 hashes of
  Cadlag CE, SDK and Starter. `requirements.lock` pins their dependencies for
  Python 3.11 on Linux x86-64. The database images are pinned by digest.
- For the client on your machine: Python 3.11 or 3.12 (Starter's TensorFlow
  extra installs on Python 3.11 only).

## Get the release and start it

Get this release at its tag, then run the launcher from its `cadlag-docker/`
directory:

```bash
git clone --branch v1.1.1 https://github.com/cadlag-quant/cadlag.git cadlag-1.1.1
cd cadlag-1.1.1/cadlag-docker
./cadlag up
```

Keep `cadlag-docker/` intact. The image builds from this directory alone.
Compose mounts `configs/platform.yaml` read-only at runtime. Keep each release
in its own directory, separate from the instance directory (`~/cadlag` by
default, see The instance directory). A bare `cadlag` on your `PATH` is the
SDK's command, not this launcher.

`up` checks Docker, builds the image, starts PostgreSQL, QuestDB and Cadlag,
waits until Cadlag is healthy and prints the API's URL, by default
`http://127.0.0.1:8000`. Running `./cadlag up` again changes nothing.

## Commands

| Command | What it does |
|---|---|
| `./cadlag up` | Starts the instance: a fresh install, a restart, or an interrupted first run completed |
| `./cadlag up --adopt` | Keeps the data of an instance whose `.env` is lost (see below) |
| `./cadlag up --allow-live` | Leaves safe start, which a restore, `restart --safe` or `up --adopt` puts the instance in (see Safe start) |
| `./cadlag up --skip-backup` | Starts a newer bundle without a backup newer than the last start (see Upgrading) |
| `./cadlag down` | Stops the instance and removes its containers and network. It keeps all data, the image and the instance directory |
| `./cadlag restart` | Recreates the Cadlag container, so a changed `.env` or `work/requirements.txt` takes effect. `--safe` starts it in safe start. It does not upgrade |
| `./cadlag status` | Shows the instance name, its directory and workspace, the bundle's version, the running image's version and the state |
| `./cadlag logs [ARGS]` | Shows the services' logs; the arguments go to `docker compose logs` |
| `./cadlag backup` | Writes a backup of the instance; `--to DIR` names the directory it goes under, `--force` backs up an instance with a running deployment (see Backup) |
| `./cadlag restore DIR` | Builds a new instance from a backup, or with `--replace` replaces the data of this one (see Restore) |
| `./cadlag destroy` | Removes the instance's containers, its image, its data volumes and the launcher's records, after you type the instance name. It keeps `.env`, `work/` and `backups/` |

`up`, `restart`, `backup` and `restore` wait up to 900 seconds for a service to
turn healthy; set `CADLAG_WAIT_SECONDS` to change that. If the Cadlag container
exits, restarts or does not turn healthy at an `up`, `restart` or `restore`, the
launcher stops it, prints the last lines of its log and exits with status 1. A
`backup` waits only for PostgreSQL and QuestDB, and starts the Cadlag container
again without waiting for it. Every refusal exits with status 1 after one line that
names the cause, and changes nothing. A usage error exits with status 2.

## The instance directory

The instance directory is `~/cadlag`, or the directory that `CADLAG_HOME` names.
It holds:

- `.env`, written once by the first `./cadlag up`, with mode 0600. It holds the
  database password, which the launcher generates at random, so keep it. Its
  format is one `NAME=value` per line, with optional matching quotes around a
  value and no inline comment: a `#` after a value is part of the value.
- `work/`, your workspace, with an empty `requirements.txt`.
- `backups/`, where `./cadlag backup` writes its backups (see Backup).
- The launcher's own records, small files that it keeps for itself: the
  safe-start record, the marker of a restore that is in progress, and the time
  of the last start and of the last backup. Leave them as they are.

The instance's name and port are recorded in `.env` at the fresh install. The
name comes from `CADLAG_INSTANCE`, by default the directory's name in lower
case, and the port from `CADLAG_PORT`, by default 8000. `CADLAG_PORT` changes
only the host port; the service always listens on port 8000 inside the
container. To run a second instance beside the first:

```bash
CADLAG_HOME=~/cadlag-test CADLAG_INSTANCE=test CADLAG_PORT=8100 ./cadlag up
```

`work/` is bound into the container at the same path as on the host, so a file
path under `work/` means the same thing on both sides, and an API request can
name a file there. The workspace is the path that `.env` records, which must be
an absolute path; `./cadlag status` prints it. Moving the instance directory
does not move it. To move the workspace, run `./cadlag down`, move the
directory, set `CADLAG_WORKSPACE` in `.env` to its new absolute path, update any
path that you wrote under the old one, then run `./cadlag up`. The launcher
moves no files.

If `.env` is lost, `./cadlag up` refuses and names the ways out: restore `.env`
from a copy, or run `./cadlag up --adopt` as the same host user. `--adopt` keeps
the data, writes a new `.env` with a new password and starts the instance in
safe start. It does not upgrade: with a bundle newer than the version the instance
last ran, it refuses and names that version (see Upgrading).
`./cadlag destroy` removes the data instead.

## Your data

The instance's data lives in four Docker volumes named after the instance. It
survives `./cadlag down`, a recreate of the containers, and even
`docker compose down -v`, because the volumes are not part of the Compose
project. Only `./cadlag destroy` removes it. This bundle promises no upgrade that
keeps data: a newer bundle may not work with an existing instance. To keep a copy
of the data, or to move it, take a backup (see Backup). A backup of the
instance holds its credentials, because `.env` is part of it. It does not hold
`work/`, which you copy yourself.

## Use it from your machine

You work with the instance through the Python client, on your own machine, in a
virtual environment with Python 3.11 or 3.12. Install the client and the Starter
examples at this release's version, so that the client matches the server, and
JupyterLab for the Starter notebook:

```bash
python3 -m venv ~/cadlag-client
. ~/cadlag-client/bin/activate
python -m pip install "cadlag-sdk==1.1.1" "cadlag-starter==1.1.1" jupyterlab
```

The client reaches the API at `http://127.0.0.1:8000`. For an instance on
another port, set `CADLAG_BASE_URL`, for example
`export CADLAG_BASE_URL=http://127.0.0.1:8100`.

To run the Starter notebook against the instance, copy it into `work/`, then
start JupyterLab from there with `CADLAG_STARTER_DEMO_LIVE=1`, which makes it
call the server; without it the notebook only prints its requests:

```bash
cd ~/cadlag/work
cp "$(python -c 'import cadlag_starter, pathlib; print(pathlib.Path(cadlag_starter.__file__).parent / "examples/sdk_demo.ipynb")')" .
CADLAG_STARTER_DEMO_LIVE=1 jupyter lab
```

The notebook writes its ingest file under the workspace, so run it from `work/`,
or set `CADLAG_WORKSPACE` to the workspace path. The Starter walkthrough,
https://docs.cadlag-quant.com/1.1.1/getting-started/starter-walkthrough/, takes
you through it step by step.

**If you started from `pip install`.** A pip install of the Cadlag packages gives
the packages and the client, not a running server, and running the server from a
pip install is not supported. Run the server with this bundle, and keep your pip
install as the client, pinned to `==1.1.1`.

## Your Python packages

`work/requirements.txt` is installed when the Cadlag container starts, so run
`./cadlag restart` after you change it. The packages install under the versions
the image pins. A conflicting pin fails the start, naming the package, and the
previous packages stay in place. Cadlag Starter is preinstalled. The image's
TensorFlow is the distribution `tensorflow-cpu`, so a package, or
`cadlag-starter[tensorflow]`, must not require `tensorflow`.

Put a package that you write under `work/`, list it in `work/requirements.txt`
as `-e ./my_package`, run `./cadlag restart`, and install the same package in
your client's environment.

**Editing your code.**

- An edit to code that the server reads from your files, a package listed with
  `-e` or a trainer named by its file path, applies on the next request that
  uses it: a feature set build, a training run, a backtest, a sweep, a
  validation run, a strategy registration or parameter update. A changed label
  builder also needs a new `version`.
- A package listed without `-e` is a copy. An edit to its source applies neither
  on the next request nor after a restart, so list code you edit with `-e`.
- `./cadlag restart` is needed after a change to `work/requirements.txt`, to a
  package's `pyproject.toml` (a new entry point or dependency), and to a package
  that registers strategies or models through an entry point.
- A running paper or live session keeps the code it started with. While the
  server holds code older than its file, a new paper or live start is refused:
  `user code module 'MODULE' changed after the server loaded it. Run ./cadlag
  restart, then start again; the restart brings running sessions back on the
  files as they are then, except that when a strategy file whose SHA-256 a
  session's validated run recorded has changed, that session's deployment goes
  to ERROR with all its sessions.`
- Do not edit a strategy file that a session trades: after a restart, a running
  session runs the edited files, except that when a strategy file whose SHA-256
  a session's validated run recorded has changed, that session's deployment goes
  to `ERROR` with all its sessions. Keep code that a session trades in a package
  that you are not editing.

## Safe start

`./cadlag restart --safe` starts Cadlag in safe start: no broker connection and
no recovery run, and writes that create or change deployments and sessions are
refused, so no deployment can start, a new paper deployment included. It may
repair QuestDB ranges that are still pending from the Parquet files. Safe start
lasts across `./cadlag down`, `./cadlag up` and a reboot of the host, until you
run `./cadlag up --allow-live`, which leaves safe start, so that new deployments
can start, and resumes the deployments that were running. A plain
`./cadlag restart` leaves it too, unless a restore put the instance in it. A
deployment that is running can be stopped only after it resumes.
`./cadlag up --adopt` and `./cadlag restart --safe` keep a safe start that exists.

A restore puts the instance in safe start too, and only `./cadlag up --allow-live`
leaves it; until then a plain `./cadlag restart` is refused (see Restore).

## Backup

**A backup does not hold `work/`.** Your notebooks, files and packages in the
workspace are not in a backup, and a restore into a new instance starts with an
empty `work/`. Copy `work/` yourself, beside each backup, for example:

```bash
tar -czf ~/cadlag-work-$(date -u +%Y%m%dT%H%M%SZ).tar.gz -C ~/cadlag work
```

```bash
./cadlag backup [--to DIR] [--force]
```

A backup is one directory, named by its UTC time, such as
`backups/20261209T081500Z`, in the instance directory, or under the directory that
`--to` names. In this order, `./cadlag backup`:

1. refuses when a deployment is running, because a backup that is taken without
   `--force` holds no running deployment. Stop the deployment, or add `--force`;
   a restore of a forced backup can resume the deployment (see Restore). It also
   refuses an instance whose database holds no schema, and while a restore is in
   progress;
2. stops the Cadlag container, reads the database's schema revision and the row
   count of each table, then stops PostgreSQL and QuestDB;
3. archives the three data volumes (PostgreSQL, QuestDB and the lakehouse), and
   copies `.env` and the workspace's `requirements.txt`;
4. writes a manifest last: the instance, the time, the bundle version that the
   instance last ran, the schema revision, the row counts, the lakehouse's file
   count and size, the number of running deployments, and a SHA-256 checksum of
   every other file and of the manifest itself. The checksums find damage; they
   are not a signature;
5. renames the directory, so that only a finished backup has its final name, and
   prints its path;
6. starts again the services that ran before.

The instance is stopped for the length of the backup. A backup holds the database
password and all of the instance's data, so its directory is mode 0700 and its
files are mode 0600: keep it private. It does not hold the installed Python
packages, which a start rebuilds from `requirements.txt`.

If a backup is interrupted (Ctrl-C or a termination signal), it leaves a
directory whose name starts with `.incomplete`, which is not a backup: delete it.
It starts the services that were running again. After a kill that it cannot catch,
run `./cadlag up`.

## Restore

```bash
./cadlag restore DIR [--replace] [--no-safety-backup]
```

`DIR` is a backup directory. The launcher checks the manifest and every checksum
before it touches anything, and this bundle's version must be the one the manifest
records: the version the instance last ran when the backup was taken. A backup is
restored with the bundle of that version, whatever bundle you want to run
afterwards (see Upgrading).

**A new instance.** In a directory with no `.env`, a restore builds a new instance
from the backup. Name it as you would at a fresh install:

```bash
CADLAG_HOME=~/cadlag-copy CADLAG_INSTANCE=copy CADLAG_PORT=8100 \
  ./cadlag restore ~/cadlag/backups/20261209T081500Z
```

It is refused when a volume or container of that name exists. If it is an instance
that lost its `.env`, run `./cadlag up --adopt` first, then restore with
`--replace`. The new instance gets its own `.env` (a new database password, MT5
disabled, its server clock `UTC`) and an empty `work/`, as a fresh install does.
Copy your `work/` into it. The `env` and `requirements.txt` in the backup are
copies for you to take settings and the package list from. Give every later
command for the new instance the same `CADLAG_HOME`. To set again a value that you
had changed, such as the MT5 settings, edit the new instance's `.env`, then
restart it in safe start, the only restart a restored instance accepts:

```bash
CADLAG_HOME=~/cadlag-copy ./cadlag restart --safe
```

It stays in safe start, where no deployment can start, a new paper deployment
included, until you run `CADLAG_HOME=~/cadlag-copy ./cadlag up --allow-live`,
which also resumes the deployments that were running in the backup (see below).
The restore prints this command for the instance it built.

**Replacing an instance's data.** When the instance's data volumes hold data, the
restore is refused unless you add `--replace` and type the instance name. It then
takes a safety backup of the instance first, in `backups/` with a name that starts
with `safety-`, even when a deployment is running, so that the replaced data can be
restored again. `--no-safety-backup` leaves it out. If the safety backup is refused
or fails, the restore is refused too and nothing is replaced. An instance whose
database is lost or empty has no safety backup to take: its restore needs
`--no-safety-backup`, and it replaces whatever the instance still holds, its
market-data files and QuestDB data included. The existing `.env` and workspace are
never rewritten.

**What a restore does.** It writes a marker, replaces the three data volumes,
unpacks the archives, and checks the lakehouse's file count and size against the
manifest. The lakehouse's files then belong to the instance's host user (the user
and group that `.env` records), so a backup that was taken by another user or on
another host works. It sets the instance's
own database password in the restored database, builds the image from this bundle,
starts the instance in safe start, checks the schema revision and the row count of
each table against the manifest, and then removes the marker.

The instance stays in safe start, so no deployment can start, a new paper
deployment included. Run `./cadlag up --allow-live`, with the instance's
`CADLAG_HOME` if it has one, to leave it: new deployments can then start, and the
deployments that were running in a forced backup resume. A plain
`./cadlag restart` is refused until then, so that a routine restart never resumes
a deployment by accident; `./cadlag restart --safe` restarts and stays in safe
start.

**An interrupted restore.** While the marker exists, `up`, `restart` and `backup`
are refused. Run the same `./cadlag restore` command again to complete it: it needs
no `--replace`, no typed name and takes no second safety backup. Or run
`./cadlag destroy` to abandon the instance.

## Upgrading

This bundle promises no upgrade that keeps data: a newer bundle may not work with
an existing instance. A newer bundle (a higher `X.Y.Z` version than the one the
instance last ran) therefore starts only after a backup. Get the newer release
into a directory of its own, as in Get the release and start it, and run these
from its `cadlag-docker/` directory:

```bash
./cadlag down
./cadlag backup
./cadlag up
```

`./cadlag up` refuses a newer bundle until a backup is newer than the instance's
last start. The backup that counts is one taken while the instance is stopped,
because a backup of a running instance starts it again, which is a start.
`./cadlag up --skip-backup` starts without one. `up` then stops the Cadlag
container, builds the newer image, and migrates the database in a one-shot
container before any server starts. A migration that fails ends `up` with its
message, leaves the database at its old revision and starts nothing.
`./cadlag restart` never upgrades: it refuses a newer bundle and names `up`.
`./cadlag up --adopt` does not either: with a newer bundle it refuses before it
writes anything, and names the version the instance last ran. Adopt the instance
with the bundle of that version, then run `./cadlag down`, `./cadlag backup` and
`./cadlag up` with the newer bundle.

To go back, restore the backup with the bundle of the version it records, which is
the version the instance last ran when the backup was taken. A backup that you
took with the newer bundle before its first start records the older version.

## Maintenance commands

The maintenance commands run inside the running Cadlag container, whose name is
the instance name followed by `-cadlag-1` (`cadlag-cadlag-1` for the default
instance; `./cadlag status` shows the name). Run them with `docker exec`:

```bash
docker exec INSTANCE-cadlag-1 cadlag maintenance --help
docker exec INSTANCE-cadlag-1 cadlag maintenance compact-ohlcv --dry-run
docker exec INSTANCE-cadlag-1 cadlag maintenance purge-replaced --older-than 30 --dry-run
```

Run a command with `--dry-run` first to see what it would change. A purge asks you
to confirm, which needs a terminal: run it with `docker exec -it`, or add `--yes`.

## Network and access

The Cadlag API has no built-in authentication, so the Compose file publishes it
on the host loopback interface (`127.0.0.1`) only: it is reachable from the
local machine and not from other hosts on the network. No database port is
published. Remote access is not supported by this bundle; if you need it, put a
reverse proxy with authentication in front of the API instead of changing the
port mapping.

CORS denies browser origins by default. To allow one, set
`CADLAG_SERVER_CORS_ORIGINS` in `.env` to a JSON list such as
`["https://app.example"]` and run `./cadlag restart`.

## MetaTrader 5

The optional MT5 broker is disabled by default. It needs the Cadlag MT5 bridge
1.1 or later, https://github.com/cadlag-quant/mt5-bridge, running on a Windows
host beside a logged-in MetaTrader 5 terminal. To use it, set these in `.env` and
run `./cadlag restart`:

- `CADLAG_MT5_ENABLED=true`.
- `MT5_BRIDGE_URL`, the bridge's URL, by default
  `http://host.docker.internal:18812`, and `MT5_BRIDGE_API_KEY`, its key.
- `MT5_SERVER_TIMEZONE`, the clock of your broker's MT5 server, which Cadlag
  uses to store bar times in UTC: an IANA time zone such as `Europe/Athens`, or
  one followed by a signed whole-hour offset from 0 to 23 for a server that keeps
  another region's daylight-saving dates, such as `America/New_York+7`. It is
  `UTC` when it is unset or empty. Set it before you ingest from MT5: with a
  wrong clock, bar times are stored at the wrong offset and the server only logs
  a warning. A start with a value of another form fails, and the log lines that
  `./cadlag restart` prints name the value.

Live trading through MT5 supports netting accounts and symbols whose profit is
linear only; a live start on another account or symbol is refused. Live trading
through this bundle is untested in production.
