# Cadlag

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="cadlag-sdk/assets/cadlag-wordmark-white.svg">
  <img alt="Cadlag — quantitative research with recorded versions" src="cadlag-sdk/assets/cadlag-wordmark.svg" width="280">
</picture>

Cadlag is a quantitative research platform, in public beta with version 1.1.2:
you load market data, build features and labels, train models, backtest
strategies and run them in paper mode. For a promotion-grade backtest and for a
paper or live deployment, Cadlag records the versions of the strategy, data,
features, labels and models that it used, with the parameters and the risk
profile, and checks the data, feature and model files against their recorded
hashes before the run or the start.

Website: https://cadlag-quant.com/ · Contact: info@cadlag-quant.com

## Install

Cadlag runs as a Docker instance on x86-64 Linux, WSL2 included; the
[Docker runtime](cadlag-docker/README.md) lists what it needs. Get this release
at its tag and start the instance:

```bash
git clone --branch v1.1.2 https://github.com/cadlag-quant/cadlag.git cadlag-1.1.2
cd cadlag-1.1.2/cadlag-docker
./cadlag up
```

If the image build cannot find the Cadlag packages, this release is still publishing or was withdrawn. Check [Releases](https://github.com/cadlag-quant/cadlag/releases) and use the previous version.

`./cadlag up` prints the API's URL, by default `http://127.0.0.1:8000`, and
`./cadlag down` stops the instance and keeps its data.

Use it from your own machine with the SDK client and the Starter examples, on
Python 3.11 or 3.12 (Starter's TensorFlow extra installs on Python 3.11 only):

```bash
python -m pip install "cadlag-sdk==1.1.2" "cadlag-starter==1.1.2"
```

To install all four packages from the clone instead:

```bash
python -m pip install ./cadlag-sdk ./cadlag-ce ./cadlag-starter ./cadlag-quant
```

A pip install gives the packages and the client, not a running server. The
Install page, https://docs.cadlag-quant.com/1.1.2/getting-started/install/,
takes you through both steps.

| Distribution | Python import | Purpose | Licence |
| --- | --- | --- | --- |
| `cadlag-quant` | No module | Installs all three public packages at the matching version | Apache-2.0 metadata |
| `cadlag-ce` | `cadlag_ce` | Research platform and server | BUSL-1.1 |
| `cadlag-sdk` | `cadlag_sdk` | Client, base classes, utilities and CLI | Apache-2.0 |
| `cadlag-starter` | `cadlag_starter` | Example models, strategies, data and notebook | Apache-2.0 |

CE is licensed under BUSL-1.1; see [`cadlag-ce/LICENSE`](cadlag-ce/LICENSE).

Anyone may use Cadlag CE free of charge for non-production work, including
evaluation, research, development and testing. Its free production grant covers
one individual using CE alone to trade only their own money in accounts held in
their own name and for their sole benefit. While the Business Source License
applies, other production use requires a separate commercial licence, including
use for an entity, a funded trading account, a shared deployment or a signal
service for others. Cadlag CE commercial licences are available by contract and
invoice. Cadlag Pro is not on sale with this release.

If you alone use Cadlag CE to trade only your own money through a personal
company, family trust or self-managed super fund, contact Cadlag at
info@cadlag-quant.com for a written interim CE licence before using it in
production. Until the personal licence goes on sale, your interim agreement sets
the price, the use it covers and when it ends.

The revised production grant first applies to Cadlag CE 1.1.0; copies of earlier
releases remain subject to the licence supplied with their version. Each
version of Cadlag CE becomes available under the Apache License, Version 2.0, on
the fourth anniversary of its first public distribution under the Business
Source License.

[`LICENSE`](LICENSE) names the licence of every directory in this repository.
Report security problems as [`SECURITY.md`](SECURITY.md) describes, and see
[`CONTRIBUTING.md`](CONTRIBUTING.md) before opening an issue.

## Develop

The server needs databases, configuration and database migrations, which the
[Docker runtime](cadlag-docker/README.md) provides. See the
[documentation](docs/index.md).
Environment settings use `CADLAG_`, the CLI is `cadlag`, and plugin groups use
`cadlag.*`. SDK clients are `CadlagClient` and `AsyncCadlagClient`.
