# Cadlag CE

Cadlag CE is the Cadlag research platform server: it stores market data,
datasets, features, labels and models, runs training, backtests and validation,
and runs strategy deployments. Cadlag 1.1.2 is a public beta. Requires
Python 3.11 or 3.12.

For a promotion-grade backtest and for a paper or live deployment, Cadlag
records the versions of the strategy, data, features, labels and models that it
used, with the parameters and the risk profile, and checks the data, feature and
model files against their recorded hashes before the run or the start.

CE runs as a single-user Docker instance with PostgreSQL and QuestDB, which the
public repository's `cadlag-docker/` provides. A pip install gives the packages
and the client, not a running server:

```bash
python -m pip install "cadlag-ce==1.1.2"
```

The Install page, https://docs.cadlag-quant.com/1.1.2/getting-started/install/,
sets up the instance and the client. You use CE through the SDK client
(`cadlag-sdk`) or its REST API; installing `cadlag-quant` includes the SDK and
Starter examples as well.

CE is licensed under the Business Source License 1.1 (BUSL-1.1); see `LICENSE` for
the terms.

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

The repository's [LICENSE](https://github.com/cadlag-quant/cadlag/blob/v1.1.2/LICENSE) names the
licence of every directory; report security problems as
[SECURITY.md](https://github.com/cadlag-quant/cadlag/blob/v1.1.2/SECURITY.md) describes, and see
[CONTRIBUTING.md](https://github.com/cadlag-quant/cadlag/blob/v1.1.2/CONTRIBUTING.md) before opening an issue.
