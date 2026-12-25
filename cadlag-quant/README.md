# Cadlag Quant

Install all public Cadlag packages with Python 3.11 or 3.12. Cadlag 1.1.2 is a
public beta.

```bash
python -m pip install "cadlag-quant==1.1.2"
cadlag --help
```

This distribution contains dependency metadata only. It installs `cadlag-ce`,
`cadlag-sdk` and `cadlag-starter` at the matching release version. Python imports
are `cadlag_ce`, `cadlag_sdk` and `cadlag_starter`; this metapackage provides no Python
import namespace.

A pip install gives the packages and the client, not a running server. The
server runs as a Docker instance; the Install page,
https://docs.cadlag-quant.com/1.1.2/getting-started/install/, sets it up.

Cadlag is a quantitative research platform. For a promotion-grade backtest and
for a paper or live deployment, Cadlag records the versions of the strategy,
data, features, labels and models that it used, with the parameters and the risk
profile, and checks the data, feature and model files against their recorded
hashes before the run or the start.

The umbrella metadata, SDK and Starter use Apache-2.0. CE uses BUSL-1.1; installing
this umbrella does not change the licences of its dependencies.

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

The repository's [LICENSE](https://github.com/cadlag-quant/cadlag/blob/v1.1.2/LICENSE) names the licence of every directory; report
security problems as [SECURITY.md](https://github.com/cadlag-quant/cadlag/blob/v1.1.2/SECURITY.md) describes, and see
[CONTRIBUTING.md](https://github.com/cadlag-quant/cadlag/blob/v1.1.2/CONTRIBUTING.md) before opening an issue.
