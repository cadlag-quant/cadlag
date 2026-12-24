# Cadlag SDK

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/cadlag-quant/cadlag/v1.1.1/cadlag-sdk/assets/cadlag-wordmark-white.svg">
  <img alt="Cadlag — quantitative research with recorded versions" src="https://raw.githubusercontent.com/cadlag-quant/cadlag/v1.1.1/cadlag-sdk/assets/cadlag-wordmark.svg">
</picture>

Base classes, utilities, platform client, CLI and testing fixtures for Cadlag.
Cadlag 1.1.1 is a public beta. Requires Python 3.11 or 3.12. Licensed under
Apache-2.0.

```bash
python -m pip install "cadlag-sdk==1.1.1"
cadlag --help
```

```python
from cadlag_sdk import CadlagClient, AsyncCadlagClient

with CadlagClient(base_url="http://localhost:8000") as client:
    print(client.health())
```

The SDK connects to a running Cadlag server. A pip install gives the packages
and the client, not a running server: the server runs as a Docker instance, and
the Install page, https://docs.cadlag-quant.com/1.1.1/getting-started/install/,
sets both up. Import the SDK as `cadlag_sdk`.
