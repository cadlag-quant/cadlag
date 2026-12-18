# Security Policy

## Reporting a vulnerability

Report security vulnerabilities by email to security@cadlag.pro. Do not report
them in public issues, pull requests or discussions.

Include the affected version, the steps that reproduce the problem and the impact
you expect. This policy does not promise a response time.

## Supported versions

Only the latest release receives security fixes. Before you report a problem,
check that it is still present in the latest release.

## Trust model

Cadlag is designed for a single trusted local user.

- The API has no authentication. Anyone who can reach it can read and change its
  configuration and data.
- The server listens on `127.0.0.1` by default, and the Docker runtime
  in `cadlag-docker/` publishes its port on `127.0.0.1` only.
- Exposing the API to a network is not supported. If you need remote access, put
  the API behind an external proxy that authenticates every request.
- Loading a PyTorch, scikit-learn or TensorFlow model file runs code from that
  file. Load only model files that you trust.
