# Security policy

This public release is experimental research software, **not a hardened service**.

- Never commit secrets, customer data, credentials, private training corpora, or model checkpoints.
- Never run untrusted model checkpoints or serialized files; PyTorch serialization should be treated as a supply-chain boundary even where `weights_only=True` is used.
- Never expose the training or generation scripts as publicly reachable services without a separate security review and authentication.
- Report sensitive vulnerabilities privately through GitHub's private vulnerability reporting where enabled; otherwise contact the maintainer through an established private channel.
- Do not publish proof-of-concept disclosures containing live secrets.

No security audit or production deployment certification is claimed.
