"""Platform integration layer — config, registry, tracing, secrets, middleware.

Files in this package implement platform contracts that every agent must
honour.  Tenant teams should treat these as infrastructure code: read the
comments to understand *why* each piece exists, but avoid modifying the
behaviour unless coordinating with the platform team.
"""