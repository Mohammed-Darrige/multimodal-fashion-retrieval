# Security

Report security concerns privately to the repository owner, not in public issues. Include the affected version and minimal reproduction without personal data.

This is a local, single-worker demo. Bind to loopback. Only use trusted models, indexes and archives. The app decodes uploaded images in memory after multipart parsing; the server may spool uploads to temporary files. It does not intentionally retain query photos. Before public deployment, enforce authentication, TLS, request-body limits before multipart parsing, rate limits and timeouts at the network boundary. Never place secrets in web assets or examples.
