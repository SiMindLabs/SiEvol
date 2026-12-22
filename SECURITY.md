# Reporting a security issue

Use [GitHub private vulnerability reporting](https://github.com/SiMindLabs/SiEvol/security/advisories/new) to contact the maintainers. If the form is unavailable, open an issue requesting a private contact without posting vulnerability details.

Include the affected revision, operating system, DSH profile and a minimal synthetic reproduction. Never attach real session exports, review databases, API keys or training samples from users.

SiEvol is designed for trusted local sessions. Exported JSONL can contain the original conversation, tool definitions and call arguments. Review access to the output directory and remove sensitive content before sharing. Revoking approval does not delete previous exports.
