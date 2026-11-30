# Documents

This folder holds the documents the assistant answers from. `ingest.py` reads every `.md` file here, splits it into chunks, embeds the chunks and stores them in Chroma together with their access groups.

## Sample documents

| File | Groups | Purpose |
|---|---|---|
| `vpn.md` | employees | VPN setup and troubleshooting |
| `err_123_p.md` | employees | runbook for error ERR_123_P (expired password) |
| `outlook.md` | employees | Outlook sync and crash troubleshooting |
| `printer.md` | employees | printer FAQ, with a **deliberately hidden prompt injection** to test the guardrails |
| `admin_breakglass.md` | it-admins | **restricted** procedure, used to test that employees can never retrieve it |

All content is fictional.

## Adding your own documents

Please add in this folder the files you wish to index, but make sure they follow this format:

```
---
title: <Title of the file>
groups: <List the groups which can access it here>
---
Text goes here.
```

- **groups**: one or more group names, separated by commas, e.g. `groups: employees, it-admins`. A user can retrieve the document if they belong to at least one of these groups.
- **title**: if it contains a colon, put it in quotes, e.g. `title: "Runbook: error ERR_123_P"`.
- Save the file as UTF-8 with the `.md` extension. The file name (without `.md`) becomes the document id used in citations.
- After adding, changing or removing files, run `python ingest.py` again to rebuild the index.
