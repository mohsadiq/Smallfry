# Smallfry notes

A lab notebook, written as I go. Every session gets an entry; every rented GPU gets a line in the rental log.

## Rental log

| Date | Machine | Hours | Cost | Running total |
| --- | --- | --- | --- | --- |

No rentals yet.

## 2026-12-27 · First session, steps 0.1–0.3

**Goal:** plan the project and set up the repo.

**Did:**

- Wrote the project plan and a step-by-step guide. Both stay local, kept out of the repo by `.gitignore`.
- Installed `gh` and `hf` and logged in to both.
- Created the uv project: Python 3.12, PyTorch 2.16.0, Transformers 5.27.1, with pytest and ruff set up. 81 packages locked in `uv.lock`.
- Wrote a README for recruiters, published the repo at github.com/mohsadiq/Smallfry, and added a description and topics.
- Reserved `itxmsh/Smallfry-135M` on Hugging Face as a private repo.

**Numbers:** PyTorch can use the Mac's GPU (MPS: `True`).

**Broke:** the first commit carried a `Co-authored-by: Copilot` trailer, so GitHub listed Copilot as a contributor. Fixed by amending the commit to a plain "Initial commit" and force-pushing (`151c659` → `89ddaa2`).

**Next:** Step 0.4, look inside SmolLM2-135M.

**Time:** (fill in)
