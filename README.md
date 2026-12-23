# PufferFly: sparse-event CPU evaluation

This source-available release is a selected, runnable portion of Christopher Bryan's private PufferFly research: a NumPy implementation of a sparse-event leaky integrate-and-fire network, a compact CSR graph artifact, backend interfaces, and synthetic sensory/motor support. It is not the complete PufferFly simulation or the native PufferLib/CUDA backend.

## Run locally
Python 3.10+ and NumPy installed separately:
```sh
python -m pip install -r requirements.txt
PYTHONPATH=src python -m unittest discover -s tests -v
```
On Windows PowerShell, set `$env:PYTHONPATH = "src"` before running the test command.

The new tests use only generated graphs. They check sparse-event propagation against an independent scalar CSR loop for all 16 possible spike masks on a four-node graph, deterministic repeated steps and reset, artifact round trip, invalid edge rejection, event-budget rejection, high-degree chunking (65,537 edges) and nonintegral timestep rejection. No external service, dataset, model weights, GPU runtime or biological connectome is needed for these tests.

## Scope and limits
This release contains 13 original Python modules from a pinned historical private archive and newly written release tests/documentation. The CPU backend is an exploratory single-environment reference for bounded diagnostics, not a validated biological model. No biological accuracy, GPU equivalence, performance gain, external scientific result, or production certification is asserted. Inputs are trusted, small, well-formed synthetic graphs; the artifact reader is not hardened against arbitrary untrusted binary input. The optional FlyBrain integration requires its separately licensed dependency and is not exercised by these regression tests.

## Licensing
Evaluation-only source available; not OSI open source. Only rights held by Christopher Bryan in the files listed in NOTICE.md are covered. Earlier independently granted rights, including any historical MIT grants, remain intact. Third-party materials and dependencies retain their own terms.
