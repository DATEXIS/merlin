# Building the PhysioNet release

The dataset is distributed through PhysioNet as **MIMIC-IV-Ext-MERLIN-DDx**
under the PhysioNet Credentialed Health Data License. This page is for
maintainers rebuilding that release from the generation output. To use the
dataset, get it from PhysioNet instead.

```bash
python scripts/data/export_physionet.py export   # gen_data/<model>.pq -> data/physionet/MIMIC-IV-Ext-MERLIN-DDx/
python scripts/data/export_physionet.py phi      # regex PHI screen over the exported files
```

Inputs: the merged generation data in `data/results/gen_data/` (step 3 of the
workflow) and the WikiDoc schemas in `data/medical_schemes/`. The output
directory is gitignored.

Prompts are not shipped (about 80 MB compressed). Instead the release includes
`paper/physionet/code/rebuild_prompts.py`, which rebuilds every prompt byte
for byte from the released tables plus `data/medical_schemes/` of this
repository. After writing the release, the export runs that script and asserts
it reproduces every stored prompt.

`paper/physionet/README.md` is the README shipped inside the release; the export
copies it in.

Logic: `src/postprocessing/physionet_export.py`.
