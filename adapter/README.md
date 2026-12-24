# adapter/

Your trained QLoRA adapter lands here when you run the notebook
(`model.save_pretrained('adapter')`): `adapter_config.json` +
`adapter_model.safetensors`, only a few MB.

By default the adapter files are git-ignored (see `.gitignore`). For the **live
fast-path demo**, train once and commit the adapter so class time isn't spent
training (or waiting on a free-GPU allocation) — remove the ignore lines or
`git add -f adapter/adapter_model.safetensors adapter/adapter_config.json`.
Alternatively attach it to a GitHub release.
