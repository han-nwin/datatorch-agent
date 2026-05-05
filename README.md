# Running a Local DataTorch Agent with a Custom Action

How to run the DataTorch agent locally and have it execute a custom Python action — either pulled from a Git repo or run directly from a local directory (no clone, no push).

## Prerequisites

- DataTorch server running (this guide assumes `http://localhost:3000/api`).
- Python venv with `datatorch` installed (`pip install datatorch ultralytics`).
- DataTorch agent registered to the project (`datatorch agent start`).
- A project on the DataTorch web UI to run the pipeline against.

## Action Layout

A DataTorch action is a directory with three files:

```
your-action/
├── action-datatorch.yaml   # manifest: inputs, outputs, runner
├── entry.py                # the script the agent executes
└── requirements.txt        # pip deps (installed before run)
```

`action-datatorch.yaml` example:

```yaml
$schema: http://datatorch.io/schema/action.v1.json
name: YOLO Inference
description: Runs a YOLO model on an image.
inputs:
  imagePath:
    type: string
    required: true
  fileId:
    type: string
  project:
    type: string
  conf:
    type: float
    default: 0.25
outputs:
  detections:
    type: array
runs:
  using: python
  main: entry.py
```

`entry.py` reads inputs via `get_input(...)` and emits outputs via `set_output(...)`. It can also call the DataTorch API directly via `ApiClient()` to create labels/annotations/etc.

## Option A — Reference a Git repo (production path)

In the pipeline YAML on datatorch.io:

```yaml
- name: Run Action
  action: owner/repo@v1
  inputs: ...
```

The agent clones `https://github.com/owner/repo` into `~/.config/datatorch/agent/actions/owner/repo/v1/` on first run, then reuses it.

- `@latest` re-clones every run (`force_download=True`). Use a real tag or branch name for stability.
- The agent supports a `git:` override in dict form if you want a non-GitHub URL:
  ```yaml
  action:
    name: owner/repo
    tag: v1
    git: git@gitlab.example.com:team/repo.git
    file: action-datatorch.yaml
  ```

## Option B — Run a local directory (development path)

The agent only re-downloads when the action folder is missing **or** the version is `latest`. Drop a symlink into the cache and use any non-`latest` tag — the agent will load directly from your working directory.

```bash
# 1. Make sure the cache layout exists (path = actions/<owner>/<name>/<version>, lowercase)
mkdir -p ~/.config/datatorch/agent/actions/han/yolo

# 2. Symlink your local dir as the "dev" version
ln -sfn /home/han/Github/datatorch-agent ~/.config/datatorch/agent/actions/han/yolo/dev

# 3. Verify
ls -la ~/.config/datatorch/agent/actions/han/yolo/dev/action-datatorch.yaml
```

Reference it in the pipeline as `han/yolo@dev`. **Do not use `@latest`** — that triggers `rmtree` of the symlinked folder before re-cloning.

To relocate the cache root, set `DATATORCH_AGENT_PATH=/some/dir` in the shell that runs `datatorch agent start`.

Edits to `entry.py` are picked up on the next pipeline run. No rebuild, no push.

## Pipeline YAML (datatorch.io)

```yaml
project: <login>/<project-slug>
name: My Pipeline

triggers:
  annotatorButton:
    name: "Run YOLO"
    icon: terminal
    flow: whole-file

jobs:
  predict:
    steps:
      - name: Download File
        action: datatorch/download-file@v1
        inputs:
          fileId: ${{ event.fileId }}
          name: ${{ event.fileId }}      # see "Gotchas"

      - name: Run YOLO
        id: yolo
        action: han/yolo@dev
        inputs:
          imagePath: ${{ variable.path }}
          fileId: ${{ event.fileId }}
          project: ${{ pipeline.projectId }}
          conf: 0.25
```

Useful template variables:

- `${{ event.fileId }}` — id of the file the trigger fired on.
- `${{ event.fileName }}` — empty for some triggers; don't rely on it.
- `${{ variable.path }}` — local path of the most-recently-downloaded file.
- `${{ pipeline.projectId }}` — current project's UUID. Use this instead of hardcoding `login/slug`.
- `${{ steps.<id>.outputs.<name> }}` — outputs from a prior step.

## Gotchas We Hit

**`name: ${{ event.fileName }}` → `IsADirectoryError`**
The annotator-button trigger doesn't always populate `fileName`. The `download-file` action then writes to the directory itself. Use `name: ${{ event.fileId }}` — guaranteed non-empty.

**Downloaded file has no extension → YOLO `FileNotFoundError`**
The download saves the file with just its UUID. YOLO sniffs by extension. Fix in `entry.py`:
```python
from PIL import Image
image = Image.open(image_path).convert("RGB")
results = model.predict(source=image, conf=conf)
```
PIL detects format from bytes.

**Annotations show as "Unknown" in the annotator**
The SDK's `BoundingBox.create_bbox_from_points()` creates an `Annotation` with `label_id` set but no `name`. The UI displays "Unknown" for nameless annotations. Create the annotation manually:
```python
from datatorch.api.entity.annotation import Annotation

annotation = Annotation()
annotation.label_id = label_id
annotation.file_id = file_id
annotation.name = label_name
annotation.create(api)

bbox = BoundingBox.xywh(x, y, w, h)
bbox.annotation_id = annotation.id
bbox.create(api)
```

**Creating labels on the fly**
The SDK has no `Label.create()`. Use the GraphQL mutation directly:
```python
_CREATE_LABEL = """
mutation CreateLabel($input: CreateLabel!) {
  createLabel(input: $input) { id name }
}
"""
api.execute(_CREATE_LABEL, params={"input": {"projectId": project.id, "name": "person"}})
```
Schema: `projectId` and `name` required; `color`, `customId`, `metadata`, `parentId` optional.

**Subprocess doesn't see pipeline context**
The agent runs `entry.py` as a subprocess and only passes inputs declared in `action-datatorch.yaml`. There's no `DATATORCH_PROJECT_ID` env var — pass the project as an input via `${{ pipeline.projectId }}`.

**`run:` shorthand isn't supported**
DataTorch steps only support `action:`. There's no GitHub-Actions-style `run: echo ...` — use a dedicated action or print from inside your `entry.py`.

## Debugging

- Agent logs print every step's inputs at DEBUG level: `Inputs for 'Step Name': {...}`.
- To inspect the event payload, add `print(get_input("..."))` or `import json, os; print(json.dumps(dict(os.environ), indent=2))` inside `entry.py` and re-run.
- Action stdout is captured via `::name::value` lines for outputs (see `runner.py:check_for_output`). Anything else is forwarded to the agent log as `INFO`.
