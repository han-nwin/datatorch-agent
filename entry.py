import os
from typing import List

from datatorch import agent, get_input, set_output
from datatorch.api import ApiClient, BoundingBox
from datatorch.api.entity.annotation import Annotation
from PIL import Image
from ultralytics import YOLO


action_dir = os.path.dirname(os.path.abspath(__file__))


def resolve_weights(weights: str) -> str:
    if os.path.isabs(weights):
        return weights
    return os.path.join(action_dir, weights)


def validate_image_path(image_path: str):
    agent_dir = agent.directories().root
    if not image_path.startswith(agent_dir):
        print(f"Image path must be inside the agent folder ({agent_dir}).")
        exit(1)
    if not os.path.isfile(image_path):
        print(f"Image path must be a file ({image_path}).")
        exit(1)


def run_inference(image_path: str, weights: str, conf: float) -> List[dict]:
    model = YOLO(weights)
    image = Image.open(image_path).convert("RGB")
    results = model.predict(source=image, conf=conf)
    result = results[0]

    detections = []
    for box in result.boxes:
        cls_id = int(box.cls[0])
        detections.append(
            {
                "label": result.names[cls_id],
                "classId": cls_id,
                "confidence": float(box.conf[0]),
                "bbox": [float(x) for x in box.xyxy[0]],
            }
        )
    return detections


_CREATE_LABEL = """
mutation CreateLabel($input: CreateLabel!) {
  createLabel(input: $input) {
    id
    name
  }
}
"""


def upload_detections(file_id: str, project_ref: str, detections: List[dict]):
    api = ApiClient()
    project = api.project(project_ref)
    label_map = {lbl.name: lbl.id for lbl in project.labels()}

    missing = sorted({d["label"] for d in detections if d["label"] not in label_map})
    for name in missing:
        result = api.execute(
            _CREATE_LABEL,
            params={"input": {"projectId": project.id, "name": name}},
        )
        created = result["createLabel"]
        label_map[created["name"]] = created["id"]
        print(f"Created label '{created['name']}' (id={created['id']})")

    for d in detections:
        x1, y1, x2, y2 = d["bbox"]

        annotation = Annotation()
        annotation.label_id = label_map[d["label"]]
        annotation.file_id = file_id
        annotation.name = d["label"]
        annotation.create(api)

        bbox = BoundingBox.xywh(x1, y1, x2 - x1, y2 - y1)
        bbox.annotation_id = annotation.id
        bbox.create(api)
    print(f"Created {len(detections)} bbox annotation(s) on file {file_id}.")


def main():
    image_path = get_input("imagePath")
    file_id = get_input("fileId")
    project_ref = get_input("project")
    weights = resolve_weights(get_input("weights") or "best.pt")
    conf = get_input("conf")
    if conf is None:
        conf = 0.25

    validate_image_path(image_path)

    print(f"Running YOLO inference")
    print(f"  image:   {image_path}")
    print(f"  weights: {weights}")
    print(f"  conf:    {conf}")

    detections = run_inference(image_path=image_path, weights=weights, conf=float(conf))

    print(f"Found {len(detections)} detection(s).")
    for d in detections:
        print(f"  {d['label']} ({d['confidence']:.2f}) bbox={d['bbox']}")

    set_output("detections", detections)

    if file_id and project_ref and detections:
        upload_detections(
            file_id=file_id, project_ref=project_ref, detections=detections
        )


if __name__ == "__main__":
    main()
