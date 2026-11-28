import builtins
import json
import subprocess
import sys
from pathlib import Path


SCRIPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "tools"
    / "format_conversion"
    / "convert_sam_2_cocofmt.py"
)


def _load_sample_sam_json():
    return {
        "image": {
            "image_id": 1,
            "width": 640,
            "height": 480,
            "file_name": "pig_01.png",
        },
        "annotations": [
            {
                "id": 10,
                "bbox": [10, 20, 30, 40],
                "area": 1200,
                "segmentation": {"size": [480, 640], "counts": "abc"},
                "note": "中",
            }
        ],
    }


def test_process_file_reads_utf8_json_under_gbk_default_encoding(
    tmp_path, monkeypatch
):
    sam_file = tmp_path / "pig_01.json"
    sam_file.write_text(
        json.dumps(_load_sample_sam_json(), ensure_ascii=False), encoding="utf-8"
    )

    real_open = builtins.open

    def gbk_default_open(file, mode="r", *args, **kwargs):
        if "b" not in mode and kwargs.get("encoding") is None:
            kwargs["encoding"] = "gbk"
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", gbk_default_open)

    from tools.format_conversion.convert_sam_2_cocofmt import process_file

    coco_image, coco_annos, coco_bbox_annos = process_file(str(sam_file))
    assert coco_image["id"] == 1
    assert coco_image["file_name"] == "pig_01.png"
    assert len(coco_annos) == 1
    assert len(coco_bbox_annos) == 1


def test_cli_handles_non_jpg_filenames_and_utf8_json(tmp_path):
    input_dir = tmp_path / "images"
    output_dir = tmp_path / "jsons"
    input_dir.mkdir()

    # Put a binary PNG file alongside the SAM JSON file so a broken
    # `.replace('.jpg', '.json')` opens the binary image instead of the JSON.
    (input_dir / "pig_01.png").write_bytes(
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x02\x80\x00\x00\x01\xe0"
    )
    (input_dir / "pig_01.json").write_text(
        json.dumps(_load_sample_sam_json(), ensure_ascii=False), encoding="utf-8"
    )

    img_list_path = tmp_path / "img_list.json"
    img_list_path.write_text(
        json.dumps(
            {
                "images": [
                    {
                        "id": 1,
                        "width": 640,
                        "height": 480,
                        "file_name": "pig_01.png",
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--img_list",
            str(img_list_path),
            "--input_directory",
            str(input_dir),
            "--output_folder",
            str(output_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    mask_out = json.loads(
        (output_dir / "sa1b_coco_fmt_500k_mask_anno.json").read_text(encoding="utf-8")
    )
    bbox_out = json.loads(
        (output_dir / "sa1b_coco_fmt_500k_bbox_anno.json").read_text(encoding="utf-8")
    )
    assert len(mask_out["images"]) == 1
    assert len(mask_out["annotations"]) == 1
    assert len(bbox_out["annotations"]) == 1
