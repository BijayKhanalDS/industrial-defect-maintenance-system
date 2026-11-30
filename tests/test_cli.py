import json

from anomaly_inspector.cli import main


def test_evaluate_and_predict_commands(trained_model, dataset_root, tmp_path, make_image, capsys):
    models = tmp_path / "models"
    trained_model.save(models / "widget.pt")

    main(["evaluate", "--data-root", str(dataset_root), "--category", "widget",
          "--models", str(models), "--out", str(tmp_path / "results"), "--device", "cpu"])
    results = json.loads((tmp_path / "results" / "results.json").read_text())
    assert results[0]["category"] == "widget"
    assert "| widget |" in (tmp_path / "results" / "results.md").read_text()

    image = tmp_path / "part.png"
    make_image(defective=True).save(image)
    capsys.readouterr()
    main(["predict", str(image), "--model", str(models / "widget.pt"),
          "--save-overlay", str(tmp_path / "overlay.png"), "--device", "cpu"])
    out = capsys.readouterr().out
    assert '"verdict": "DEFECT"' in out
    assert (tmp_path / "overlay.png").exists()


def test_simulate_feedback_command(trained_model, dataset_root, tmp_path, capsys):
    models = tmp_path / "models"
    trained_model.save(models / "widget.pt")
    main(["simulate-feedback", "--data-root", str(dataset_root), "--category", "widget",
          "--models", str(models), "--out", str(tmp_path / "res"), "--every", "2",
          "--repeats", "3", "--device", "cpu"])
    out = json.loads((tmp_path / "res" / "feedback.json").read_text())
    assert out["widget"]["repeats"] == 3 and len(out["widget"]["windows"]) == 4
    assert "| widget |" in (tmp_path / "res" / "feedback.md").read_text()
