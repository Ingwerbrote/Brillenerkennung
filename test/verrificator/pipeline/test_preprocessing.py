import cv2
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from src.parameters import PreprocessingParameters
from src.verificator.pipeline_stages.preprocessing import preprocess_crop


def test_preprocess_crop(monkeypatch):

    input_dir = Path(__file__).resolve().parents[3] / "glasses_verrification" / "raw_inputs" / "DSCF0459.JPG"
    image_bgr = cv2.imread(str(input_dir), cv2.IMREAD_COLOR)

    assert image_bgr is not None, f"Testbild konnte nicht geladen werden: {input_dir}"

    params = PreprocessingParameters(target_max_dim=350)
    preprocessed, scale_factor = preprocess_crop(image_bgr, params)

    cv2.imshow("Vorverarbeitung", preprocessed)

    histogram = cv2.calcHist(
        [preprocessed], [0], None, [256], [0, 256]
    )
    plt.figure("Histogramm")
    plt.plot(histogram)
    plt.title("Grauwert-Histogramm")
    plt.xlabel("Grauwert")
    plt.ylabel("Pixelanzahl")
    plt.xlim([0, 256])
    plt.show(block=False)
    plt.pause(0.1)

    while cv2.getWindowProperty("Vorverarbeitung", cv2.WND_PROP_VISIBLE) >= 1:
        if cv2.waitKey(20) >= 0:
            break
    cv2.destroyAllWindows()
    plt.close("all")

    original_height, original_width = image_bgr.shape[:2]
    expected_scale = params.target_max_dim / max(original_height, original_width)
    expected_height = int(original_height * expected_scale)

    assert preprocessed.shape == (expected_height, params.target_max_dim)
    assert preprocessed.dtype == np.uint8
    assert np.isclose(scale_factor, expected_scale)

    # OpenCV-Anzeige für automatisierte Tests verhindern
    shown = {}

    def fake_imshow(title, content):
        shown["title"] = title
        shown["content"] = content

    monkeypatch.setattr(cv2, "imshow", fake_imshow)
    monkeypatch.setattr(cv2, "waitKey", lambda _: 0)

    cv2.imshow("Vorverarbeitung", preprocessed)

    assert shown["title"] == "Vorverarbeitung"
    assert shown["content"] is preprocessed


